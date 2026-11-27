"""Feature table per (market, decision offset) and price paths (SPEC section 3).

One sample = one resolved market at decision time ``tau = t0 + offset``. Every feature is
computed only from information stamped at or before ``tau`` (NO LOOK-AHEAD):

* BTC spot / TWAP: the 1 s grids of :mod:`polylab.data` at seconds ``<= tau`` (a grid value
  at second ``s`` only uses ticks stamped ``<= s``; the TWAP reconstruction is causal).
  Rolling statistics are windows ``(tau - w, tau]``; 1-minute bars close at whole minutes
  ``<= tau`` and their EMAs/RSI/Bollinger bands are recursive, i.e. causal.
* Order book: state as of tau = the summary row of the 1 s bucket that ENDS at tau (it
  contains only events with ``ts < tau``); flows and trades over the last ``w`` seconds
  are the 1 s buckets ``[tau - w, tau)``; "pre-period" = everything before ``t0`` (60 s
  buckets from the market's creation + 1 s buckets ``[t0 - 600 s, t0)``).
  An empty book side is priced at its bound (no Up bid -> bid 0, no Up ask -> ask 1) for
  mids, spreads and ``mkt_p_up``: decided markets usually keep only the losing side's
  orders (e.g. Up asks at 0.01, no Up bids), and that is information, not missing data.
  The dataset's ``up_bid``/``up_ask`` (and ``paths``) stay raw: NaN = that side is empty,
  i.e. that trade is impossible at tau.
* History: outcomes / margins of the previous markets (they end at or before ``t0 <= tau``;
  the previous period's result is fixed by the TWAP at ``t0``), and the previous market's
  final mid (its book state just before ``t0``).
* Calendar of tau.

Missing values are imputed with fixed constants (0, or 0.5 for prices/probabilities),
never with dataset statistics, and four group flags ``f_isna_*`` mark the imputation.

Units: returns/distances in basis points (bp, 1e-4) of the price; book prices in [0, 1];
sizes/counts as ``log1p``; signed flows as ``sign(x)*log1p(|x|)``.

The paper's price-only ("univariate") input is ``f_btc_ret_300s``: the log return of BTC
spot over the 300 s ending at tau (in bp).

CLI: ``python -m polylab.features --all`` writes ``cache/dataset_off<offset>.parquet`` for
every offset in ``config.OFFSETS`` and ``cache/paths.parquet``, and prints sanity checks.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from polylab import config, data
from polylab.data import SUM_FIELDS

log = logging.getLogger("polylab.features")

FINE_ROWS = data.PRE_WINDOW_S + config.PERIOD_S     # 1 s buckets per market: [t0-600, t0+300)
ROW_T0 = data.PRE_WINDOW_S - 1                      # row whose bucket ENDS at t0
_F = {name: k for k, name in enumerate(SUM_FIELDS)}

BTC_RET_S = [5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600]
BTC_VOL_S = [60, 300, 900, 3600]
BTC_RANGE_S = [300, 900]
TWAP_SLOPE_S = [10, 30, 60]
BOOK_WINDOWS_S = [10, 60, 300]
VWAP_WINDOWS_S = [60, 300]
HIST_FRAC_N = 12

# Imputation constants that are not 0 (prices/probabilities and bounded oscillators).
IMPUTE: dict[str, float] = {
    "f_book_bb": 0.5, "f_book_ba": 0.5, "f_book_mid": 0.5, "f_hist_prev_final_mid": 0.5,
    "f_btc_rsi14": 0.5, "f_btc_bb_pctb20": 0.5,
}

BookSource = Callable[[int], "pd.DataFrame | None"]


# ---------------------------------------------------------------------------------------
# raw inputs
# ---------------------------------------------------------------------------------------

@dataclass
class PriceGrid:
    """BTC spot and TWAP on one aligned 1 s grid starting at ``start_s``."""

    start_s: int
    price: np.ndarray      # spot, forward-filled (NaN before the first tick)
    tick: np.ndarray       # bool, a real tick at that second
    age: np.ndarray        # seconds since the last real tick
    twap: np.ndarray       # recorded TWAP where available, else causal reconstruction
    twap_src: np.ndarray   # object: "stream" | "estimate" | "none"

    @classmethod
    def from_frames(cls, btc_1s: pd.DataFrame, twap_1s: pd.DataFrame) -> "PriceGrid":
        start = int(btc_1s.ts_s.iloc[0])
        tw = twap_1s.set_index("ts_s").reindex(btc_1s.ts_s.to_numpy())
        return cls(start_s=start, price=btc_1s.price.to_numpy(np.float64), tick=btc_1s.tick.to_numpy(bool),
                   age=btc_1s.age_s.to_numpy(np.int64), twap=tw.twap.to_numpy(np.float64),
                   twap_src=tw.src.astype(object).fillna("none").to_numpy())

    def __len__(self) -> int:
        return len(self.price)

    def take(self, arr: np.ndarray, ts_s: np.ndarray, fill: float | str = np.nan) -> np.ndarray:
        """``arr`` at seconds ``ts_s`` (``fill`` outside the grid)."""
        i = np.asarray(ts_s, dtype=np.int64) - self.start_s
        ok = (i >= 0) & (i < len(arr))
        out = np.full(i.shape, fill, dtype=arr.dtype if arr.dtype != bool else np.float64)
        out[ok] = arr[i[ok]]
        return out


@dataclass
class RawData:
    """Everything the features are computed from."""

    meta: pd.DataFrame     # data.load_meta(): indexed by market id
    grid: PriceGrid
    books: BookSource      # market id -> summary rows (data.load_market) or None


def load_raw(cache: Path | None = None) -> RawData:
    cache = cache or data.cache_dir()
    grid = PriceGrid.from_frames(data.load_btc_1s(cache), data.load_twap_1s(cache))
    return RawData(meta=data.load_meta(cache), grid=grid, books=lambda i: data.load_market(i, cache))


def resolved_ids(meta: pd.DataFrame) -> np.ndarray:
    """Markets that become samples: finalized, winner Up/Down, both boundary TWAPs known."""
    m = (meta.finalized.astype(bool) & meta.winner.isin(["Up", "Down"])
         & np.isfinite(meta.twap_open.astype(float)) & np.isfinite(meta.twap_close.astype(float)))
    return np.sort(meta.index[m].to_numpy(np.int64))


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------

def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), NaN when both are 0."""
    s = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (a - b) / np.where(s > 0, s, 1.0), np.nan)


def _bp(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1e4 * (a - ref) / ref


# ---------------------------------------------------------------------------------------
# BTC spot + TWAP features (vectorised over samples)
# ---------------------------------------------------------------------------------------

@dataclass
class _BtcCache:
    """Rolling statistics over the whole grid (each value uses only seconds <= its own)."""

    vol: dict[int, np.ndarray]
    rng_hi: dict[int, np.ndarray]
    rng_lo: dict[int, np.ndarray]
    mean_1h: np.ndarray
    std_1h: np.ndarray
    ticks_300: np.ndarray
    minute_start: int                  # first minute index (ts_s // 60) of the bar series
    bars: dict[str, np.ndarray]        # per-minute indicators, causal


def _btc_cache(g: PriceGrid) -> _BtcCache:
    p = pd.Series(g.price)
    r = np.log(p).diff()
    vol = {w: (r.rolling(w, min_periods=w).std() * 1e4).to_numpy() for w in BTC_VOL_S}
    hi = {w: p.rolling(w, min_periods=w).max().to_numpy() for w in BTC_RANGE_S}
    lo = {w: p.rolling(w, min_periods=w).min().to_numpy() for w in BTC_RANGE_S}
    mean_1h = p.rolling(3600, min_periods=3600).mean().to_numpy()
    std_1h = p.rolling(3600, min_periods=3600).std().to_numpy()
    ticks_300 = pd.Series(g.tick.astype(float)).rolling(300, min_periods=300).sum().to_numpy()

    # 1-minute bars: close of minute m = spot at second 60*m (last tick <= that second).
    m0 = -(-g.start_s // 60)
    m1 = (g.start_s + len(g) - 1) // 60
    minutes = np.arange(m0, m1 + 1)
    close = pd.Series(g.take(g.price, minutes * 60))
    ema = {n: close.ewm(span=n, adjust=False, min_periods=n).mean() for n in (12, 26, 60)}
    macd = ema[12] - ema[26]
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi = np.where(loss > 0, 1 - 1 / (1 + gain / loss.where(loss > 0, 1.0)), np.where(gain > 0, 1.0, 0.5))
    rsi = np.where(gain.isna() | loss.isna(), np.nan, rsi)
    ma20 = close.rolling(20, min_periods=20).mean()
    sd20 = close.rolling(20, min_periods=20).std(ddof=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pctb = ((close - (ma20 - 2 * sd20)) / (4 * sd20)).where(sd20 > 0, 0.5)
    bars = {
        "close": close.to_numpy(),
        "macd": (macd / close * 1e4).to_numpy(),
        "macd_signal": (signal / close * 1e4).to_numpy(),
        "macd_hist": ((macd - signal) / close * 1e4).to_numpy(),
        "rsi14": np.asarray(rsi, dtype=float),
        "bb_pctb20": pctb.where(ma20.notna()).to_numpy(),
        **{f"ema{n}_dist": ((close - ema[n]) / ema[n] * 1e4).to_numpy() for n in (12, 26, 60)},
    }
    return _BtcCache(vol, hi, lo, mean_1h, std_1h, ticks_300, int(m0), bars)


def btc_features(g: PriceGrid, tau_s: np.ndarray, ptb: np.ndarray, offset: int,
                 cache: _BtcCache | None = None) -> pd.DataFrame:
    """Spot and TWAP features at the decision seconds ``tau_s``."""
    c = cache or _btc_cache(g)
    tau_s = np.asarray(tau_s, dtype=np.int64)
    p = g.take(g.price, tau_s)
    out: dict[str, np.ndarray] = {}
    for k in BTC_RET_S:
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"f_btc_ret_{k}s"] = 1e4 * np.log(p / g.take(g.price, tau_s - k))
    for w in BTC_VOL_S:
        out[f"f_btc_vol_{w}s"] = g.take(c.vol[w], tau_s)
    for w in BTC_RANGE_S:
        out[f"f_btc_range_{w}s"] = 1e4 * (g.take(c.rng_hi[w], tau_s) - g.take(c.rng_lo[w], tau_s)) / p
    mi = tau_s // 60 - c.minute_start          # last bar closing at or before tau
    ok = (mi >= 0) & (mi < len(c.bars["close"]))
    for name in ("macd", "macd_signal", "macd_hist", "rsi14", "bb_pctb20", "ema12_dist", "ema26_dist", "ema60_dist"):
        v = np.full(len(tau_s), np.nan)
        v[ok] = c.bars[name][mi[ok]]
        out[f"f_btc_{name}"] = v
    with np.errstate(invalid="ignore", divide="ignore"):
        out["f_btc_z_1h"] = (p - g.take(c.mean_1h, tau_s)) / g.take(c.std_1h, tau_s)
    out["f_btc_tick_rate_300s"] = g.take(c.ticks_300, tau_s) / 300.0

    tw = g.take(g.twap, tau_s)
    out["f_twap_spot_minus_twap_bp"] = _bp(p, tw)
    for k in TWAP_SLOPE_S:
        out[f"f_twap_slope_{k}s"] = _bp(tw, g.take(g.twap, tau_s - k))
    if offset > 0:
        out["f_twap_twap_minus_ptb_bp"] = _bp(tw, ptb)
        out["f_twap_spot_minus_ptb_bp"] = _bp(p, ptb)
        # distance to the price to beat in units of the move expected over the time left
        left = max(config.PERIOD_S - offset, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = out["f_twap_spot_minus_ptb_bp"] / (out["f_btc_vol_300s"] * np.sqrt(left))
        out["f_twap_ptb_z"] = np.where(np.isfinite(z), z, np.nan)
    df = pd.DataFrame(out)
    df.attrs["spot"] = p
    df.attrs["twap"] = tw
    return df


def price_history_grid(g: PriceGrid, tau_s: np.ndarray, L: int = config.PRICE_HIST_LEN,
                       fallback: np.ndarray | None = None) -> np.ndarray:
    """(n, L) BTC 1-minute closes ending at tau (oldest first), raw USD, finite.

    Close j = spot at ``tau - 60*(L-1-j)``. Holes are first forward-filled with the latest
    earlier close (e.g. ``tau`` beyond the end of the grid); values before the recording
    starts are then back-filled with the row's earliest available close (still a price
    known at tau, so no look-ahead); a row with no price at all takes ``fallback`` (e.g. the
    price to beat).
    """
    tau_s = np.asarray(tau_s, dtype=np.int64)
    secs = tau_s[:, None] - 60 * np.arange(L - 1, -1, -1)[None, :]
    h = g.take(g.price, secs.ravel()).reshape(secs.shape)
    fin = np.isfinite(h)
    rows = np.arange(len(h))[:, None]
    last = np.maximum.accumulate(np.where(fin, np.arange(L)[None, :], -1), axis=1)
    h = np.where(last >= 0, h[rows, np.maximum(last, 0)], np.nan)      # forward fill
    first = np.argmax(fin, axis=1)
    has = fin.any(axis=1)
    first_val = h[np.arange(len(h)), first]
    h = np.where(np.isfinite(h), h, first_val[:, None])                 # back-fill the start
    if (~has).any():
        fb = np.asarray(fallback, dtype=float) if fallback is not None else np.full(len(h), np.nan)
        h[~has] = fb[~has, None]
    return h.astype(np.float64)


# ---------------------------------------------------------------------------------------
# order-book features (per market, vectorised over offsets)
# ---------------------------------------------------------------------------------------

def _fine_matrix(frames: pd.DataFrame, t0_ms: int) -> np.ndarray:
    """(FINE_ROWS, len(SUM_FIELDS)) 1 s rows; row r = bucket starting t0 - 600 s + r s."""
    fine = frames[frames.bucket_ms == data.FINE_BUCKET_MS]
    r = (fine.bucket_start_ms.to_numpy() - (t0_ms - data.PRE_WINDOW_S * 1000)) // 1000
    ok = (r >= 0) & (r < FINE_ROWS)
    A = np.full((FINE_ROWS, len(SUM_FIELDS)), np.nan)
    A[r[ok]] = fine[SUM_FIELDS].to_numpy(np.float64)[ok]
    return A


def effective_quotes(bb: np.ndarray, ba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best bid/ask with an empty side priced at its bound: no Up bids -> bid 0, no Up asks
    -> ask 1 (a decided market often keeps only the losing side's orders: e.g. Up asks at
    0.01 and no Up bid). Both NaN when neither side has an order (no book)."""
    bb = np.asarray(bb, dtype=np.float64)
    ba = np.asarray(ba, dtype=np.float64)
    any_side = np.isfinite(bb) | np.isfinite(ba)
    return (np.where(any_side, np.nan_to_num(bb, nan=0.0), np.nan),
            np.where(any_side, np.nan_to_num(ba, nan=1.0), np.nan))


def book_features_market(frames: pd.DataFrame | None, t0_ms: int, offsets: Sequence[int]) -> dict[str, np.ndarray]:
    """Order-book features of one market at each offset (+ quality fields ``q_*`` and
    ``_bb``/``_ba``/``_final_mid`` helpers). All NaN if ``frames`` is None."""
    offs = np.asarray(offsets, dtype=np.int64)
    n = len(offs)
    if frames is None or len(frames) == 0:
        return {"_missing": np.ones(n, bool)}
    A = _fine_matrix(frames, t0_ms)
    col = lambda name: A[:, _F[name]]  # noqa: E731
    j = ROW_T0 + offs                  # row of the bucket ending at tau
    raw_bb, raw_ba = col("bb"), col("ba")
    bb, ba = effective_quotes(raw_bb, raw_ba)
    mid = (bb + ba) / 2                # NaN only when neither side has an order
    o: dict[str, np.ndarray] = {}
    o["_bb"], o["_ba"] = raw_bb[j], raw_ba[j]
    o["_final_mid"] = np.full(n, mid[FINE_ROWS - 1])     # state at t0 + 300 s (for the next market)

    # state at tau
    o["f_book_bb"], o["f_book_ba"], o["f_book_mid"] = bb[j], ba[j], mid[j]
    o["f_book_spread"] = ba[j] - bb[j]
    for side in ("bid", "ask"):
        for kind in ("sz", "cnt", "near"):
            o[f"f_book_{side}_{kind}"] = np.log1p(col(f"{side}_{kind}")[j])
    o["f_book_imb_depth"] = _ratio(col("bid_sz")[j], col("ask_sz")[j])
    o["f_book_imb_near"] = _ratio(col("bid_near")[j], col("ask_near")[j])
    o["f_book_imb_cnt"] = _ratio(col("bid_cnt")[j], col("ask_cnt")[j])

    # mid dynamics
    for k in BOOK_WINDOWS_S:
        prev = np.where(j - k >= 0, mid[np.maximum(j - k, 0)], np.nan)
        o[f"f_book_mid_chg_{k}s"] = mid[j] - prev
    mid_sd = pd.Series(mid).rolling(300, min_periods=30).std().to_numpy()
    o["f_book_mid_vol_300s"] = mid_sd[j]
    coarse = frames[frames.bucket_ms == data.COARSE_BUCKET_MS]
    c_bb, c_ba = effective_quotes(coarse.bb.to_numpy(np.float64), coarse.ba.to_numpy(np.float64))
    c_mid = (c_bb + c_ba) / 2
    c_end = coarse.bucket_start_ms.to_numpy() + data.COARSE_BUCKET_MS
    tau_ms = t0_ms + offs * 1000
    mid_by_end = dict(zip(c_end.tolist(), c_mid.tolist()))
    mid_1h = np.array([mid_by_end.get(int(t) - 3_600_000, np.nan) for t in tau_ms], dtype=float)
    o["f_book_mid_chg_1h"] = mid[j] - mid_1h
    pre_mean = np.nanmean(c_mid) if np.isfinite(c_mid).any() else np.nan
    o["f_book_mid_vs_pre"] = mid[j] - pre_mean

    # flows / trades over the last w seconds: rows (j - w, j]
    Z = np.nan_to_num(A)
    C = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(Z, axis=0)])

    def win(name: str, w: int) -> np.ndarray:
        k = _F[name]
        return C[j + 1, k] - C[np.maximum(j + 1 - w, 0), k]

    for w in BOOK_WINDOWS_S:
        o[f"f_flow_bid_net_{w}s"] = _slog(win("b_add_sz", w) - win("b_can_sz", w))
        o[f"f_flow_ask_net_{w}s"] = _slog(win("a_add_sz", w) - win("a_can_sz", w))
        o[f"f_flow_fill_imb_{w}s"] = _ratio(win("a_fill_sz", w), win("b_fill_sz", w))  # asks lifted vs bids hit
        o[f"f_flow_activity_{w}s"] = np.log1p(win("b_add_n", w) + win("b_can_n", w) + win("a_add_n", w) + win("a_can_n", w))
        bull = win("ub_sz", w) + win("ds_sz", w)     # taker bought Up / sold Down
        bear = win("us_sz", w) + win("db_sz", w)
        o[f"f_trd_vol_{w}s"] = np.log1p(bull + bear)
        o[f"f_trd_n_{w}s"] = np.log1p(win("ub_n", w) + win("us_n", w) + win("db_n", w) + win("ds_n", w))
        o[f"f_trd_imb_{w}s"] = _ratio(bull, bear)

    # VWAP over buckets with a trade price (the recorder leaves tr_px empty only when a
    # bucket has no trades; sizes without a price are excluded rather than priced at 0)
    px = A[:, _F["tr_px"]]
    size = Z[:, _F["ub_sz"]] + Z[:, _F["us_sz"]] + Z[:, _F["db_sz"]] + Z[:, _F["ds_sz"]]
    size = np.where(np.isfinite(px), size, 0.0)
    num = np.cumsum(np.r_[0.0, np.nan_to_num(px) * size])
    den = np.cumsum(np.r_[0.0, size])
    for w in VWAP_WINDOWS_S:
        lo = np.maximum(j + 1 - w, 0)
        d = den[j + 1] - den[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = np.where(d > 0, (num[j + 1] - num[lo]) / np.where(d > 0, d, 1), np.nan)
        o[f"f_trd_vwap_mid_{w}s"] = vwap - mid[j]

    # pre-period totals (everything before t0)
    cz = coarse[SUM_FIELDS].fillna(0.0)
    pre = lambda name: float(cz[name].sum() + Z[: ROW_T0 + 1, _F[name]].sum())  # noqa: E731
    bull_pre = pre("ub_sz") + pre("ds_sz")
    bear_pre = pre("us_sz") + pre("db_sz")
    o["f_trd_vol_pre"] = np.full(n, np.log1p(bull_pre + bear_pre))
    o["f_trd_imb_pre"] = np.full(n, _ratio(np.array(bull_pre), np.array(bear_pre)))

    # quality
    obs = np.cumsum(np.r_[0.0, Z[:, _F["obs"]]])
    o["q_obs_300s"] = (obs[j + 1] - obs[np.maximum(j + 1 - 300, 0)]) / 300.0
    o["q_obs_pre"] = np.full(n, float(coarse.obs.mean()) if len(coarse) else np.nan)
    return o


# ---------------------------------------------------------------------------------------
# history and calendar
# ---------------------------------------------------------------------------------------

def history_features(meta: pd.DataFrame, ids: np.ndarray, final_mid: pd.Series) -> pd.DataFrame:
    """Previous markets' outcomes (known at t0), margins, streak and final mid."""
    period = config.PERIOD_S
    ids = np.asarray(ids, dtype=np.int64)
    cols = ([f"f_hist_prev{k}" for k in (1, 2, 3)] + ["f_hist_streak", "f_hist_margin1_bp", "f_hist_margin2_bp",
                                                      "f_hist_prev_final_mid", "f_hist_frac_up_12"])
    if len(ids) == 0:
        return pd.DataFrame(columns=cols, index=ids, dtype=np.float64)
    fin = meta[meta.finalized.astype(bool)]
    outcome = fin.winner.map({"Up": 1.0, "Down": -1.0}).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        margin = 1e4 * (fin.twap_close.astype(float) - fin.twap_open.astype(float)) / fin.twap_open.astype(float)
    lo = int(min(ids.min(), outcome.index.min() if len(outcome) else ids.min())) - HIST_FRAC_N * period
    hi = int(ids.max())
    grid_ids = np.arange(lo, hi + period, period)
    o = outcome.reindex(grid_ids).to_numpy()
    m = margin.reindex(grid_ids).to_numpy()
    # signed streak ending at each grid slot (0 when the outcome is unknown)
    streak = np.zeros(len(o))
    for k in range(len(o)):
        if np.isnan(o[k]):
            continue
        streak[k] = o[k] + (streak[k - 1] if k and np.sign(streak[k - 1]) == o[k] else 0.0)
    up = pd.Series(np.where(np.isnan(o), np.nan, (o > 0).astype(float)))
    frac = up.rolling(HIST_FRAC_N, min_periods=1).mean().to_numpy()
    pos = (ids - lo) // period                                   # slot of each sample
    prev = lambda arr, k: np.where(pos - k >= 0, arr[np.maximum(pos - k, 0)], np.nan)  # noqa: E731
    out = {f"f_hist_prev{k}": prev(o, k) for k in (1, 2, 3)}
    out["f_hist_streak"] = np.where(np.isnan(prev(o, 1)), np.nan, prev(streak, 1))
    out["f_hist_margin1_bp"] = prev(m, 1)
    out["f_hist_margin2_bp"] = prev(m, 2)
    out["f_hist_prev_final_mid"] = final_mid.reindex(ids - period).to_numpy(np.float64)
    out["f_hist_frac_up_12"] = prev(frac, 1)
    return pd.DataFrame(out, index=ids)


def calendar_features(tau_s: np.ndarray) -> pd.DataFrame:
    hour = (tau_s % 86_400) / 3_600.0
    dow = ((tau_s // 86_400 + 3) % 7) + hour / 24.0      # Monday = 0 (1970-01-01 was a Thursday)
    return pd.DataFrame({
        "f_cal_hour_sin": np.sin(2 * np.pi * hour / 24), "f_cal_hour_cos": np.cos(2 * np.pi * hour / 24),
        "f_cal_dow_sin": np.sin(2 * np.pi * dow / 7), "f_cal_dow_cos": np.cos(2 * np.pi * dow / 7),
    })


# ---------------------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------------------

def _book_pass(raw: RawData, ids: np.ndarray, offsets: Sequence[int], want_paths: bool = False
               ) -> tuple[dict[int, pd.DataFrame], pd.Series, pd.DataFrame | None]:
    """One read of every market's summary rows: book features for each offset, every
    market's final mid, and (optionally) the bid/ask paths over the period."""
    per_off: dict[int, list[dict[str, float]]] = {off: [] for off in offsets}
    final_mid: dict[int, float] = {}
    paths: list[pd.DataFrame] = []
    secs = np.arange(config.PERIOD_S + 1)
    for i in ids:
        t0_ms = int(raw.meta.at[i, "t0_ms"]) if i in raw.meta.index else int(i) * 1000
        frames = raw.books(int(i))
        feats = book_features_market(frames, t0_ms, offsets)
        if "_missing" not in feats:
            final_mid[int(i)] = float(feats["_final_mid"][0])
            if want_paths:
                A = _fine_matrix(frames, t0_ms)
                rows = ROW_T0 + secs
                paths.append(pd.DataFrame({"market_id": np.int64(i), "sec": secs.astype(np.int16),
                                           "up_bid": A[rows, _F["bb"]].astype(np.float32),
                                           "up_ask": A[rows, _F["ba"]].astype(np.float32)}))
        for k, off in enumerate(offsets):
            per_off[off].append({name: v[k] for name, v in feats.items()})
    out = {off: pd.DataFrame(rows, index=ids) for off, rows in per_off.items()}
    pdf = pd.concat(paths, ignore_index=True) if want_paths and paths else None
    return out, pd.Series(final_mid, dtype=float), pdf


def _assemble(raw: RawData, ids: np.ndarray, offset: int, book: pd.DataFrame, final_mid: pd.Series,
              btc_cache: _BtcCache) -> pd.DataFrame:
    meta = raw.meta.loc[ids]
    t0_ms = meta.t0_ms.to_numpy(np.int64)
    tau_s = t0_ms // 1000 + offset
    ptb = meta.twap_open.to_numpy(np.float64)
    twap_close = meta.twap_close.to_numpy(np.float64)
    y = (meta.winner == "Up").to_numpy().astype(np.int64)
    ret_bp = 1e4 * (twap_close - ptb) / ptb

    btc = btc_features(raw.grid, tau_s, ptb, offset, btc_cache)
    btc.index = ids
    hist = history_features(raw.meta, ids, final_mid)
    cal = calendar_features(tau_s)
    cal.index = ids
    for c in ("_bb", "_ba", "q_obs_300s", "q_obs_pre"):
        if c not in book:
            book[c] = np.nan
    bookf = book.reindex(columns=BOOK_FEATURES)
    feats = pd.concat([btc, bookf, hist, cal], axis=1)
    feats = feats.replace([np.inf, -np.inf], np.nan)

    btc_cols = [c for c in feats.columns if c.startswith("f_btc_")]
    twap_cols = [c for c in feats.columns if c.startswith("f_twap_")]
    up_bid, up_ask = book["_bb"].to_numpy(float), book["_ba"].to_numpy(float)
    eff_bid, eff_ask = effective_quotes(up_bid, up_ask)
    has_book = np.isfinite(eff_bid)                       # at least one side has an order
    two_sided = np.isfinite(up_bid) & np.isfinite(up_ask)
    feats["f_isna_btc"] = feats[btc_cols].isna().any(axis=1).astype(float)
    feats["f_isna_twap"] = feats[twap_cols].isna().any(axis=1).astype(float)
    feats["f_isna_book"] = (~has_book).astype(float)
    feats["f_isna_hist"] = feats["f_hist_prev1"].isna().astype(float)
    feats = feats[feature_names(offset)]
    nan_rates = feats.isna().mean()
    for c in feats.columns:
        feats[c] = feats[c].fillna(IMPUTE.get(c, 0.0)).astype(np.float64)

    spot = btc.attrs["spot"]
    twap_tau = btc.attrs["twap"]
    out = pd.DataFrame(index=pd.Index(ids, name="market_id"))
    out["t0_ms"] = t0_ms
    out["offset_s"] = np.int64(offset)
    out["y"] = y
    out["ret_bp"] = ret_bp
    out["ptb"] = ptb
    out["twap_close"] = twap_close
    out["mkt_p_up"] = (eff_bid + eff_ask) / 2
    out["up_bid"] = up_bid
    out["up_ask"] = up_ask
    out["btc_tau"] = spot
    out["twap_tau"] = twap_tau
    # quality flags
    out["q_twap_open_src"] = meta.twap_open_src.fillna("none").astype(str).to_numpy()
    out["q_twap_close_src"] = meta.twap_close_src.fillna("none").astype(str).to_numpy()
    out["q_twap_src_tau"] = raw.grid.take(raw.grid.twap_src.astype(object), tau_s, fill="none")
    out["q_book"] = has_book
    out["q_two_sided"] = two_sided
    out["q_obs_300s"] = book["q_obs_300s"].to_numpy(float)
    out["q_obs_pre"] = book["q_obs_pre"].to_numpy(float)
    out["q_gaps"] = pd.to_numeric(meta.n_gaps, errors="coerce").fillna(0).astype(np.int64).to_numpy()
    age = raw.grid.take(raw.grid.age.astype(np.float64), tau_s)
    out["q_btc_age_s"] = np.where(np.isfinite(age), age, np.inf)
    out["q_label_consistent"] = (y == (ret_bp >= 0)).astype(bool)
    issues = pd.DataFrame({
        "no_book": ~has_book,
        "one_sided": has_book & ~two_sided,
        "gap": ~(np.nan_to_num(out.q_obs_300s.to_numpy(), nan=0.0) >= 0.99),
        "btc_stale": out.q_btc_age_s.to_numpy() > 5,
        "btc_short": feats.f_isna_btc.to_numpy() > 0,
        "ptb_estimate": out.q_twap_open_src.to_numpy() != "stream",
        "label_mismatch": ~out.q_label_consistent.to_numpy(),
    }, index=out.index)
    out["quality"] = issues.apply(lambda r: ";".join(k for k, v in r.items() if v) or "ok", axis=1)
    out["q_ok"] = ~(issues[["no_book", "gap", "btc_stale", "label_mismatch"]].any(axis=1))
    out = pd.concat([out, feats], axis=1)
    out.index.name = "market_id"
    out.attrs["nan_rates"] = nan_rates.to_dict()
    return out


def compute_datasets(raw: RawData, offsets: Sequence[int] = tuple(config.OFFSETS), ids: np.ndarray | None = None,
                     want_paths: bool = False) -> tuple[dict[int, pd.DataFrame], pd.DataFrame | None]:
    """Datasets for several offsets sharing one pass over the markets' book data."""
    sample_ids = resolved_ids(raw.meta) if ids is None else np.sort(np.asarray(ids, dtype=np.int64))
    # every market whose book can feed a sample (itself, or the previous one's final mid)
    book_ids = np.union1d(sample_ids, np.intersect1d(sample_ids - config.PERIOD_S, raw.meta.index.to_numpy()))
    book, final_mid, paths = _book_pass(raw, book_ids, offsets, want_paths)
    if paths is not None:
        paths = paths[paths.market_id.isin(sample_ids)].reset_index(drop=True)
    cache = _btc_cache(raw.grid)
    out = {off: _assemble(raw, sample_ids, off, book[off].loc[sample_ids].copy(), final_mid, cache) for off in offsets}
    return out, paths


# ---------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------

BOOK_FEATURES: list[str] = (
    ["f_book_bb", "f_book_ba", "f_book_mid", "f_book_spread"]
    + [f"f_book_{s}_{k}" for s in ("bid", "ask") for k in ("sz", "cnt", "near")]
    + ["f_book_imb_depth", "f_book_imb_near", "f_book_imb_cnt"]
    + [f"f_book_mid_chg_{k}s" for k in BOOK_WINDOWS_S] + ["f_book_mid_vol_300s", "f_book_mid_chg_1h", "f_book_mid_vs_pre"]
    + [f"f_flow_{n}_{w}s" for w in BOOK_WINDOWS_S for n in ("bid_net", "ask_net", "fill_imb", "activity")]
    + [f"f_trd_{n}_{w}s" for w in BOOK_WINDOWS_S for n in ("vol", "n", "imb")]
    + [f"f_trd_vwap_mid_{w}s" for w in VWAP_WINDOWS_S] + ["f_trd_vol_pre", "f_trd_imb_pre"]
)


def feature_names(offset: int = config.PRIMARY_OFFSET) -> list[str]:
    """All feature columns of the dataset at ``offset``, in dataset order."""
    btc = ([f"f_btc_ret_{k}s" for k in BTC_RET_S] + [f"f_btc_vol_{w}s" for w in BTC_VOL_S]
           + [f"f_btc_range_{w}s" for w in BTC_RANGE_S]
           + [f"f_btc_{n}" for n in ("macd", "macd_signal", "macd_hist", "rsi14", "bb_pctb20",
                                      "ema12_dist", "ema26_dist", "ema60_dist")]
           + ["f_btc_z_1h", "f_btc_tick_rate_300s"])
    twap = ["f_twap_spot_minus_twap_bp"] + [f"f_twap_slope_{k}s" for k in TWAP_SLOPE_S]
    if offset > 0:
        twap += ["f_twap_twap_minus_ptb_bp", "f_twap_spot_minus_ptb_bp", "f_twap_ptb_z"]
    hist = ([f"f_hist_prev{k}" for k in (1, 2, 3)]
            + ["f_hist_streak", "f_hist_margin1_bp", "f_hist_margin2_bp", "f_hist_prev_final_mid", "f_hist_frac_up_12"])
    cal = ["f_cal_hour_sin", "f_cal_hour_cos", "f_cal_dow_sin", "f_cal_dow_cos"]
    isna = ["f_isna_btc", "f_isna_twap", "f_isna_book", "f_isna_hist"]
    return btc + twap + BOOK_FEATURES + hist + cal + isna


def feature_groups(offset: int = config.PRIMARY_OFFSET) -> dict[str, list[str]]:
    """{group: [feature columns]} for the dashboard (every feature in exactly one group)."""
    prefixes = {
        "BTC spot": "f_btc_", "TWAP / price to beat": "f_twap_", "Order book state": "f_book_",
        "Order flow": "f_flow_", "Trades": "f_trd_", "History": "f_hist_", "Calendar": "f_cal_",
        "Missing-data flags": "f_isna_",
    }
    names = feature_names(offset)
    groups = {g: [c for c in names if c.startswith(p)] for g, p in prefixes.items()}
    return {g: cols for g, cols in groups.items() if cols}


def dataset_path(offset: int, cache: Path | None = None) -> Path:
    return (cache or data.cache_dir()) / f"dataset_off{int(offset)}.parquet"


def build_dataset(offset: int = config.PRIMARY_OFFSET, cache: Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Feature table at ``offset``: indexed by market id (ascending t0).

    Reads ``cache/dataset_off<offset>.parquet`` when present (and ``use_cache``), otherwise
    computes it from the extracted raw data (without writing it; the CLI writes).
    """
    p = dataset_path(offset, cache)
    if use_cache and p.exists():
        return pd.read_parquet(p)
    out, _ = compute_datasets(load_raw(cache), [offset])
    return out[offset]


def build_paths(cache: Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Up bid/ask of every resolved market at each second of its period.

    Columns ``market_id, sec`` (0..300, relative to t0), ``up_bid, up_ask``: the book state
    as of ``t0 + sec`` (events strictly before that instant). NaN where a side is empty
    (no Up bid: Up cannot be sold / Down cannot be bought; no Up ask: Up cannot be bought).
    """
    p = (cache or data.cache_dir()) / "paths.parquet"
    if use_cache and p.exists():
        return pd.read_parquet(p)
    raw = load_raw(cache)
    ids = resolved_ids(raw.meta)
    _, paths = _book_pass(raw, ids, [0], want_paths=True)
    return paths if paths is not None else pd.DataFrame(columns=["market_id", "sec", "up_bid", "up_ask"])


_GRID_CACHE: dict[tuple[str, tuple[float, ...]], tuple[PriceGrid, pd.DataFrame]] = {}


def _cached_grid(cache: Path | None) -> tuple[PriceGrid, pd.DataFrame]:
    cache = cache or data.cache_dir()
    key = (str(cache), tuple((cache / f).stat().st_mtime for f in ("btc_1s.parquet", "twap_1s.parquet", "meta.parquet")))
    if key not in _GRID_CACHE:
        _GRID_CACHE.clear()
        grid = PriceGrid.from_frames(data.load_btc_1s(cache), data.load_twap_1s(cache))
        _GRID_CACHE[key] = (grid, data.load_meta(cache))
    return _GRID_CACHE[key]


def price_history(ids_or_t0s: Iterable[int] | np.ndarray, offset: int = config.PRIMARY_OFFSET,
                  L: int = config.PRICE_HIST_LEN, cache: Path | None = None) -> np.ndarray:
    """(n, L) BTC 1-minute closes ending at tau = t0 + offset (oldest first, raw USD).

    ``ids_or_t0s``: market ids (t0 in seconds) or t0 in milliseconds (values > 1e11).
    This is ``Split.price_hist``. Every value is a price known at tau (see
    :func:`price_history_grid`); rows without any recorded price take the price to beat.
    """
    v = np.asarray(list(ids_or_t0s) if not isinstance(ids_or_t0s, np.ndarray) else ids_or_t0s, dtype=np.int64)
    t0_s = np.where(v > 10**11, v // 1000, v)
    grid, meta = _cached_grid(cache)
    fallback = meta.twap_open.reindex(t0_s).to_numpy(np.float64) if "twap_open" in meta else None
    return price_history_grid(grid, t0_s + offset, L, fallback)


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def sanity_report(df: pd.DataFrame, offset: int) -> str:
    """Feature count, NaN rates (before imputation), class balance, trivial signals."""
    feats = [c for c in df.columns if c.startswith("f_")]
    lines = [f"offset {offset}s: {len(df)} samples, {len(feats)} features"]
    nan = pd.Series(df.attrs.get("nan_rates", {}), dtype=float)
    if len(nan):
        worst = nan.sort_values(ascending=False).head(8)
        lines.append("  NaN rate before imputation: mean %.3f; highest: %s" % (
            nan.mean(), ", ".join(f"{k}={v:.3f}" for k, v in worst.items())))
    lines.append(f"  class balance: Up {df.y.mean():.4f} ({df.y.sum()}/{len(df)})")
    lines.append(f"  label consistent with twap_close>=twap_open: {df.q_label_consistent.mean():.4f}; "
                 f"q_ok {df.q_ok.mean():.3f}; book at tau {df.q_book.mean():.3f} "
                 f"(two-sided {df.q_two_sided.mean():.3f}); "
                 f"ptb src stream {(df.q_twap_open_src == 'stream').mean():.3f}")
    fin = df[np.isfinite(df.mkt_p_up) & (df.mkt_p_up != 0.5)]
    acc = ((fin.mkt_p_up > 0.5).astype(int) == fin.y).mean()
    lines.append(f"  market favourite (mkt_p_up>0.5, ties excluded): acc {acc:.4f} on n={len(fin)}")
    s = df[np.isfinite(df.btc_tau) & np.isfinite(df.twap_tau) & (df.btc_tau != df.twap_tau)]
    lines.append(f"  spot>twap(tau): acc {((s.btc_tau > s.twap_tau).astype(int) == s.y).mean():.4f} on n={len(s)}")
    s = df[np.isfinite(df.btc_tau) & (df.btc_tau != df.ptb)]
    lines.append(f"  spot>ptb: acc {((s.btc_tau > s.ptb).astype(int) == s.y).mean():.4f} on n={len(s)}")
    s = df[df.f_hist_prev1 != 0]
    lines.append(f"  repeat previous outcome: acc {((s.f_hist_prev1 > 0).astype(int) == s.y).mean():.4f} on n={len(s)}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build feature datasets into research/cache/")
    ap.add_argument("--all", action="store_true", help="every offset in OFFSETS + paths.parquet")
    ap.add_argument("--offset", type=int, action="append", help="build only these offsets")
    args = ap.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    offsets = config.OFFSETS if args.all or not args.offset else args.offset
    t = time.time()
    raw = load_raw()
    out, paths = compute_datasets(raw, offsets, want_paths=args.all)
    cache = data.cache_dir()
    for off, df in out.items():
        data._atomic_parquet(df, dataset_path(off, cache))   # readers never see a partial file
        print(sanity_report(df, off))
    if paths is not None:
        data._atomic_parquet(paths, cache / "paths.parquet")
        print(f"paths: {paths.market_id.nunique()} markets x {paths.sec.nunique()} s; "
              f"bid NaN {paths.up_bid.isna().mean():.4f}, ask NaN {paths.up_ask.isna().mean():.4f}")
    print(f"done in {time.time() - t:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
