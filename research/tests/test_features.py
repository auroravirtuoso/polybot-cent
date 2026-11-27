"""Tests for polylab.features, centred on the no-look-ahead property (SPEC section 3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polylab import config, data, features
from polylab.data import SUM_FIELDS

T = 1_795_132_800           # first synthetic period start (multiple of 300 s)
N_MARKETS = 24
HIST_S = 2 * 3600           # BTC history before the first market
OFFSETS = [0, 240]


# ---------------------------------------------------------------------------------------
# synthetic world: ticks (.bin files), market metadata and summary frames
# ---------------------------------------------------------------------------------------

def make_world(tmp_path: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    secs = np.arange(T - HIST_S, T + N_MARKETS * 300 + 400)
    keep = rng.random(len(secs)) > 0.02                      # ~2% missing seconds
    keep[HIST_S - 3000: HIST_S - 2985] = False               # one 15 s hole
    secs = secs[keep]
    spot = 60_000 * np.exp(np.cumsum(rng.normal(0, 2e-4, len(secs))))
    btc_ticks = list(zip((secs * 1000).tolist(), spot.tolist()))
    half = T + (N_MARKETS // 2) * 300
    tw_secs = secs[secs >= half]
    twap_ticks = [(int(s) * 1000, float(p) - 3.0) for s, p in zip(tw_secs, spot[secs >= half])]

    ids = T + 300 * np.arange(N_MARKETS)
    rows = []
    for k, i in enumerate(ids):
        rows.append({"id": int(i), "t0_ms": int(i) * 1000, "end_ms": int(i) * 1000 + 300_000,
                     "created_ms": int(i) * 1000 - 5_400_000, "finalized": True, "n_gaps": 0})
    meta = pd.DataFrame(rows).set_index("id")
    books: dict[int, pd.DataFrame] = {}
    for i in ids:
        books[int(i)] = make_frames(rng, int(i) * 1000)
    world = {"btc_ticks": btc_ticks, "twap_ticks": twap_ticks, "meta": meta, "books": books}
    finish_meta(world, tmp_path / "w0")
    # special cases
    world["meta"].loc[ids[5], ["winner", "finalized"]] = [None, False]     # unresolved -> no sample, history gap
    world["books"].pop(int(ids[9]))                                        # extraction failed for one market
    i = int(ids[11])
    f = world["books"][i]
    f.loc[(f.bucket_ms == 1000) & (f.bucket_start_ms == i * 1000 - 1000), "bb"] = np.nan  # no bid at t0
    world["meta"].loc[ids[13], "winner"] = "Down" if world["meta"].loc[ids[13], "winner"] == "Up" else "Up"
    return world


def make_frames(rng: np.random.Generator, t0_ms: int) -> pd.DataFrame:
    coarse_start = t0_ms - 600_000 - 90 * 60_000
    starts = np.r_[np.arange(coarse_start, t0_ms - 600_000, 60_000), np.arange(t0_ms - 600_000, t0_ms + 300_000, 1000)]
    w = np.r_[np.full(90, 60_000), np.full(900, 1000)]
    n = len(starts)
    df = pd.DataFrame({"bucket_start_ms": starts.astype(np.int64), "bucket_ms": w.astype(np.int32)})
    for c in SUM_FIELDS:
        df[c] = rng.gamma(2.0, 50.0, n).astype(np.float32)
    bb = np.clip(0.5 + np.cumsum(rng.normal(0, 0.005, n)), 0.02, 0.97)
    df["bb"] = np.round(bb, 2).astype(np.float32)
    df["ba"] = (df["bb"] + 0.01).astype(np.float32)
    df["tr_px"] = np.where(rng.random(n) < 0.3, np.nan, df["bb"] + 0.005).astype(np.float32)
    df["obs"] = np.float32(1.0)
    df["btc_usd"] = 60_000.0
    df["btc_twap_usd"] = 60_000.0
    df["btc_twap_src"] = "estimate"
    return df


def write_ticks(root: Path, btc: list, twap: list) -> None:
    for kind, ticks in (("btc", btc), ("twap", twap)):
        p = root / kind / "x.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.array(ticks, dtype=data.TICK_DTYPE).tofile(p)


def finish_meta(world: dict, root: Path) -> None:
    """Boundary TWAPs from the synthetic grid; winner from them (as Polymarket would)."""
    write_ticks(root, world["btc_ticks"], world["twap_ticks"])
    btc, tw = data.build_price_grids(root)
    s = tw.set_index("ts_s")
    m = world["meta"]
    m["twap_open"] = s.twap.reindex(m.t0_ms // 1000).to_numpy()
    m["twap_close"] = s.twap.reindex(m.end_ms // 1000).to_numpy()
    m["twap_open_src"] = s.src.astype(str).reindex(m.t0_ms // 1000).to_numpy()
    m["twap_close_src"] = s.src.astype(str).reindex(m.end_ms // 1000).to_numpy()
    m["winner"] = np.where(m.twap_close >= m.twap_open, "Up", "Down").astype(object)


def raw_from(world: dict, root: Path) -> features.RawData:
    write_ticks(root, world["btc_ticks"], world["twap_ticks"])
    btc, tw = data.build_price_grids(root)
    books = world["books"]
    return features.RawData(meta=world["meta"].copy(), grid=features.PriceGrid.from_frames(btc, tw),
                            books=lambda i: books.get(i))


def perturb_after(world: dict, cut_s: int, rng: np.random.Generator, drop: bool) -> dict:
    """Corrupt (or drop) every piece of raw data stamped strictly after ``cut_s``."""
    cut_ms = cut_s * 1000

    def ticks(tt):
        out = []
        for ts, p in tt:
            if ts <= cut_ms:
                out.append((ts, p))
            elif not drop and rng.random() > 0.1:
                out.append((ts, p * rng.uniform(0.9, 1.1)))
        return out

    meta = world["meta"].copy()
    late_end = meta.end_ms > cut_ms
    late_start = meta.t0_ms > cut_ms
    if drop:
        # Markets not started by the cut disappear. The labels (winner, twap_close) of the
        # markets running at the cut are targets, not inputs: they are kept so that those
        # samples still exist (the corrupt variant randomises them instead).
        meta = meta[~late_start].copy()
    else:
        meta.loc[late_end, "winner"] = rng.choice(["Up", "Down"], late_end.sum())
        meta.loc[late_end, "twap_close"] = meta.loc[late_end, "twap_close"] * rng.uniform(0.9, 1.1, late_end.sum())
        meta.loc[late_start, "twap_open"] = meta.loc[late_start, "twap_open"] * rng.uniform(0.9, 1.1, late_start.sum())
    books = {}
    for i, f in world["books"].items():
        if drop and i * 1000 > cut_ms:
            continue
        f = f.copy()
        late = (f.bucket_start_ms + f.bucket_ms) > cut_ms           # bucket extends beyond the cut
        if drop:
            f = f[~late].copy()
        else:
            for c in SUM_FIELDS:
                f.loc[late, c] = (rng.gamma(2.0, 80.0, late.sum())).astype(np.float32)
            f.loc[late, "bb"] = np.where(rng.random(late.sum()) < 0.2, np.nan, 0.9).astype(np.float32)
        books[i] = f
    return {"btc_ticks": ticks(world["btc_ticks"]), "twap_ticks": ticks(world["twap_ticks"]),
            "meta": meta, "books": books}


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    return make_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    raw = raw_from(world, tmp_path_factory.mktemp("base"))
    out, paths = features.compute_datasets(raw, OFFSETS, want_paths=True)
    return raw, out, paths


# ---------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------

COMPARE_EXTRA = ["mkt_p_up", "up_bid", "up_ask", "btc_tau", "twap_tau", "ptb", "q_obs_300s"]


@pytest.mark.parametrize("drop", [False, True], ids=["corrupt", "truncate"])
@pytest.mark.parametrize("offset", OFFSETS)
def test_no_look_ahead(world, base, tmp_path, offset: int, drop: bool) -> None:
    """Corrupting/removing all data after tau of market k leaves every feature of every
    sample with tau <= that cut unchanged (and the price history too)."""
    raw, out, _ = base
    ref = out[offset]
    for k in (4, 14, 20):                                # before/after the TWAP stream starts
        cut = int(T + 300 * k + offset)
        pert = perturb_after(world, cut, np.random.default_rng(k), drop)
        raw2 = raw_from(pert, tmp_path / f"p{k}")
        out2, _ = features.compute_datasets(raw2, [offset])
        new = out2[offset]
        tau = ref.t0_ms // 1000 + offset
        ids = ref.index[tau <= cut]
        assert len(ids) >= k - 1
        cols = [c for c in ref.columns if c.startswith("f_")] + COMPARE_EXTRA
        a = ref.loc[ids, cols].to_numpy(float)
        b = new.loc[ids, cols].to_numpy(float)
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12, equal_nan=True,
                                   err_msg=f"look-ahead at cut {cut} (offset {offset}, drop={drop})")
        assert (ref.loc[ids, "q_book"] == new.loc[ids, "q_book"]).all()
        h1 = features.price_history_grid(raw.grid, tau[ids].to_numpy(), 120)
        h2 = features.price_history_grid(raw2.grid, tau[ids].to_numpy(), 120)
        np.testing.assert_array_equal(h1, h2)
        # sanity: the perturbation did change something later on (the test has teeth)
        later = ref.index[(tau > cut) & ref.index.isin(new.index)]
        if not drop and len(later):
            assert not np.allclose(ref.loc[later, cols].to_numpy(float), new.loc[later, cols].to_numpy(float))


def test_label_matches_winner(world, base) -> None:
    raw, out, _ = base
    meta = raw.meta
    for off, df in out.items():
        assert (df.y.to_numpy() == (meta.loc[df.index, "winner"] == "Up").to_numpy()).all()
        assert set(df.y.unique()) <= {0, 1}
        # the market whose winner disagrees with the TWAPs keeps Polymarket's winner and is flagged
        flipped = int(T + 300 * 13)
        assert not df.loc[flipped, "q_label_consistent"] and "label_mismatch" in df.loc[flipped, "quality"]
        assert df.drop(index=flipped).q_label_consistent.all()
        rb = 1e4 * (meta.loc[df.index, "twap_close"] - meta.loc[df.index, "twap_open"]) / meta.loc[df.index, "twap_open"]
        np.testing.assert_allclose(df.ret_bp, rb)
        assert (df.ptb == meta.loc[df.index, "twap_open"]).all()


def test_samples_schema_and_finiteness(world, base) -> None:
    raw, out, _ = base
    for off, df in out.items():
        assert int(T + 300 * 5) not in df.index                     # unresolved market is no sample
        assert df.index.is_monotonic_increasing and df.index.name == "market_id"
        assert (df.offset_s == off).all()
        feats = [c for c in df.columns if c.startswith("f_")]
        assert feats == features.feature_names(off)
        assert 80 <= len(feats) <= 95
        assert np.isfinite(df[feats].to_numpy()).all()
        groups = features.feature_groups(off)
        flat = [c for g in groups.values() for c in g]
        assert sorted(flat) == sorted(feats) and len(flat) == len(set(flat))
        assert config.UNIVARIATE_FEATURE in feats
        for c in ("t0_ms", "y", "ret_bp", "ptb", "mkt_p_up", "up_bid", "up_ask", "quality", "q_ok"):
            assert c in df.columns
    assert "f_twap_spot_minus_ptb_bp" not in out[0] and "f_twap_spot_minus_ptb_bp" in out[240]


def test_missing_data_is_flagged_and_imputed(base) -> None:
    raw, out, _ = base
    df = out[0]
    no_ext = int(T + 300 * 9)                       # no summary frames at all
    assert df.loc[no_ext, "f_isna_book"] == 1 and not df.loc[no_ext, "q_book"]
    assert np.isnan(df.loc[no_ext, "mkt_p_up"]) and df.loc[no_ext, "f_book_mid"] == 0.5
    no_bid = int(T + 300 * 11)                      # bid side empty in the bucket ending at t0
    assert df.loc[no_bid, "f_isna_book"] == 0 and np.isnan(df.loc[no_bid, "up_bid"])
    ask = df.loc[no_bid, "up_ask"]
    assert np.isfinite(ask) and df.loc[no_bid, "mkt_p_up"] == pytest.approx(ask / 2)   # empty bid side = 0
    assert df.loc[no_bid, "f_book_bb"] == 0 and df.loc[no_bid, "f_book_spread"] == pytest.approx(ask)
    assert "one_sided" in df.loc[no_bid, "quality"] and df.loc[no_bid, "q_book"] and not df.loc[no_bid, "q_two_sided"]
    after_gap = int(T + 300 * 6)                    # previous market unresolved
    assert df.loc[after_gap, "f_isna_hist"] == 1 and df.loc[after_gap, "f_hist_prev1"] == 0
    assert df.loc[int(T + 300 * 7), "f_hist_prev2"] == 0 and df.loc[int(T + 300 * 7), "f_hist_prev1"] != 0
    assert df.loc[int(T + 300 * 10), "f_hist_prev_final_mid"] == 0.5     # previous market had no frames


def test_book_state_and_window_semantics(base) -> None:
    """State as of tau = bucket ENDING at tau; windows = buckets [tau-w, tau)."""
    raw, out, _ = base
    i = int(T + 300 * 3)
    f = raw.books(i)
    fine = f[f.bucket_ms == 1000].set_index("bucket_start_ms")
    for off in OFFSETS:
        tau_ms = i * 1000 + off * 1000
        row = fine.loc[tau_ms - 1000]
        df = out[off]
        assert df.loc[i, "up_bid"] == pytest.approx(row.bb) and df.loc[i, "up_ask"] == pytest.approx(row.ba)
        assert df.loc[i, "f_book_spread"] == pytest.approx(row.ba - row.bb)
        w = fine.loc[tau_ms - 10_000: tau_ms - 1000]
        assert len(w) == 10
        vol = (w.ub_sz + w.us_sz + w.db_sz + w.ds_sz).sum()
        assert df.loc[i, "f_trd_vol_10s"] == pytest.approx(np.log1p(vol), rel=1e-5)
        bull, bear = (w.ub_sz + w.ds_sz).sum(), (w.us_sz + w.db_sz).sum()
        assert df.loc[i, "f_trd_imb_10s"] == pytest.approx((bull - bear) / (bull + bear), rel=1e-5)
        prev = fine.loc[tau_ms - 1000 - 60_000]
        assert df.loc[i, "f_book_mid_chg_60s"] == pytest.approx((row.bb + row.ba) / 2 - (prev.bb + prev.ba) / 2, abs=1e-6)


def test_btc_features_match_definitions(base) -> None:
    raw, out, _ = base
    g = raw.grid
    df = out[0]
    i = int(T + 300 * 8)
    p = lambda s: g.price[s - g.start_s]  # noqa: E731
    assert df.loc[i, "f_btc_ret_300s"] == pytest.approx(1e4 * np.log(p(i) / p(i - 300)), rel=1e-9)
    assert df.loc[i, "btc_tau"] == p(i)
    r = np.diff(np.log(g.price[i - g.start_s - 300: i - g.start_s + 1]))
    assert df.loc[i, "f_btc_vol_300s"] == pytest.approx(1e4 * r.std(ddof=1), rel=1e-6)
    tw = g.twap[i - g.start_s]
    assert df.loc[i, "f_twap_spot_minus_twap_bp"] == pytest.approx(1e4 * (p(i) - tw) / tw, rel=1e-9)
    j = int(T + 300 * 8)
    df4 = out[240]
    assert df4.loc[j, "f_twap_spot_minus_ptb_bp"] == pytest.approx(1e4 * (p(j + 240) - df4.loc[j, "ptb"]) / df4.loc[j, "ptb"])


def test_price_history(base) -> None:
    raw, out, _ = base
    df = out[0]
    tau = df.t0_ms.to_numpy() // 1000
    h = features.price_history_grid(raw.grid, tau, 120, fallback=df.ptb.to_numpy())
    assert h.shape == (len(df), 120) and h.dtype == np.float64 and np.isfinite(h).all()
    np.testing.assert_array_equal(h[:, -1], df.btc_tau.to_numpy())
    k = 10
    assert h[k, -2] == raw.grid.price[tau[k] - 60 - raw.grid.start_s]
    # before the recording starts: back-filled with the earliest known close
    early = features.price_history_grid(raw.grid, np.array([raw.grid.start_s + 600]), 120)
    assert np.isfinite(early).all() and (early[0, :-11] == early[0, -11]).all()


def test_paths(base) -> None:
    raw, out, paths = base
    assert set(paths.columns) == {"market_id", "sec", "up_bid", "up_ask"}
    i = int(T + 300 * 3)
    p = paths[paths.market_id == i].set_index("sec")
    assert p.index.tolist() == list(range(301))
    f = raw.books(i)
    fine = f[f.bucket_ms == 1000].set_index("bucket_start_ms")
    for sec in (0, 1, 150, 300):
        assert p.loc[sec, "up_bid"] == pytest.approx(fine.loc[i * 1000 + sec * 1000 - 1000, "bb"])
    assert p.loc[0, "up_ask"] == pytest.approx(out[0].loc[i, "up_ask"])
    assert int(T + 300 * 5) not in set(paths.market_id)      # not a sample


def test_effective_quotes() -> None:
    bb = np.array([0.4, np.nan, 0.98, np.nan])
    ba = np.array([0.42, 0.01, np.nan, np.nan])
    eb, ea = features.effective_quotes(bb, ba)
    np.testing.assert_array_equal(eb[:3], [0.4, 0.0, 0.98])
    np.testing.assert_array_equal(ea[:3], [0.42, 0.01, 1.0])
    assert np.isnan(eb[3]) and np.isnan(ea[3])


def test_univariate_constant_matches() -> None:
    assert config.UNIVARIATE_FEATURE == "f_btc_ret_300s"
    assert config.UNIVARIATE_FEATURE in features.feature_names(0)


REAL_CACHE = config.CACHE_DIR / "meta.parquet"


@pytest.mark.skipif(not REAL_CACHE.exists() or not (config.CACHE_DIR / "btc_1s.parquet").exists(),
                    reason="needs the extracted real data in cache/")
@pytest.mark.parametrize("offset", [0, 240])
def test_no_look_ahead_on_real_data(offset: int) -> None:
    """Same property on the recorder's real data: corrupt every book row, spot/TWAP second
    and label stamped after the cut; features of samples with tau <= cut are unchanged."""
    raw = features.load_raw()
    ids_all = features.resolved_ids(raw.meta)
    ids = ids_all[len(ids_all) // 2: len(ids_all) // 2 + 14]
    cut = int(ids[8] + offset)
    rng = np.random.default_rng(1)
    ref, _ = features.compute_datasets(raw, [offset], ids=ids)

    g = raw.grid
    k = cut - g.start_s + 1
    price, twap, tick = g.price.copy(), g.twap.copy(), g.tick.copy()
    price[k:] *= rng.uniform(0.95, 1.05, len(price) - k)
    twap[k:] *= rng.uniform(0.95, 1.05, len(twap) - k)
    tick[k:] = rng.random(len(tick) - k) < 0.5
    grid2 = features.PriceGrid(g.start_s, price, tick, g.age, twap, g.twap_src)
    meta2 = raw.meta.copy()
    late = meta2.end_ms > cut * 1000
    meta2.loc[late, "winner"] = rng.choice(["Up", "Down"], late.sum())

    def books(i: int):
        f = raw.books(i)
        if f is None:
            return None
        f = f.copy()
        late_rows = (f.bucket_start_ms + f.bucket_ms) > cut * 1000
        for c in SUM_FIELDS:
            f.loc[late_rows, c] = rng.uniform(0, 1000, late_rows.sum()).astype(np.float32)
        return f

    new, _ = features.compute_datasets(features.RawData(meta2, grid2, books), [offset], ids=ids)
    a, b = ref[offset], new[offset]
    keep = a.index[a.t0_ms // 1000 + offset <= cut]
    cols = [c for c in a.columns if c.startswith("f_")] + COMPARE_EXTRA
    np.testing.assert_allclose(b.loc[keep, cols].to_numpy(float), a.loc[keep, cols].to_numpy(float),
                               rtol=1e-12, atol=1e-12, equal_nan=True)
    assert not np.allclose(b.loc[~a.index.isin(keep), cols].to_numpy(float), a.loc[~a.index.isin(keep), cols].to_numpy(float))


# ---------------------------------------------------------------------------------------
# hand-computed checks added in review
# ---------------------------------------------------------------------------------------

def _ema(x: np.ndarray, alpha: float) -> np.ndarray:
    """Plain recursive EMA seeded with the first finite value (independent of pandas)."""
    out = np.full(len(x), np.nan)
    e = np.nan
    for k, v in enumerate(x):
        if np.isnan(v):
            out[k] = e
            continue
        e = v if np.isnan(e) else alpha * v + (1 - alpha) * e
        out[k] = e
    return out


def test_bar_indicators_hand_computed(base) -> None:
    """MACD 12/26/9, Wilder RSI-14, Bollinger %b(20), EMA distances on 1-minute closes."""
    raw, out, _ = base
    g = raw.grid
    i = int(T + 300 * 16)
    m0 = -(-g.start_s // 60)
    minutes = np.arange(m0, i // 60 + 1)                     # bars closing at or before tau = t0
    close = g.price[minutes * 60 - g.start_s]
    e12, e26, e60 = (_ema(close, 2 / (n + 1)) for n in (12, 26, 60))
    macd = e12 - e26
    sig = _ema(np.where(np.arange(len(macd)) >= 25, macd, np.nan), 2 / 10)
    d = np.diff(close)
    gain = _ema(np.clip(d, 0, None), 1 / 14)[-1]
    loss = _ema(np.clip(-d, 0, None), 1 / 14)[-1]
    win = close[-20:]
    pctb = (close[-1] - (win.mean() - 2 * win.std())) / (4 * win.std())
    row = out[0].loc[i]
    c = close[-1]
    assert row.f_btc_macd == pytest.approx(macd[-1] / c * 1e4, rel=1e-9)
    assert row.f_btc_macd_signal == pytest.approx(sig[-1] / c * 1e4, rel=1e-9)
    assert row.f_btc_macd_hist == pytest.approx((macd[-1] - sig[-1]) / c * 1e4, rel=1e-9, abs=1e-12)
    assert row.f_btc_rsi14 == pytest.approx(1 - 1 / (1 + gain / loss), rel=1e-9)
    assert row.f_btc_bb_pctb20 == pytest.approx(pctb, rel=1e-9)
    for n, e in ((12, e12), (26, e26), (60, e60)):
        assert row[f"f_btc_ema{n}_dist"] == pytest.approx((c - e[-1]) / e[-1] * 1e4, rel=1e-9, abs=1e-12)
    assert row.f_btc_ret_3600s == pytest.approx(1e4 * np.log(g.price[i - g.start_s] / g.price[i - 3600 - g.start_s]))


def test_coarse_book_features_hand_computed(base) -> None:
    """1 h mid change, mid vs pre-period mean and pre-period trade totals use only buckets
    that end before t0 (60 s rows up to t0 - 600 s, 1 s rows up to t0)."""
    raw, out, _ = base
    i = int(T + 300 * 4)
    f = raw.books(i)
    coarse = f[f.bucket_ms == 60_000].set_index("bucket_start_ms")
    fine = f[f.bucket_ms == 1000].set_index("bucket_start_ms")
    c_mid = (coarse.bb.astype(float) + coarse.ba.astype(float)) / 2
    for off in OFFSETS:
        tau_ms = i * 1000 + off * 1000
        row = out[off].loc[i]
        st = fine.loc[tau_ms - 1000]
        mid = (float(st.bb) + float(st.ba)) / 2
        assert row.f_book_mid_chg_1h == pytest.approx(mid - c_mid.loc[tau_ms - 3_600_000 - 60_000], abs=1e-6)
        assert row.f_book_mid_vs_pre == pytest.approx(mid - c_mid.mean(), abs=1e-6)
        pre_fine = fine.loc[: i * 1000 - 1000]
        vol = sum(float(coarse[c].sum()) + float(pre_fine[c].sum()) for c in ("ub_sz", "us_sz", "db_sz", "ds_sz"))
        assert row.f_trd_vol_pre == pytest.approx(np.log1p(vol), rel=1e-6)
        w = fine.loc[tau_ms - 300_000: tau_ms - 1000]
        sz = (w.ub_sz + w.us_sz + w.db_sz + w.ds_sz).astype(float)
        has = w.tr_px.notna()
        vwap = (w.tr_px[has].astype(float) * sz[has]).sum() / sz[has].sum()
        assert row.f_trd_vwap_mid_300s == pytest.approx(vwap - mid, abs=1e-6)


def test_history_features_hand_computed() -> None:
    P = config.PERIOD_S
    ids = T + P * np.arange(8)
    winners = ["Up", "Up", "Down", None, "Up", "Up", "Up", "Down"]
    opens = 100.0 + np.arange(8)
    closes = opens + np.array([1, 2, -1, 0, 3, 1, 2, -2], dtype=float)
    meta = pd.DataFrame({"finalized": [w is not None for w in winners], "winner": winners,
                         "twap_open": opens, "twap_close": closes}, index=ids)
    final_mid = pd.Series({int(ids[1]): 0.99, int(ids[4]): 0.01})
    h = features.history_features(meta, ids, final_mid)
    up = {1: 1.0, -1: -1.0}
    k = 2                                           # previous: Up, Up
    assert h.loc[ids[k], "f_hist_prev1"] == 1 and h.loc[ids[k], "f_hist_prev2"] == 1
    assert np.isnan(h.loc[ids[k], "f_hist_prev3"])
    assert h.loc[ids[k], "f_hist_streak"] == 2
    assert h.loc[ids[k], "f_hist_margin1_bp"] == pytest.approx(1e4 * 2 / 101)
    assert h.loc[ids[k], "f_hist_prev_final_mid"] == 0.99
    assert h.loc[ids[3], "f_hist_streak"] == -1 and h.loc[ids[3], "f_hist_frac_up_12"] == pytest.approx(2 / 3)
    assert np.isnan(h.loc[ids[4], "f_hist_prev1"]) and np.isnan(h.loc[ids[4], "f_hist_streak"])  # unresolved prev
    assert h.loc[ids[4], "f_hist_prev2"] == up[-1] and h.loc[ids[4], "f_hist_frac_up_12"] == pytest.approx(2 / 3)
    assert h.loc[ids[7], "f_hist_streak"] == 3 and h.loc[ids[7], "f_hist_frac_up_12"] == pytest.approx(5 / 6)
    assert h.loc[ids[5], "f_hist_prev_final_mid"] == 0.01 and np.isnan(h.loc[ids[6], "f_hist_prev_final_mid"])
    assert np.isnan(h.loc[ids[0], "f_hist_prev1"])
    # the current market's own outcome never enters its history
    meta2 = meta.copy()
    meta2.loc[ids[7], ["winner", "twap_close"]] = ["Up", 999.0]
    pd.testing.assert_frame_equal(features.history_features(meta2, ids, final_mid).loc[ids[:8]],
                                  h.loc[ids[:8]])


def test_calendar_features() -> None:
    t = np.array([T, T + 6 * 3600])                 # 2026-11-20 is a Friday (dow 4), 00:00 / 06:00 UTC
    c = features.calendar_features(t)
    assert c.f_cal_hour_sin.iloc[0] == pytest.approx(0) and c.f_cal_hour_cos.iloc[0] == pytest.approx(1)
    assert c.f_cal_hour_sin.iloc[1] == pytest.approx(1)
    assert c.f_cal_dow_sin.iloc[0] == pytest.approx(np.sin(2 * np.pi * 4 / 7))
    assert c.f_cal_dow_cos.iloc[0] == pytest.approx(np.cos(2 * np.pi * 4 / 7))


def test_price_history_forward_fills_past_grid_end(base) -> None:
    raw, _, _ = base
    g = raw.grid
    end = g.start_s + len(g) - 1
    h = features.price_history_grid(g, np.array([end + 150]), 10)
    # the two closes after the grid end repeat the last known close, not the earliest one
    assert (h[0, -3:] == g.price[(end - 30) - g.start_s]).all()
    np.testing.assert_array_equal(h[0, :-3], g.price[(end + 150 - 60 * np.arange(9, 2, -1)) - g.start_s])
    none = features.price_history_grid(g, np.array([g.start_s - 10_000]), 5, fallback=np.array([123.0]))
    assert (none == 123.0).all()


def test_empty_sample_set(world, tmp_path) -> None:
    raw = raw_from(world, tmp_path)
    out, _ = features.compute_datasets(raw, [0], ids=np.array([], dtype=np.int64))
    assert len(out[0]) == 0 and [c for c in out[0].columns if c.startswith("f_")] == features.feature_names(0)
