"""Extraction of polybot's recordings into analysis-ready parquet caches (SPEC section 2).

Everything here is READ-ONLY with respect to the recorder: files under ``data/`` are only
read, the recorder's HTTP API only receives GETs (at most ``config.API_CONCURRENCY``
concurrent requests).

What the recorder's data means (established from ``src/agg.rs``, ``src/export.rs``,
``src/btc.rs`` and ``src/server.rs``, and checked against the live API)
==========================================================================================

Summary export: ``GET /api/markets/<id>/export.csv?kind=summary&t0=<ms>&t1=<ms>&bucket=<ms>``
    One row per bucket ``[bucket_start_ms, bucket_start_ms + bucket)``; the number of
    buckets is ``ceil((t1 - t0) / bucket)`` (at most 2048). For an archived (finalized)
    market every requested bucket is produced; for a live one buckets stop at "now" and
    the last one is still filling.

    * **State columns** ``bb, ba, bid_sz, ask_sz, bid_cnt, ask_cnt, bid_near, ask_near``
      are a snapshot of the Up book at the bucket's END: ``agg::aggregate`` takes the
      snapshot when the first event with ``ts >= bucket_end`` arrives, *before* applying
      it, so the state includes exactly the events with ``ts < bucket_end``. Hence "book
      state as of tau" = the row of the bucket that ends at tau (starts at tau - bucket),
      and it never contains an event stamped at or after tau.
      ``bb``/``ba`` are NaN (empty cell) when that side is empty. ``*_sz`` are total
      resting shares per side, ``*_cnt`` estimated resting order counts, ``*_near`` the
      resting shares within 500 bp (0.05) of that side's best price.
    * **Flow columns** ``b_add_n, b_add_sz, b_can_n, b_can_sz, b_fill_n, b_fill_sz`` (bid
      side) and ``a_*`` (ask side) count/size the level changes classified as placements,
      cancels and fills whose event time lies in ``[bucket_start, bucket_end)``.
    * **Trade columns** ``ub_*`` (taker bought Up), ``us_*`` (taker sold Up), ``db_*``
      (taker bought Down), ``ds_*`` (taker sold Down): count ``_n`` and shares ``_sz`` of
      trades inside ``[bucket_start, bucket_end)``. ``tr_px`` = size-weighted mean trade
      price in Up terms (a Down trade at p counts as Up at 1 - p); NaN without trades.
    * ``obs`` = fraction of the bucket that was actually observed (1 = fully; reduced by
      time before the market's log starts, disconnects, restarts and desyncs).
    * ``btc_usd`` = last BTC spot tick with ``ts < bucket_end`` that is at most
      ``max(30 s, bucket)`` old, written as f32 with 7 significant digits.
    * ``btc_twap_usd`` / ``btc_twap_src``: the recorded Chainlink 60 s TWAP (``stream``,
      last tick ``< bucket_end``) or, where none was recorded, the recorder's
      reconstruction from spot (``estimate``) at the last whole second before the bucket
      end. The TWAP stream only exists from 2026-11-26 ~03:57 UTC.

    The Down book is the mirror of the Up book (Down bid = 1 - Up ask, Down ask =
    1 - Up bid); all book columns describe the Up token.

Market details: ``GET /api/markets/<id>``
    The JSON metadata file plus the boundary prices from ``server::boundary_prices``:
    ``btc_open/btc_close`` (last spot tick at/before start/end, <= 30 s old) and
    ``twap_open/twap_close`` with ``*_src``: the TWAP tick stamped exactly at the boundary
    (or the next one within 10 s if the stream skipped that second), otherwise the
    reconstruction from spot. ``twap_open`` is the "price to beat"; the market resolves
    Up iff ``twap_close >= twap_open`` (Polymarket's own ``winner`` is the label).

TWAP definition (``btc.rs``): the TWAP stamped ``t`` is the mean of the 60 one-second spot
prices from ``t - 62 s`` to ``t - 3 s``. It is therefore a function of spot ticks at least
3 s older than ``t``. The recorder bridges holes of <= 10 s by geometric interpolation
(which can use a tick a few seconds *after* the window); our own reconstruction in
:func:`causal_twap_estimate` forward-fills instead so that it is strictly causal.

Price files ``data/btc/<day>.bin`` and ``data/twap/<day>.bin``: 16-byte little-endian
records ``(i64 ts_ms, f64 price)``, whole-second timestamps, ~1 tick/s, occasionally out of
order (we sort and keep the first value of a duplicated timestamp, as the recorder does).

Caches written (under ``config.CACHE_DIR``)
-------------------------------------------
* ``meta.parquet``       one row per market (JSON metadata + API boundary prices)
* ``btc_1s.parquet``     1 s grid: ``ts_s, price`` (forward-filled), ``tick`` (a real tick
                         at that second), ``age_s`` (seconds since the last real tick)
* ``twap_1s.parquet``    1 s grid: ``ts_s, twap, src`` (``stream``/``estimate``/``none``),
                         plus ``twap_stream`` and ``twap_est`` separately
* ``markets/<id>.parquet`` summary rows of one market: 60 s buckets over
                         ``[created, t0 - 600 s)`` and 1 s buckets over
                         ``[t0 - 600 s, t0 + 300 s)``; column ``bucket_ms`` tells them apart.

CLI: ``python -m polylab.data --refresh`` (incremental; cached finalized markets are
skipped).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from polylab import config

log = logging.getLogger("polylab.data")

# Wire order of the recorder's summary series (src/agg.rs SUM_FIELDS).
SUM_FIELDS: list[str] = [
    "bb", "ba", "bid_sz", "ask_sz", "bid_cnt", "ask_cnt", "bid_near", "ask_near",
    "b_add_n", "b_add_sz", "b_can_n", "b_can_sz", "b_fill_n", "b_fill_sz",
    "a_add_n", "a_add_sz", "a_can_n", "a_can_sz", "a_fill_n", "a_fill_sz",
    "ub_n", "ub_sz", "us_n", "us_sz", "db_n", "db_sz", "ds_n", "ds_sz",
    "tr_px", "obs",
]
STATE_FIELDS: list[str] = SUM_FIELDS[:8]
FLOW_FIELDS: list[str] = SUM_FIELDS[8:20]
TRADE_FIELDS: list[str] = SUM_FIELDS[20:28]

PRE_WINDOW_S = 600          # 1 s buckets start this long before t0
FINE_BUCKET_MS = 1_000
COARSE_BUCKET_MS = 60_000
MAX_BUCKETS = 2048          # per request (src/agg.rs)
TWAP_WINDOW_S = 60          # src/btc.rs
TWAP_LAG_S = 3
MAX_HOLE_S = 10             # longest spot hole the TWAP reconstruction bridges
STREAM_MAX_AGE_S = 10       # a recorded TWAP tick older than this is not "the TWAP at t"
TICK_DTYPE = np.dtype([("ts", "<i8"), ("price", "<f8")])

META_API_FIELDS = ["twap_open", "twap_open_src", "twap_close", "twap_close_src",
                   "btc_open", "btc_close", "resolution_source"]


# ---------------------------------------------------------------------------------------
# paths (read from config at call time so tests can redirect them)
# ---------------------------------------------------------------------------------------

def data_dir() -> Path:
    return Path(config.DATA_DIR)


def cache_dir() -> Path:
    return Path(config.CACHE_DIR)


def market_cache_path(market_id: int, cache: Path | None = None) -> Path:
    return (cache or cache_dir()) / "markets" / f"{int(market_id)}.parquet"


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    df.to_parquet(tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------
# BTC spot / TWAP price files
# ---------------------------------------------------------------------------------------

def read_ticks(kind: str, root: Path | None = None) -> pd.DataFrame:
    """All ticks of ``data/<kind>/*.bin`` (kind = ``btc`` or ``twap``), sorted by time.

    Returns columns ``ts_ms`` (int64) and ``price`` (float64). Invalid records are
    dropped; of duplicated timestamps the first recorded value is kept (as ``btc.rs``).
    """
    folder = (root or data_dir()) / kind
    parts = [np.fromfile(p, dtype=TICK_DTYPE) for p in sorted(folder.glob("*.bin"))]
    arr = np.concatenate(parts) if parts else np.empty(0, dtype=TICK_DTYPE)
    ok = (arr["ts"] > 0) & np.isfinite(arr["price"]) & (arr["price"] > 0)
    df = pd.DataFrame({"ts_ms": arr["ts"][ok], "price": arr["price"][ok]})
    df = df.sort_values("ts_ms", kind="stable").drop_duplicates("ts_ms", keep="first")
    return df.reset_index(drop=True)


def ticks_to_grid(ticks: pd.DataFrame, start_s: int | None = None, end_s: int | None = None) -> pd.DataFrame:
    """Put ticks on a 1 s grid ``ts_s`` (inclusive range).

    A tick stamped ``ts_ms`` belongs to second ``floor(ts_ms / 1000)``; the last tick of a
    second is that second's price. ``price`` is forward-filled (the latest price known at
    the end of that second... i.e. at ``ts_s``, since ticks are whole seconds); ``tick``
    marks seconds with a real tick and ``age_s`` counts seconds since the last real tick
    (a large sentinel before the first one).
    """
    secs = ticks["ts_ms"].to_numpy() // 1000
    prices = ticks["price"].to_numpy()
    if len(secs) == 0:
        return pd.DataFrame({"ts_s": np.empty(0, np.int64), "price": np.empty(0), "tick": np.empty(0, bool),
                             "age_s": np.empty(0, np.int32)})
    lo = int(secs.min()) if start_s is None else int(start_s)
    hi = int(secs.max()) if end_s is None else int(end_s)
    keep = (secs >= lo) & (secs <= hi)
    secs, prices = secs[keep], prices[keep]
    # last tick of each second wins
    last = np.r_[secs[1:] != secs[:-1], True] if len(secs) else np.empty(0, bool)
    secs, prices = secs[last], prices[last]
    n = hi - lo + 1
    raw = np.full(n, np.nan)
    raw[secs - lo] = prices
    tick = ~np.isnan(raw)
    idx = np.where(tick, np.arange(n), -1)
    idx = np.maximum.accumulate(idx)
    price = np.where(idx >= 0, raw[np.maximum(idx, 0)], np.nan)
    age = np.where(idx >= 0, np.arange(n) - idx, 10**9).astype(np.int64)
    return pd.DataFrame({"ts_s": np.arange(lo, hi + 1, dtype=np.int64), "price": price, "tick": tick,
                         "age_s": np.minimum(age, 2**31 - 1).astype(np.int32)})


def causal_twap_estimate(price: np.ndarray, age_s: np.ndarray) -> np.ndarray:
    """60 s TWAP reconstructed from a 1 s spot grid, strictly causal.

    ``est[s] = mean(spot[s-62 .. s-3])`` (the recorder's definition), where a second
    without a tick takes the last earlier tick if that is at most ``MAX_HOLE_S`` old and is
    missing otherwise (then the estimate is NaN). Unlike the recorder (geometric
    interpolation between neighbours), forward-filling never uses a later tick.
    """
    spot = np.where(age_s <= MAX_HOLE_S, price, np.nan)
    s = pd.Series(spot)
    mean = s.rolling(TWAP_WINDOW_S, min_periods=TWAP_WINDOW_S).mean().to_numpy()
    out = np.full(len(spot), np.nan)
    out[TWAP_LAG_S:] = mean[: len(spot) - TWAP_LAG_S]
    return out


def build_price_grids(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(btc_1s, twap_1s) grids over the span of the spot recording."""
    spot = read_ticks("btc", root)
    stream = read_ticks("twap", root)
    btc = ticks_to_grid(spot)
    if btc.empty:
        raise RuntimeError("no BTC ticks found")
    lo, hi = int(btc.ts_s.iloc[0]), int(btc.ts_s.iloc[-1])
    est = causal_twap_estimate(btc.price.to_numpy(), btc.age_s.to_numpy())
    tw = ticks_to_grid(stream, lo, hi)
    if tw.empty:
        tw_price = np.full(len(btc), np.nan)
    else:
        tw_price = np.where(tw.age_s.to_numpy() <= STREAM_MAX_AGE_S, tw.price.to_numpy(), np.nan)
    use_stream = np.isfinite(tw_price)
    twap = np.where(use_stream, tw_price, est)
    src = np.where(use_stream, "stream", np.where(np.isfinite(est), "estimate", "none"))
    twap_df = pd.DataFrame({"ts_s": btc.ts_s.to_numpy(), "twap": twap, "src": pd.Categorical(src),
                            "twap_stream": tw_price, "twap_est": est})
    return btc, twap_df


def refresh_prices(root: Path | None = None, cache: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild ``btc_1s.parquet`` and ``twap_1s.parquet`` (cheap: a few seconds)."""
    cache = cache or cache_dir()
    btc, twap = build_price_grids(root)
    _atomic_parquet(btc, cache / "btc_1s.parquet")
    _atomic_parquet(twap, cache / "twap_1s.parquet")
    return btc, twap


def load_btc_1s(cache: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((cache or cache_dir()) / "btc_1s.parquet")


def load_twap_1s(cache: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((cache or cache_dir()) / "twap_1s.parquet")


# ---------------------------------------------------------------------------------------
# market metadata
# ---------------------------------------------------------------------------------------

def read_market_files(root: Path | None = None) -> pd.DataFrame:
    """One row per ``data/markets/<day>/<id>.json`` (all markets, resolved or not)."""
    rows: list[dict[str, Any]] = []
    for path in sorted((root or data_dir()).glob("markets/*/*.json")):
        try:
            m = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:  # a file being written right now
            log.warning("skip %s: %s", path, e)
            continue
        st = m.get("stats") or {}
        rows.append({
            "id": int(m["id"]), "t0_ms": int(m["start_ms"]), "end_ms": int(m["end_ms"]),
            "created_ms": m.get("created_ms"), "first_ts": m.get("first_ts"), "last_ts": m.get("last_ts"),
            "resolved_ms": m.get("resolved_ms"), "winner": m.get("winner"), "finalized": bool(m.get("finalized")),
            "n_events": st.get("events"), "n_trades": st.get("trades"), "n_gaps": st.get("gaps"),
            "book_mismatches": st.get("book_mismatches"), "forced_resyncs": st.get("forced_resyncs"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates("id").set_index("id").sort_index()


def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "polylab-research"
    # The recorder's gzip-compressed *streamed* CSV responses end without a valid final
    # chunk (requests/urllib3 raise "Response ended prematurely"); plain bodies are fine.
    s.headers["Accept-Encoding"] = "identity"
    return s


def _get(session, url: str, params: dict[str, Any] | None = None, tries: int = 4) -> Any:
    delay = 1.0
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
            if 400 <= r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code} {url}: {r.text[:200]}")
        except RuntimeError:
            raise
        except Exception as e:  # connection problems: retry
            if attempt == tries - 1:
                raise
            log.debug("retry %s: %s", url, e)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"giving up on {url}")


def fetch_market_api(session, market_id: int, api: str | None = None) -> dict[str, Any]:
    """Boundary prices etc. of one market from ``GET /api/markets/<id>``."""
    r = _get(session, f"{api or config.API_BASE}/api/markets/{int(market_id)}")
    d = r.json()
    return {k: d.get(k) for k in META_API_FIELDS}


def refresh_meta(root: Path | None = None, cache: Path | None = None, api: str | None = None,
                 workers: int = config.API_CONCURRENCY) -> pd.DataFrame:
    """Update ``meta.parquet``: file metadata for all markets + API boundary prices for
    finalized markets (fetched once; refetched only if previously missing)."""
    cache = cache or cache_dir()
    files = read_market_files(root)
    path = cache / "meta.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    meta = files.copy()
    for k in META_API_FIELDS:
        meta[k] = old[k].reindex(meta.index) if k in old.columns else None
    have = (old["api_ok"].reindex(meta.index).fillna(False).astype(bool)
            if "api_ok" in old.columns else pd.Series(False, index=meta.index))
    meta["api_ok"] = have
    todo = meta.index[meta.finalized & ~meta.api_ok].tolist()
    log.info("meta: %d markets, %d need API details", len(meta), len(todo))
    if todo:
        session = _session()
        results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(workers, config.API_CONCURRENCY)) as ex:
            futs = {ex.submit(fetch_market_api, session, i, api): i for i in todo}
            for f in as_completed(futs):
                i = futs[f]
                try:
                    results[i] = f.result()
                except Exception as e:
                    log.warning("market %d details failed: %s", i, e)
        for i, d in results.items():
            for k in META_API_FIELDS:
                meta.at[i, k] = d.get(k)
            meta.at[i, "api_ok"] = True
    for k in ("twap_open", "twap_close", "btc_open", "btc_close"):
        meta[k] = pd.to_numeric(meta[k], errors="coerce").astype(float)
    for k in ("twap_open_src", "twap_close_src", "resolution_source", "winner"):
        meta[k] = meta[k].astype(object).where(meta[k].notna(), None)
    meta["api_ok"] = meta["api_ok"].astype(bool)
    _atomic_parquet(meta, path)
    return load_meta(cache)        # same dtypes as every later load_meta()


def load_meta(cache: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((cache or cache_dir()) / "meta.parquet")


# ---------------------------------------------------------------------------------------
# per-market order-book summaries
# ---------------------------------------------------------------------------------------

def parse_summary_csv(text: str, bucket_ms: int) -> pd.DataFrame:
    """Parse a summary export into typed columns (empty cell -> NaN)."""
    df = pd.read_csv(io.StringIO(text), dtype={"btc_twap_src": "string"})
    df = df.drop(columns=["bucket_start_utc"])
    out = pd.DataFrame({"bucket_start_ms": df["bucket_start_ms"].astype(np.int64)})
    out["bucket_ms"] = np.int32(bucket_ms)
    for c in SUM_FIELDS:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    out["btc_usd"] = pd.to_numeric(df["btc_usd"], errors="coerce").astype(np.float64)
    out["btc_twap_usd"] = pd.to_numeric(df["btc_twap_usd"], errors="coerce").astype(np.float64)
    out["btc_twap_src"] = df["btc_twap_src"].fillna("").astype(str)
    return out


def fetch_summary(session, market_id: int, t0_ms: int, t1_ms: int, bucket_ms: int,
                  api: str | None = None) -> pd.DataFrame:
    if t1_ms <= t0_ms:
        return parse_summary_csv(",".join(["bucket_start_utc", "bucket_start_ms", *SUM_FIELDS,
                                           "btc_usd", "btc_twap_usd", "btc_twap_src"]) + "\n", bucket_ms)
    r = _get(session, f"{api or config.API_BASE}/api/markets/{int(market_id)}/export.csv",
             {"kind": "summary", "t0": int(t0_ms), "t1": int(t1_ms), "bucket": int(bucket_ms)})
    return parse_summary_csv(r.text, bucket_ms)


def market_ranges(t0_ms: int, created_ms: int | None) -> list[tuple[int, int, int]]:
    """The two requested ranges ``(start_ms, end_ms, bucket_ms)`` of one market.

    Coarse 60 s buckets are aligned so that the last one ends exactly at ``t0 - 600 s``
    (where the 1 s buckets start) and reach back to the market's creation (<= 2048).
    """
    fine_start = t0_ms - PRE_WINDOW_S * 1000
    fine = (fine_start, t0_ms + config.PERIOD_S * 1000, FINE_BUCKET_MS)
    created = int(created_ms) if created_ms is not None and not pd.isna(created_ms) else fine_start - 86_400_000
    n = min(MAX_BUCKETS, max(0, -(-(fine_start - created) // COARSE_BUCKET_MS)))
    coarse = (fine_start - n * COARSE_BUCKET_MS, fine_start, COARSE_BUCKET_MS)
    return [coarse, fine]


def extract_market(session, market_id: int, t0_ms: int, created_ms: int | None,
                   cache: Path | None = None, api: str | None = None) -> Path:
    """Fetch and cache the summary rows of one market; returns the parquet path."""
    parts = [fetch_summary(session, market_id, a, b, w, api) for a, b, w in market_ranges(t0_ms, created_ms)]
    df = pd.concat(parts, ignore_index=True).sort_values("bucket_start_ms", kind="stable")
    path = market_cache_path(market_id, cache)
    _atomic_parquet(df.reset_index(drop=True), path)
    return path


def load_market(market_id: int, cache: Path | None = None) -> pd.DataFrame | None:
    """Cached summary rows of one market, or None if not extracted."""
    p = market_cache_path(market_id, cache)
    return pd.read_parquet(p) if p.exists() else None


def refresh_markets(meta: pd.DataFrame, cache: Path | None = None, api: str | None = None,
                    workers: int = config.API_CONCURRENCY, force: bool = False) -> dict[str, int]:
    """Extract every resolved (finalized, winner Up/Down) market not cached yet."""
    cache = cache or cache_dir()
    resolved = meta[meta.finalized & meta.winner.isin(["Up", "Down"])]
    todo = [i for i in resolved.index if force or not market_cache_path(i, cache).exists()]
    log.info("markets: %d resolved, %d to extract", len(resolved), len(todo))
    done = failed = 0
    if not todo:
        return {"resolved": len(resolved), "extracted": 0, "failed": 0}
    session = _session()
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=min(workers, config.API_CONCURRENCY)) as ex:
        futs = {ex.submit(extract_market, session, i, int(resolved.at[i, "t0_ms"]),
                          resolved.at[i, "created_ms"], cache, api): i for i in todo}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as e:
                failed += 1
                log.warning("market %d failed: %s", futs[f], e)
            if (done + failed) % 200 == 0:
                log.info("  %d/%d (%.0f s)", done + failed, len(todo), time.time() - t_start)
    return {"resolved": len(resolved), "extracted": done, "failed": failed}


def refresh(root: Path | None = None, cache: Path | None = None, api: str | None = None,
            force: bool = False) -> dict[str, Any]:
    """Incremental refresh of every cache (meta, price grids, per-market summaries)."""
    cache = cache or cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    meta = refresh_meta(root, cache, api)
    btc, twap = refresh_prices(root, cache)
    stats = refresh_markets(meta, cache, api, force=force)
    return {"markets": len(meta), "btc_seconds": len(btc),
            "twap_src": twap["src"].value_counts().to_dict(), **stats}


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract polybot recordings into research/cache/")
    ap.add_argument("--refresh", action="store_true", help="incremental refresh of all caches")
    ap.add_argument("--force", action="store_true", help="re-extract markets already cached")
    ap.add_argument("--prices-only", action="store_true", help="only rebuild the BTC/TWAP 1 s grids")
    args = ap.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.prices_only:
        btc, twap = refresh_prices()
        print(f"btc_1s: {len(btc)} s; twap src: {twap['src'].value_counts().to_dict()}")
        return 0
    if not (args.refresh or args.force):
        ap.print_help()
        return 1
    print(json.dumps(refresh(force=args.force), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
