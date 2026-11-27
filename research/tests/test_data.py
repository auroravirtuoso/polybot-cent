"""Tests for polylab.data (extraction; hermetic except one optional live-API check)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polylab import config, data

T = 1_795_132_800  # a period start (seconds)


def write_bin(path: Path, ticks: list[tuple[int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.array(ticks, dtype=data.TICK_DTYPE).tofile(path)


def test_read_ticks_sorts_dedupes_and_drops_invalid(tmp_path: Path) -> None:
    write_bin(tmp_path / "btc" / "2026-11-20.bin",
              [(T * 1000 + 2000, 3.0), (T * 1000, 1.0), (T * 1000 + 1000, 2.0), (T * 1000 + 1000, 99.0),
               (0, 5.0), (T * 1000 + 3000, float("nan")), (T * 1000 + 4000, -1.0)])
    write_bin(tmp_path / "btc" / "2026-11-21.bin", [(T * 1000 + 5000, 6.0)])
    df = data.read_ticks("btc", tmp_path)
    assert df.ts_ms.tolist() == [T * 1000, T * 1000 + 1000, T * 1000 + 2000, T * 1000 + 5000]
    assert df.price.tolist() == [1.0, 2.0, 3.0, 6.0]          # first value of a duplicate stays
    assert data.read_ticks("twap", tmp_path).empty


def test_ticks_to_grid_forward_fills_and_counts_age() -> None:
    ticks = pd.DataFrame({"ts_ms": [T * 1000, T * 1000 + 1200, T * 1000 + 1800, T * 1000 + 4000],
                          "price": [1.0, 2.0, 2.5, 4.0]})
    g = data.ticks_to_grid(ticks)
    assert g.ts_s.tolist() == [T, T + 1, T + 2, T + 3, T + 4]
    assert g.price.tolist() == [1.0, 2.5, 2.5, 2.5, 4.0]       # last tick of a second wins
    assert g.tick.tolist() == [True, True, False, False, True]
    assert g.age_s.tolist() == [0, 0, 1, 2, 0]
    g2 = data.ticks_to_grid(ticks, T - 2, T + 5)
    assert np.isnan(g2.price[:2]).all() and g2.age_s[0] > 10**6 and g2.price.iloc[-1] == 4.0


def test_causal_twap_estimate_definition_and_causality() -> None:
    rng = np.random.default_rng(0)
    n = 400
    price = 60_000 + np.cumsum(rng.normal(0, 5, n))
    age = np.zeros(n, dtype=np.int64)
    est = data.causal_twap_estimate(price, age)
    s = 200
    assert est[s] == pytest.approx(price[s - 62: s - 2].mean(), rel=1e-12)
    assert np.isnan(est[:62]).all() and np.isfinite(est[62])
    # changing prices after s never changes est[<= s]
    p2 = price.copy()
    p2[s + 1:] *= 1.5
    np.testing.assert_array_equal(data.causal_twap_estimate(p2, age)[: s + 1], est[: s + 1])
    # a stale stretch (> MAX_HOLE_S since the last tick) makes the windows covering it NaN
    age2 = age.copy()
    age2[100:115] = np.arange(1, 16)
    est2 = data.causal_twap_estimate(price, age2)
    assert np.isnan(est2[100 + data.MAX_HOLE_S + 3]) and np.isfinite(est2[99])


def test_build_price_grids_prefers_stream(tmp_path: Path) -> None:
    secs = np.arange(T - 200, T + 200)
    write_bin(tmp_path / "btc" / "d.bin", [(int(s) * 1000, 100.0 + i) for i, s in enumerate(secs)])
    write_bin(tmp_path / "twap" / "d.bin", [(int(s) * 1000, 50.0) for s in secs[300:]])
    btc, tw = data.build_price_grids(tmp_path)
    assert len(btc) == len(tw) == len(secs)
    assert (tw.src.iloc[300:] == "stream").all() and (tw.twap.iloc[300:] == 50.0).all()
    assert (tw.src.iloc[70:300] == "estimate").all() and (tw.src.iloc[:62] == "none").all()
    # the stream stays valid for STREAM_MAX_AGE_S seconds after its last tick only
    assert np.isfinite(tw.twap_stream).sum() == 100


SAMPLE_CSV = """bucket_start_utc,bucket_start_ms,bb,ba,bid_sz,ask_sz,bid_cnt,ask_cnt,bid_near,ask_near,b_add_n,b_add_sz,b_can_n,b_can_sz,b_fill_n,b_fill_sz,a_add_n,a_add_sz,a_can_n,a_can_sz,a_fill_n,a_fill_sz,ub_n,ub_sz,us_n,us_sz,db_n,db_sz,ds_n,ds_sz,tr_px,obs,btc_usd,btc_twap_usd,btc_twap_src
2026-11-24T23:59:55.000Z,1795564795000,0.52,0.53,161331.3,158408.5,707,391,2926.21,4648.93,55,3116.29,51,2860.19,0,0,34,2662.87,30,2720.68,1,9.44,1,9.433963,0,0,0,0,0,0,0.53,1,59746,59741.02,estimate
2026-11-20T00:09:59.000Z,1795564796000,,0.001,0,221342.2,0,1208,0,203970.5,0,0,0,0,0,0,39,2035,49,1265,0,0,0,0,0,0,0,0,0,0,,0.5,,,
"""


def test_parse_summary_csv() -> None:
    df = data.parse_summary_csv(SAMPLE_CSV, 1000)
    assert list(df.columns) == ["bucket_start_ms", "bucket_ms", *data.SUM_FIELDS, "btc_usd", "btc_twap_usd", "btc_twap_src"]
    assert df.bucket_start_ms.dtype == np.int64 and (df.bucket_ms == 1000).all()
    assert df.bb.iloc[0] == pytest.approx(0.52) and np.isnan(df.bb.iloc[1]) and np.isnan(df.tr_px.iloc[1])
    assert df.btc_twap_src.tolist() == ["estimate", ""] and np.isnan(df.btc_usd.iloc[1])
    assert df.ub_sz.iloc[0] == pytest.approx(9.433963, rel=1e-6)


def test_market_ranges_are_aligned() -> None:
    t0 = T * 1000
    coarse, fine = data.market_ranges(t0, t0 - 86_400_000 + 12_345)
    assert fine == (t0 - 600_000, t0 + 300_000, 1000)
    assert coarse[1] == t0 - 600_000 and coarse[2] == 60_000
    n = (coarse[1] - coarse[0]) // 60_000
    assert coarse[0] <= t0 - 86_400_000 + 12_345 and n <= data.MAX_BUCKETS and (coarse[1] - coarse[0]) % 60_000 == 0
    coarse, _ = data.market_ranges(t0, t0 - 10 * 86_400_000)       # capped at 2048 buckets
    assert (coarse[1] - coarse[0]) // 60_000 == data.MAX_BUCKETS


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text, self.status_code = text, status

    def json(self):
        return json.loads(self.text)


class FakeSession:
    """Serves summary exports made from a deterministic function of the bucket start."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def get(self, url: str, params=None, timeout=None) -> FakeResponse:
        self.calls.append({"url": url, **(params or {})})
        if params is None:
            return FakeResponse(json.dumps({"twap_open": 1.0, "twap_open_src": "stream", "twap_close": 2.0,
                                            "twap_close_src": "estimate", "btc_open": 3.0, "btc_close": 4.0,
                                            "resolution_source": None, "other": 1}))
        t0, t1, w = int(params["t0"]), int(params["t1"]), int(params["bucket"])
        header = SAMPLE_CSV.splitlines()[0]
        rows = [header]
        for s in range(t0, t1, w):
            vals = [str((s // w) % 7 / 10)] * len(data.SUM_FIELDS)
            rows.append(f"x,{s}," + ",".join(vals) + ",60000,59999,stream")
        return FakeResponse("\n".join(rows) + "\n")


def test_extract_market_writes_both_resolutions(tmp_path: Path) -> None:
    sess = FakeSession()
    t0 = T * 1000
    path = data.extract_market(sess, T, t0, t0 - 3_600_000, cache=tmp_path)
    df = pd.read_parquet(path)
    assert (df.bucket_ms == 1000).sum() == 900 and (df.bucket_ms == 60_000).sum() == 50
    assert df.bucket_start_ms.is_monotonic_increasing
    fine = df[df.bucket_ms == 1000]
    assert fine.bucket_start_ms.iloc[0] == t0 - 600_000 and fine.bucket_start_ms.iloc[-1] == t0 + 299_000
    coarse = df[df.bucket_ms == 60_000]
    assert coarse.bucket_start_ms.iloc[-1] + 60_000 == t0 - 600_000
    assert data.load_market(T, tmp_path).equals(df) and data.load_market(T + 300, tmp_path) is None
    assert data.fetch_market_api(sess, T)["twap_close_src"] == "estimate"


def test_read_market_files(tmp_path: Path) -> None:
    d = tmp_path / "markets" / "2026-11-20"
    d.mkdir(parents=True)
    for k, winner in enumerate(["Up", None]):
        i = T + 300 * k
        (d / f"{i}.json").write_text(json.dumps({
            "id": i, "start_ms": i * 1000, "end_ms": i * 1000 + 300_000, "created_ms": i * 1000 - 86_400_000,
            "winner": winner, "finalized": winner is not None, "stats": {"gaps": k, "events": 10, "trades": 2}}))
    (d / "broken.json").write_text("{")
    m = data.read_market_files(tmp_path)
    assert m.index.tolist() == [T, T + 300] and m.winner.iloc[0] == "Up" and pd.isna(m.winner.iloc[1])
    assert m.finalized.tolist() == [True, False] and m.n_gaps.tolist() == [0, 1]


@pytest.mark.skipif(not __import__("os").environ.get("POLYLAB_LIVE_TESTS"), reason="set POLYLAB_LIVE_TESTS=1")
def test_live_api_summary_semantics() -> None:  # pragma: no cover - needs the running recorder
    sess = data._session()
    m = data.read_market_files()
    i = int(m[m.finalized].index[-1])
    t0 = i * 1000
    df = data.fetch_summary(sess, i, t0 - 5_000, t0 + 5_000, 1000)
    assert len(df) == 10 and (df.bucket_start_ms.diff().dropna() == 1000).all()
    api = data.fetch_market_api(sess, i)
    # the bucket starting at t0 carries the TWAP at t0 (= price to beat)
    assert df.btc_twap_usd.iloc[5] == pytest.approx(api["twap_open"], abs=0.01)
    assert config.API_CONCURRENCY <= 4


def test_refresh_meta_and_markets_are_incremental(tmp_path: Path, monkeypatch) -> None:
    """API details are fetched once per finalized market; only resolved markets are
    extracted, and cached ones are skipped on the next run (SPEC: incremental refresh)."""
    d = tmp_path / "data" / "markets" / "2026-11-20"
    d.mkdir(parents=True)
    for k, (winner, fin) in enumerate([("Up", True), ("Down", True), (None, False)]):
        i = T + 300 * k
        (d / f"{i}.json").write_text(json.dumps({
            "id": i, "start_ms": i * 1000, "end_ms": i * 1000 + 300_000, "created_ms": i * 1000 - 3_600_000,
            "winner": winner, "finalized": fin, "stats": {}}))
    sess = FakeSession()
    monkeypatch.setattr(data, "_session", lambda: sess)
    cache = tmp_path / "cache"
    meta = data.refresh_meta(tmp_path / "data", cache, api="http://x")
    n_api = sum(1 for c in sess.calls if "export" not in c["url"])
    assert n_api == 2 and meta.api_ok.tolist() == [True, True, False]
    assert meta.twap_open.tolist()[:2] == [1.0, 1.0] and np.isnan(meta.twap_open.iloc[2])
    assert meta.twap_open_src.iloc[0] == "stream" and pd.isna(meta.twap_open_src.iloc[2])
    meta2 = data.refresh_meta(tmp_path / "data", cache, api="http://x")
    assert sum(1 for c in sess.calls if "export" not in c["url"]) == n_api        # nothing refetched
    pd.testing.assert_frame_equal(meta2, data.load_meta(cache))
    st = data.refresh_markets(meta2, cache, api="http://x")
    assert st == {"resolved": 2, "extracted": 2, "failed": 0}
    assert data.load_market(T, cache) is not None and data.load_market(T + 600, cache) is None
    calls = len(sess.calls)
    assert data.refresh_markets(meta2, cache, api="http://x")["extracted"] == 0 and len(sess.calls) == calls
