"""Integration tests: dataset -> pipeline -> models -> metrics / backtest.

Synthetic tests check the pipeline's contract (chronological split, train-only fitting, no
look-ahead in sequences, Split.extra semantics). Real-data tests run on the cached dataset
at offset 0 and are skipped when the cache has not been built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from polylab import backtest, config, features, metrics, pipeline
from polylab.models import registry
from polylab.models.base import Split

# --------------------------------------------------------------------------------------
# synthetic table
# --------------------------------------------------------------------------------------

N, F, L = 300, 6, 20


def _synthetic(n: int = N, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = 1_800_000_000 + 300 * np.arange(n, dtype=np.int64)
    X = rng.normal(size=(n, F)) * np.arange(1, F + 1) + np.arange(F)
    X[:, -1] = 1.0                                         # a constant column (std 0 on train)
    ret = 3.0 * X[:, 0] + rng.normal(size=n)
    y = (ret >= 0).astype(np.int64)
    ptb = 90_000 + np.cumsum(rng.normal(size=n))
    prev = np.r_[0.0, np.where(y[:-1] == 1, 1.0, -1.0)]
    m1 = np.r_[0.0, ret[:-1]]
    prev2 = np.r_[0.0, prev[:-1]]
    m2 = np.r_[0.0, m1[:-1]]
    df = pd.DataFrame({
        "t0_ms": ids * 1000, "offset_s": 0, "y": y, "ret_bp": ret, "ptb": ptb,
        "mkt_p_up": np.clip(0.5 + 0.1 * X[:, 0], 0.01, 0.99), "up_bid": 0.45, "up_ask": 0.55,
        "btc_tau": ptb + 5 * X[:, 0], "twap_tau": ptb + 1.0,
        **{f"f_x{j}": X[:, j] for j in range(F)},
        "f_hist_prev1": prev, "f_hist_prev2": prev2, "f_hist_margin1_bp": m1, "f_hist_margin2_bp": m2,
    }, index=pd.Index(ids, name="market_id"))
    P = ptb[:, None] + rng.normal(size=(n, L)).cumsum(axis=1)
    P[:, -1] = df["btc_tau"].to_numpy()
    return df, P


def test_chronological_split_partitions_in_time_order() -> None:
    sp = pipeline.chronological_split(2180)
    assert [len(p) for p in sp] == [1570, 174, 436]
    allidx = np.concatenate(sp)
    np.testing.assert_array_equal(allidx, np.arange(2180))       # disjoint, ordered, complete
    sp2 = pipeline.chronological_split(100, 0.5, 0.0)
    assert [len(p) for p in sp2] == [50, 0, 50]
    with pytest.raises(ValueError):
        pipeline.chronological_split(2)
    df, _ = _synthetic()
    b = pipeline.chronological_split(df).boundaries(df)
    assert b["train"]["last_id"] < b["valid"]["first_id"] < b["test"]["first_id"]


def test_make_splits_contract_and_train_only_fitting() -> None:
    df, P = _synthetic()
    sp = pipeline.chronological_split(df)
    tr, va, te = pipeline.make_splits(df, window=5, split=sp, price_hist=P)
    cols = pipeline.feature_columns(df)
    for s, rows in zip((tr, va, te), sp):
        assert isinstance(s, Split) and len(s) == len(rows)
        assert s.X_tab.dtype == np.float32 and s.X_seq.shape == (len(rows), 5, len(cols))
        np.testing.assert_array_equal(s.X_seq[:, -1], s.X_tab)
        np.testing.assert_array_equal(s.ids, df.index.to_numpy()[rows])
        assert s.feature_names == cols and s.offset_s == 0
        assert s.price_hist.shape == (len(rows), L) and np.isfinite(s.X_seq).all()
        for v in s.extra.values():
            assert len(v) == len(s) and v.flags.writeable
        for a in (s.X_tab, s.X_seq, s.y, s.ret_bp, s.price_hist, s.ptb, s.mkt_p_up, s.ids):
            assert a.flags.writeable                     # pandas CoW views would be read-only
    # standardised with train statistics: train columns have mean 0, sd 1 (constant -> 0)
    const = cols.index(f"f_x{F - 1}")
    var = [j for j in range(len(cols)) if j != const]
    np.testing.assert_allclose(tr.X_tab[:, var].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(tr.X_tab[:, var].std(0), 1, atol=1e-5)
    np.testing.assert_array_equal(tr.X_tab[:, const], 0)
    # the first test window reaches back into the valid rows (earlier markets)
    np.testing.assert_array_equal(te.X_seq[0, :-1], va.X_tab[-4:])
    # train-only: rewriting every valid/test feature and label leaves train identical
    df2 = df.copy()
    later = df2.index[len(sp.train):]
    df2.loc[later, cols] = 1e3
    df2.loc[later, "y"] = 1 - df2.loc[later, "y"]
    for fsm in ("all", "lightgbm"):
        a = pipeline.make_splits(df, window=5, fs_method=fsm, split=sp, price_hist=P)[0]
        b = pipeline.make_splits(df2, window=5, fs_method=fsm, split=sp, price_hist=P)[0]
        assert a.feature_names == b.feature_names
        np.testing.assert_array_equal(a.X_seq, b.X_seq)
    # and a perturbation after test row k leaves test rows <= k unchanged (no look-ahead)
    df3 = df.copy()
    k = sp.test[10]
    df3.loc[df3.index[k + 1:], cols] += 7.0
    t1 = pipeline.make_splits(df, window=5, split=sp, price_hist=P)[2]
    t3 = pipeline.make_splits(df3, window=5, split=sp, price_hist=P)[2]
    np.testing.assert_array_equal(t1.X_seq[:11], t3.X_seq[:11])
    assert not np.array_equal(t1.X_seq[11:], t3.X_seq[11:])


def test_split_extra_semantics() -> None:
    df, P = _synthetic()
    df.loc[df.index[5], "f_hist_prev2"] = 0.0           # unknown second lag
    ex = pipeline.split_extra(df, P)
    prev = df["f_hist_prev1"].to_numpy()
    assert np.isnan(ex["prev1_up"][0])
    np.testing.assert_array_equal(ex["prev1_up"][1:], (prev[1:] > 0).astype(float))
    np.testing.assert_array_equal(ex["prev1_up"][1:], df["y"].to_numpy()[:-1])
    assert ex["prev_ret_bp"].shape == (N, 2) and np.isnan(ex["prev_ret_bp"][5, 1])
    np.testing.assert_allclose(ex["prev_ret_bp"][1:, 0], df["ret_bp"].to_numpy()[:-1])
    np.testing.assert_allclose(ex["spot_minus_twap"], df.btc_tau - df.twap_tau)
    np.testing.assert_allclose(ex["spot_minus_ptb"], df.btc_tau - df.ptb)
    # missing spot falls back to the last 1-min close
    df.loc[df.index[3], "btc_tau"] = np.nan
    ex = pipeline.split_extra(df, P)
    assert ex["spot_minus_ptb"][3] == pytest.approx(P[3, -1] - df.ptb.iloc[3])


def test_prep_reuse_and_concat() -> None:
    df, P = _synthetic()
    sp = pipeline.chronological_split(df)
    prep = pipeline.fit_preprocessor(df.iloc[sp.train], pipeline.feature_columns(df), "corr_filter",
                                     seed=0)
    tr, va, te = pipeline.make_splits(df, window=3, split=sp, prep=prep, price_hist=P)
    assert tr.feature_names == prep.output_names and "f_x0" in tr.feature_names
    assert pipeline.feature_columns(df, exclude=("f_hist_*", "f_x1")) == [f"f_x{j}" for j in range(F) if j != 1]
    with pytest.raises(ValueError):
        pipeline.make_splits(df, feature_cols=["f_x0"], split=sp, prep=prep, price_hist=P)
    tv = pipeline.concat_splits(tr, va)
    assert len(tv) == len(tr) + len(va) and set(tv.extra) == set(tr.extra)
    np.testing.assert_array_equal(tv.ids, df.index.to_numpy()[: len(tv)])
    with pytest.raises(ValueError):
        pipeline.concat_splits(va, tr)


def test_pipeline_with_models_on_synthetic() -> None:
    df, P = _synthetic()
    tr, va, te = pipeline.make_splits(df, window=5, price_hist=P)
    for name in ("logreg", "market", "spot_vs_twap", "prev_outcome", "bart_tree", "arima", "mlp"):
        m = registry.get(name)().fit(tr, va, seed=0)
        p = m.predict_proba(te)
        assert p.shape == (len(te),) and np.isfinite(p).all()
    acc = metrics.classification_metrics(te.y, registry.get("logreg")().fit(tr, va, 0).predict_proba(te))
    assert acc["accuracy"] > 0.8                         # y is driven by f_x0


# --------------------------------------------------------------------------------------
# real cached data (offset 0)
# --------------------------------------------------------------------------------------

_real = pytest.mark.skipif(not features.dataset_path(0).exists(), reason="dataset cache not built")


@pytest.fixture(scope="module")
def real() -> tuple[pd.DataFrame, pipeline.ChronoSplit, tuple[Split, Split, Split]]:
    df = pipeline.load_dataset(0)
    sp = pipeline.chronological_split(df)
    return df, sp, pipeline.make_splits(df, window=7, split=sp)


@_real
def test_real_dataset_splits(real) -> None:
    df, sp, (tr, va, te) = real
    assert df.index.is_monotonic_increasing and len(df) > 1000
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr.ids[-1] < va.ids[0] < te.ids[0]
    for s in (tr, va, te):
        assert np.isfinite(s.X_seq).all() and np.isfinite(s.price_hist).all()
        assert set(np.unique(s.y)) <= {0, 1}
        assert s.n_features == len(features.feature_names(0))
        # last 1-min close is the spot at tau (rounded to f32 in the recorder)
        np.testing.assert_allclose(s.price_hist[:, -1], df.loc[s.ids, "btc_tau"], rtol=1e-6)
        assert np.all(np.isfinite(s.extra["spot_minus_twap"]))
        np.testing.assert_array_equal(s.y, df.loc[s.ids, "y"].to_numpy())
    # standardisation statistics come from the train rows only
    cols = pipeline.feature_columns(df)
    prep = pipeline.fit_preprocessor(df.iloc[sp.train], cols)
    np.testing.assert_allclose(prep.mean, df.iloc[sp.train][cols].mean().to_numpy(), rtol=1e-9, atol=1e-12)


@_real
def test_real_univariate_and_fast_models(real) -> None:
    df, sp, (tr, va, te) = real
    u = pipeline.make_splits(df, window=7, fs_method="univariate", split=sp)
    assert u[0].feature_names == [config.UNIVARIATE_FEATURE] and u[2].X_seq.shape[1:] == (7, 1)
    accs = {}
    for name in ("market", "spot_vs_twap", "logreg", "arima", "prev_outcome", "macd"):
        m = registry.get(name)().fit(tr, va, seed=0)
        p = m.predict_proba(te)
        assert p.shape == (len(te),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        accs[name] = metrics.classification_metrics(te.y, p)["accuracy"]
    assert all(0.35 < a < 0.75 for a in accs.values()), accs
    # the market baseline is the market mid itself
    p = registry.get("market")().fit(tr, va, 0).predict_proba(te)
    np.testing.assert_allclose(p, np.clip(te.mkt_p_up, 1e-6, 1 - 1e-6))


@_real
def test_real_backtest_runs(real) -> None:
    df, sp, (tr, va, te) = real
    paths = backtest.PathArrays.from_frame(features.build_paths())
    for name in ("market", "logreg"):
        p = registry.get(name)().fit(tr, va, seed=0).predict_proba(te)
        preds = pd.DataFrame({"market_id": te.ids, "t0_ms": te.extra["t0_ms"], "offset_s": te.offset_s,
                              "y": te.y, "p_up": p, "mkt_p_up": te.mkt_p_up,
                              "up_bid": te.extra["up_bid"], "up_ask": te.extra["up_ask"]})
        for strat in ("buy_and_sell", "price_protection"):
            res = backtest.run_backtest(preds, backtest.BacktestConfig(strategy=strat), paths=paths)
            assert res.metrics["n_trades"] > 0 and np.isfinite(res.metrics["end_capital"])
            assert (res.equity["equity"] >= 0).all()
