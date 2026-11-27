"""Tests for polylab.models.classical (ARIMA, classical ML, baselines).

Synthetic data with a known signal: ``ret_bp = gap_bp + 3 * x0 + noise`` where ``gap_bp`` is
spot-minus-ptb (visible to price-based models) and ``x0`` is feature column 0.

Set ``POLYLAB_SLOW=1`` to also run the fit-time benchmark on 1,700 x 30 (prints a table).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from polylab.models.base import Model, Split, make_sequences
from polylab.models.classical import (
    MODELS, Arima, _arma_forecast_sum, _LSSVREstimator, _TwinSVREstimator, arma_css_fit,
    fit_sign_slope, macd_histogram,
)

FAMILIES = {"paper", "lit_ml", "baseline"}
KINDS = {"tab", "seq", "series"}
L = 120


def make_data(n: int, n_feat: int = 10, seed: int = 0, window: int = 7, offset_s: int = 0) -> Split:
    """Synthetic split with an informative feature (col 0), prev outcome (col 1), gap (col 2)."""
    rng = np.random.default_rng(seed)
    gap_bp = rng.normal(0.0, 3.0, n)                      # spot above price-to-beat, bp
    x0 = rng.normal(0.0, 1.0, n)
    ret_bp = gap_bp + 3.0 * x0 + rng.normal(0.0, 4.0, n)
    y = (ret_bp >= 0).astype(int)
    steps = rng.normal(0.0, 5.0, (n, L - 1)) / 1e4         # 1-min log returns
    last = 90_000.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    logp = np.concatenate([np.zeros((n, 1)), np.cumsum(steps, axis=1)], axis=1)
    price_hist = last[:, None] * np.exp(logp - logp[:, -1:])
    ptb = last * (1.0 - gap_bp / 1e4)
    prev_up = np.r_[np.nan, y[:-1]].astype(float)
    X = rng.normal(0.0, 1.0, (n, n_feat))
    X[:, 0] = x0
    X[:, 1] = (np.nan_to_num(prev_up, nan=0.5) - 0.5) / 0.5
    X[:, 2] = gap_bp / 3.0
    names = ["f_x0", "f_prev1_up", "f_spot_minus_ptb"] + [f"f_noise{i}" for i in range(n_feat - 3)]
    X = X.astype(np.float32)
    mkt = 1.0 / (1.0 + np.exp(-(gap_bp + rng.normal(0, 3, n)) / 3.0))
    mkt[rng.random(n) < 0.05] = np.nan
    return Split(
        X_tab=X, X_seq=make_sequences(X, window), y=y, ret_bp=ret_bp, price_hist=price_hist, ptb=ptb,
        mkt_p_up=mkt, feature_names=names, ids=1_790_000_000 + 300 * np.arange(n, dtype=np.int64),
        offset_s=offset_s,
    )


def split3(data: Split, n_train: int, n_valid: int) -> tuple[Split, Split, Split]:
    n = len(data)
    return (data.subset(np.arange(n_train)), data.subset(np.arange(n_train, n_train + n_valid)),
            data.subset(np.arange(n_train + n_valid, n)))


@pytest.fixture(scope="module")
def small() -> tuple[Split, Split, Split]:
    return split3(make_data(700, n_feat=10, seed=1), 450, 50)


@pytest.fixture(scope="module")
def fitted(small: tuple[Split, Split, Split]) -> dict[str, tuple[Model, np.ndarray]]:
    tr, va, te = small
    out = {}
    for key, cls in MODELS.items():
        m = cls().fit(tr, va, seed=0)
        out[key] = (m, m.predict_proba(te))
    return out


# ---------------------------------------------------------------- interface / metadata

def test_registry_metadata() -> None:
    expected = {"arima", "logreg", "lda", "qda", "rf", "svm", "xgboost", "dtree", "knn", "extra_trees", "gp",
                "bart_tree", "lightgbm", "linreg", "svr", "lssvr", "twsvr", "gp_reg",
                "macd", "market", "majority", "prev_outcome", "coin", "spot_vs_twap"}
    assert set(MODELS) == expected
    for key, cls in MODELS.items():
        assert issubclass(cls, Model) and cls.name == key
        assert cls.family in FAMILIES and cls.kind in KINDS
        assert cls.label and cls.citation
        assert isinstance(cls.stochastic, bool)
        space = cls.search_space()
        assert set(space) <= set(cls.default_params()), key
        assert all(isinstance(v, list) and v for v in space.values())
    assert MODELS["arima"].family == "paper"


@pytest.mark.parametrize("key", sorted(MODELS))
def test_fit_predict_finite(key: str, fitted: dict[str, tuple[Model, np.ndarray]],
                            small: tuple[Split, Split, Split]) -> None:
    m, p = fitted[key]
    assert p.shape == (len(small[2]),)
    assert np.all(np.isfinite(p)) and p.min() >= 0.0 and p.max() <= 1.0
    assert isinstance(m.train_info(), dict)


@pytest.mark.parametrize("key", sorted(MODELS))
def test_search_space_candidates_fit(key: str, small: tuple[Split, Split, Split]) -> None:
    """One random candidate from the search space fits and predicts on a small split."""
    tr, va, te = small
    rng = np.random.default_rng(0)
    params = {k: v[rng.integers(len(v))] for k, v in MODELS[key].search_space().items()}
    p = MODELS[key](**params).fit(tr.subset(np.arange(250, 450)), va, seed=3).predict_proba(te)
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1


# ---------------------------------------------------------------- signal / determinism

def test_signal_recovered_by_most(fitted: dict[str, tuple[Model, np.ndarray]],
                                  small: tuple[Split, Split, Split]) -> None:
    te = small[2]
    acc = {k: float(np.mean((p >= 0.5) == te.y)) for k, (_, p) in fitted.items()}
    learners = [k for k, c in MODELS.items() if c.family in ("paper", "lit_ml")]
    good = [k for k in learners if acc[k] >= 0.62]
    assert len(good) >= len(learners) - 2, {k: round(acc[k], 3) for k in learners}
    # baselines that see the signal
    assert acc["spot_vs_twap"] >= 0.6 and acc["market"] >= 0.6 and acc["arima"] >= 0.6


@pytest.mark.parametrize("key", sorted(MODELS))
def test_deterministic(key: str, small: tuple[Split, Split, Split],
                       fitted: dict[str, tuple[Model, np.ndarray]]) -> None:
    tr, va, te = small
    p2 = MODELS[key]().fit(tr, va, seed=0).predict_proba(te)
    np.testing.assert_array_equal(fitted[key][1], p2)


@pytest.mark.parametrize("key", sorted(MODELS))
def test_no_look_ahead_rowwise(key: str, small: tuple[Split, Split, Split],
                               fitted: dict[str, tuple[Model, np.ndarray]]) -> None:
    """Changing later test rows (features, prices, labels) never changes earlier predictions."""
    _, _, te = small
    m, p = fitted[key]
    k = len(te) // 2
    rng = np.random.default_rng(9)
    X = te.X_tab.copy()
    X[k:] = rng.normal(size=X[k:].shape)
    ph = te.price_hist.copy()
    ph[k:] *= 1.01
    y = te.y.copy()
    y[k:] = 1 - y[k:]
    mod = Split(X_tab=X, X_seq=make_sequences(X, te.window), y=y, ret_bp=-te.ret_bp, price_hist=ph,
                ptb=te.ptb, mkt_p_up=te.mkt_p_up, feature_names=te.feature_names, ids=te.ids, offset_s=te.offset_s)
    np.testing.assert_array_equal(m.predict_proba(mod)[:k], p[:k])


# ---------------------------------------------------------------- ARIMA

def _simulate_arma(phi: float, theta: float, n_seg: int, T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, (n_seg, T + 50))
    r = np.zeros_like(e)
    for t in range(1, T + 50):
        r[:, t] = 0.2 + phi * r[:, t - 1] + e[:, t] + theta * e[:, t - 1]
    return r[:, 50:]


def test_arma_css_recovers_coefficients() -> None:
    r = _simulate_arma(0.5, 0.3, n_seg=60, T=119, seed=0)
    f = arma_css_fit(r, 1, 1, start=2)
    assert abs(f["phi"][0] - 0.5) < 0.08 and abs(f["theta"][0] - 0.3) < 0.08
    assert abs(f["c"] - 0.2) < 0.06 and abs(f["sigma2"] - 1.0) < 0.06
    aics = {(p, q): arma_css_fit(r, p, q, start=2)["aic"] for p in range(3) for q in range(3)}
    assert aics[(0, 0)] > aics[(1, 1)]
    assert min(aics, key=aics.get) in {(1, 1), (2, 0), (1, 2), (2, 1)}


def test_arma_forecast_sum_matches_simulation() -> None:
    """Forecast mean/variance of the h-step sum agree with Monte-Carlo continuation."""
    fit = {"c": 0.1, "phi": np.array([0.4]), "theta": np.array([0.2]), "sigma2": 1.0}
    hist = _simulate_arma(0.4, 0.2, 1, 60, seed=2)
    h = 5
    mean, var = _arma_forecast_sum(hist, fit, h)
    rng = np.random.default_rng(5)
    n_mc = 40_000
    from polylab.models.classical import _arma_residuals
    e_last = _arma_residuals(hist, 0.1, fit["phi"], fit["theta"], 1)[0, -1]
    r_prev, e_prev = np.full(n_mc, hist[0, -1]), np.full(n_mc, e_last)
    total = np.zeros(n_mc)
    for _ in range(h):
        e = rng.normal(0, 1, n_mc)
        r = 0.1 + 0.4 * r_prev + e + 0.2 * e_prev
        total += r
        r_prev, e_prev = r, e
    assert abs(mean[0] - total.mean()) < 0.05
    assert abs(var / total.var() - 1) < 0.05


def test_arima_info_and_exog_switch(small: tuple[Split, Split, Split]) -> None:
    tr, va, te = small
    m = Arima().fit(tr, va, 0)
    info = m.train_info()
    assert info["exog"] is True and info["order"][1] == 1 and len(info["aic_table"]) == 9
    uni = Split(X_tab=tr.X_tab[:, :1], X_seq=tr.X_seq[:, :, :1], y=tr.y, ret_bp=tr.ret_bp,
                price_hist=tr.price_hist, ptb=tr.ptb, mkt_p_up=tr.mkt_p_up, feature_names=tr.feature_names[:1],
                ids=tr.ids)
    assert Arima().fit(uni, None, 0).train_info()["exog"] is False
    # offset > 0 shortens the horizon
    late = make_data(300, seed=4, offset_s=240)
    assert Arima().fit(late, None, 0).train_info()["horizon_min"] == 1


# ---------------------------------------------------------------- helpers / estimators

def test_macd_histogram_matches_pandas() -> None:
    rng = np.random.default_rng(0)
    P = 90_000 * np.exp(np.cumsum(rng.normal(0, 5e-4, (4, L)), axis=1))
    got = macd_histogram(P)
    for i in range(4):
        s = pd.Series(P[i])
        macd = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
        hist = macd - macd.ewm(span=9, adjust=False).mean()
        assert got[i] == pytest.approx(hist.iloc[-1] / P[i, -1] * 1e4, rel=1e-9)


def test_fit_sign_slope_keeps_sign_rule() -> None:
    rng = np.random.default_rng(0)
    s = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-2.0 * s))).astype(int)
    assert fit_sign_slope(s, y) == pytest.approx(2.0, rel=0.2)
    assert fit_sign_slope(s, 1 - y) == pytest.approx(0.0, abs=1e-3)   # anti-signal -> slope floor 0
    assert fit_sign_slope(np.zeros(10), y[:10]) == 0.0


@pytest.mark.parametrize("est", [_LSSVREstimator(10.0, 1.0), _TwinSVREstimator(10.0, 0.05, 1.0, 100, 1e-4)])
def test_kernel_regressors_fit_a_curve(est: object) -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (300, 1))
    y = np.sin(X[:, 0]) + rng.normal(0, 0.1, 300)
    Xt = np.linspace(-2.5, 2.5, 50)[:, None]
    pred = est.fit(X, y).predict(Xt)  # type: ignore[attr-defined]
    assert np.sqrt(np.mean((pred - np.sin(Xt[:, 0])) ** 2)) < 0.1


# ---------------------------------------------------------------- baselines

def test_baselines_semantics(small: tuple[Split, Split, Split]) -> None:
    tr, va, te = small
    # market: mid passthrough, nan -> 0.5
    p = MODELS["market"]().fit(tr, va, 0).predict_proba(te)
    nan = np.isnan(te.mkt_p_up)
    assert np.all(p[nan] == 0.5) and np.allclose(p[~nan], np.clip(te.mkt_p_up[~nan], 1e-6, 1 - 1e-6))
    assert np.all(MODELS["coin"]().fit(tr, va, 0).predict_proba(te) == 0.5)
    assert np.allclose(MODELS["majority"]().fit(tr, va, 0).predict_proba(te), tr.y.mean())
    # prev_outcome from the feature column == from extra['prev1_up']
    pf = MODELS["prev_outcome"]().fit(tr, va, 0)
    assert pf.train_info()["source"] == "f_prev1_up"
    p_feat = pf.predict_proba(te)
    up_prev = te.X_tab[:, 1] > 0
    assert np.all((p_feat > 0.5) == up_prev)
    full = make_data(700, seed=1)
    prev_all = np.r_[np.nan, full.y[:-1]]
    tr2, va2, te2 = split3(full, 450, 50)
    for s, lo in ((tr2, 0), (va2, 450), (te2, 500)):
        s.extra["prev1_up"] = prev_all[lo:lo + len(s)]
    tr2.X_tab = tr2.X_tab[:, [0, 3]]
    tr2.feature_names = ["f_x0", "f_noise0"]       # feature absent: extra must be used
    te2.X_tab = te2.X_tab[:, [0, 3]]
    te2.feature_names = ["f_x0", "f_noise0"]
    pe = MODELS["prev_outcome"]().fit(tr2, va2, 0)
    assert pe.train_info()["source"] == "extra"
    np.testing.assert_array_equal(pe.predict_proba(te2) > 0.5, p_feat > 0.5)
    # neither available -> 0.5
    te2.extra = {}
    tr2.extra = {}
    assert np.all(MODELS["prev_outcome"]().fit(tr2, va2, 0).predict_proba(te2) == 0.5)
    # spot_vs_twap: decision == sign(spot - ptb); extra key takes precedence
    m = MODELS["spot_vs_twap"]().fit(tr, va, 0)
    p = m.predict_proba(te)
    np.testing.assert_array_equal(p > 0.5, te.price_hist[:, -1] > te.ptb)
    te3 = Split(**{**te.__dict__, "extra": {"spot_minus_twap": -(te.price_hist[:, -1] - te.ptb)}})
    np.testing.assert_array_equal(m.predict_proba(te3) > 0.5, te.price_hist[:, -1] < te.ptb)
    # macd: decision == sign(histogram)
    mm = MODELS["macd"]().fit(tr, va, 0)
    h = macd_histogram(te.price_hist)
    pm = mm.predict_proba(te)
    if mm.b_ > 0:
        np.testing.assert_array_equal(pm > 0.5, h > 0)


def test_prev_outcome_features_module_coding() -> None:
    """polylab.features codes f_hist_prev1 as +1/-1 with 0 = unknown; unknown -> P = 0.5."""
    d = make_data(400, seed=3)
    prev = np.r_[0.0, 2.0 * d.y[:-1] - 1.0]
    prev[::17] = 0.0                                   # unknown previous market
    col = (prev - prev.mean()) / prev.std()
    d.X_tab[:, 1] = col.astype(np.float32)
    d.feature_names = ["f_x0", "f_hist_prev1"] + d.feature_names[2:]
    tr, te = d.subset(np.arange(300)), d.subset(np.arange(300, 400))
    m = MODELS["prev_outcome"]().fit(tr, None, 0)
    assert m.train_info()["source"] == "f_hist_prev1"
    p = m.predict_proba(te)
    pv = prev[300:]
    assert np.all(p[pv == 0] == 0.5)
    np.testing.assert_array_equal(p[pv != 0] > 0.5, pv[pv != 0] > 0)


def test_bart_tree_uses_prev_ret_lags() -> None:
    """With extra['prev_ret_bp'] the BART design gets AR outcome lags (and still predicts)."""
    d = make_data(500, seed=7)
    prev = np.stack([np.r_[[np.nan] * k, d.ret_bp[:-k]] for k in (1, 2)], axis=1)
    d.extra["prev_ret_bp"] = prev
    tr, va, te = split3(d, 350, 50)
    m = MODELS["bart_tree"]().fit(tr, va, 0)
    assert m.n_cols_ == d.n_features * 4 + 4       # X + 3 lagged rows + 2 lags + 2 flags
    p = m.predict_proba(te)
    assert np.all(np.isfinite(p))


# ---------------------------------------------------------------- timing (opt-in)

@pytest.mark.skipif(os.environ.get("POLYLAB_SLOW") != "1", reason="set POLYLAB_SLOW=1 for the fit-time table")
def test_fit_time_table() -> None:
    data = make_data(2200, n_feat=30, seed=11)
    tr, va, te = split3(data, 1700, 170)
    rows = []
    for key, cls in MODELS.items():
        t = time.perf_counter()
        m = cls().fit(tr, va, 0)
        fit_s = time.perf_counter() - t
        p = m.predict_proba(te)
        rows.append((key, cls.family, fit_s, float(np.mean((p >= 0.5) == te.y))))
    print("\nmodel          family    fit_s   test_acc")
    for key, fam, s, a in sorted(rows, key=lambda r: -r[2]):
        print(f"{key:<14} {fam:<9} {s:7.2f}  {a:.3f}")
    assert all(s < 120 for _, _, s, _ in rows)


# ---------------------------------------------------------------- reviewer additions

@pytest.mark.parametrize("key", sorted(MODELS))
def test_predictions_ignore_test_labels(key: str, small: tuple[Split, Split, Split],
                                        fitted: dict[str, tuple[Model, np.ndarray]]) -> None:
    """Outcomes of the predicted rows themselves (y, ret_bp) never influence P(Up)."""
    _, _, te = small
    m, p = fitted[key]
    flipped = Split(**{**te.__dict__, "y": 1 - te.y, "ret_bp": -te.ret_bp + 7.0})
    np.testing.assert_array_equal(m.predict_proba(flipped), p)


def test_arima_010_hand_computed() -> None:
    """ARIMA(0,1,0): drift c = mean 1-min return of the thinned train paths, sd = sqrt(h) sigma."""
    d = make_data(480, seed=5)
    tr, te = d.subset(np.arange(400)), d.subset(np.arange(400, 480))
    m = Arima(max_order=0, exog=False, sigma="model").fit(tr, None, 0)
    r = np.diff(np.log(tr.price_hist), axis=1) * 1e4
    keep = (tr.ids - tr.ids[0]) % (L * 60) == 0          # ids are contiguous 300 s apart
    c = r[keep].mean()
    sigma2 = ((r[keep] - c) ** 2).mean()
    h = 5
    from scipy.stats import norm
    z = (np.log(te.price_hist[:, -1]) * 1e4 + h * c - np.log(te.ptb) * 1e4) / np.sqrt(h * sigma2)
    np.testing.assert_allclose(m.predict_proba(te), np.clip(norm.cdf(z), 1e-6, 1 - 1e-6), rtol=1e-9, atol=1e-12)
    info = m.train_info()
    assert info["order"] == [0, 1, 0] and info["const_bp"] == pytest.approx(c)


def test_ar1_forecast_sum_hand_computed() -> None:
    """AR(1), phi = .5, c = 0, last return 2: next two returns 1 and .5; var = s2 (1.5^2 + 1)."""
    fit = {"c": 0.0, "phi": np.array([0.5]), "theta": np.zeros(0), "sigma2": 4.0}
    r = np.array([[0.0, 1.0, 2.0]])
    mean, var = _arma_forecast_sum(r, fit, 2)
    assert mean[0] == pytest.approx(1.5) and var == pytest.approx(4.0 * (1.5 ** 2 + 1.0))


def test_sign_models_keep_rule_when_signal_uninformative() -> None:
    """A zero-fitted slope must not collapse P to exactly 0.5 (which reads as 'always Up')."""
    rng = np.random.default_rng(1)
    s = rng.normal(size=500)
    y = (s < 0).astype(int)                                 # anti-signal on train
    b = fit_sign_slope(s, y)
    assert b > 0
    p = 1 / (1 + np.exp(-b * s))
    np.testing.assert_array_equal(p >= 0.5, s >= 0)
    assert fit_sign_slope(np.full(5, -2.0), np.ones(5)) > 0  # constant signal: still sign-preserving
    # MACD trained on labels unrelated to its histogram still decides by the histogram sign
    d = make_data(400, seed=8)
    tr, te = d.subset(np.arange(300)), d.subset(np.arange(300, 400))
    tr.y = (macd_histogram(tr.price_hist) < 0).astype(int)
    pm = MODELS["macd"]().fit(tr, None, 0).predict_proba(te)
    np.testing.assert_array_equal(pm >= 0.5, macd_histogram(te.price_hist) >= 0)


def _degenerate_trains() -> dict[str, Split]:
    d = make_data(300, seed=2)
    out = {}
    for name, pos in (("one_pos", [5]), ("three_pos", [3, 7, 20])):
        s = d.subset(np.arange(30))
        s.y = np.zeros(30, int)
        s.y[pos] = 1
        out[name] = s
    out["single_class"] = Split(**{**d.subset(np.arange(60)).__dict__, "y": np.ones(60, int)})
    out["n12"] = d.subset(np.arange(12))
    s = d.subset(np.arange(200))
    s.X_tab = s.X_tab.copy()
    s.X_tab[::7, 2] = np.nan
    s.price_hist = s.price_hist.copy()
    s.price_hist[::5, :10] = np.nan
    s.price_hist[3] = np.nan
    out["nan"] = s
    return out


@pytest.mark.parametrize("case", ["one_pos", "three_pos", "single_class", "n12", "nan", "no_features"])
def test_degenerate_training_sets(case: str) -> None:
    """Tiny / single-class / NaN-laden / featureless training splits never crash any model."""
    d = make_data(300, seed=2)
    te = d.subset(np.arange(250, 300))
    if case == "no_features":
        tr = d.subset(np.arange(200))
        for s in (tr, te):
            s.X_tab, s.X_seq, s.feature_names = s.X_tab[:, :0], s.X_seq[:, :, :0], []
    else:
        tr = _degenerate_trains()[case]
    for key, cls in MODELS.items():
        p = cls().fit(tr, None, 0).predict_proba(te)
        assert p.shape == (len(te),) and np.all(np.isfinite(p)), key
        assert p.min() >= 0 and p.max() <= 1, key
