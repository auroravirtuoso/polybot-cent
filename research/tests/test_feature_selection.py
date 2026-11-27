"""Tests for polylab.feature_selection (SPEC section 6).

Synthetic data with known informative columns (``inf*``) among pure noise (``noise*``).
The fast tests use small data and reduced budgets. The 1,700 x 90 timing benchmark is
opt-in: ``POLYLAB_FS_TIMING=1 pytest -s tests/test_feature_selection.py -k timing``.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from polylab.config import UNIVARIATE_FEATURE
from polylab.feature_selection import (
    LIT_METHODS,
    METHOD_INFO,
    METHODS,
    PAPER_METHODS,
    SelectionResult,
    _SubsetScorer,
    _boruta_decide,
    _rf_fold_score,
    _ts_folds,
    select,
)

FAST_WRAPPER = dict(n_estimators=20, n_splits=3, n_jobs=6)


def make_data(
    n: int = 600, p: int = 25, coefs: tuple[float, ...] = (1.6, -1.3, 1.0), seed: int = 0
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Gaussian features; y ~ Bernoulli(sigmoid(X[:, :k] @ coefs)); the rest is noise."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    k = len(coefs)
    logit = X[:, :k] @ np.asarray(coefs)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    names = [f"inf{i}" for i in range(k)] + [f"noise{i}" for i in range(p - k)]
    return X, y, names


def split_counts(res: SelectionResult) -> tuple[int, int]:
    """(# informative selected, # noise selected)."""
    inf = sum(n.startswith("inf") for n in res.selected)
    return inf, len(res.selected) - inf


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    return make_data()


# ------------------------------------------------------------------ registry / contract


def test_methods_listing() -> None:
    assert PAPER_METHODS == ["boruta", "ga", "lightgbm"]
    assert METHODS[:5] == ["boruta", "ga", "lightgbm", "none", "univariate"]
    assert set(LIT_METHODS) == {"corr_filter", "xgb_importance", "rf_importance", "best_first",
                                "pca", "pso", "vif", "evolutionary"}
    assert set(METHOD_INFO) == set(METHODS)
    with pytest.raises(ValueError):
        select("nope", np.zeros((10, 2)), np.zeros(10), ["a", "b"])


def test_time_series_folds_are_ordered() -> None:
    for tr, te in _ts_folds(500, 4):
        assert tr.max() < te.min()
        assert np.all(np.diff(tr) == 1) and np.all(np.diff(te) == 1)
    X, y, _ = make_data(n=300, p=5)
    for tr, te in _SubsetScorer(X, y, 0, n_splits=3).folds:
        assert tr.max() < te.min()


def test_input_validation(data) -> None:
    X, y, names = data
    with pytest.raises(ValueError):
        select("none", X, y[:-1], names)
    with pytest.raises(ValueError):
        select("none", X, y, names[:-1])
    Xn = X.copy()
    Xn[0, 0] = np.nan
    with pytest.raises(ValueError):
        select("none", Xn, y, names)
    with pytest.raises(ValueError):
        select("none", X, y + 1, names)
    with pytest.raises(TypeError):
        select("ga", X, y, names, not_an_option=1)


def test_none_all_univariate(data) -> None:
    X, y, names = data
    r = select("none", X, y, names, n_jobs=4)          # n_jobs accepted everywhere
    assert r.selected == names and r.method == "none" and not r.is_transform
    assert select("all", X, y, names).selected == names
    names_u = [UNIVARIATE_FEATURE if i == 7 else n for i, n in enumerate(names)]
    u = select("univariate", X, y, names_u)
    assert u.selected == [UNIVARIATE_FEATURE]
    np.testing.assert_array_equal(u.apply(X), X[:, [7]])
    with pytest.raises(ValueError):
        select("univariate", X, y, names)


# ------------------------------------------------------------------ paper methods


def test_boruta_recovers_informative(data) -> None:
    X, y, names = data
    r = select("boruta", X, y, names, seed=0, n_estimators=100, max_iter=40, n_jobs=4)
    inf, noise = split_counts(r)
    assert inf == 3
    assert noise <= 2
    assert all(r.info["decision"][f"inf{i}"] == "Confirmed" for i in range(3))
    assert r.info["n_rejected"] >= 15
    assert r.info["iterations"] <= 40
    # informative features have the highest median Z-scores
    top3 = sorted(r.scores, key=r.scores.get, reverse=True)[:3]
    assert set(top3) == {"inf0", "inf1", "inf2"}


def test_boruta_tentative_modes(data) -> None:
    X, y, names = data
    kw = dict(seed=1, n_estimators=60, max_iter=6, n_jobs=4)  # too few runs: many tentative
    drop = select("boruta", X, y, names, tentative="drop", **kw)
    keep = select("boruta", X, y, names, tentative="keep", **kw)
    fix = select("boruta", X, y, names, tentative="rough_fix", **kw)
    assert drop.info["n_tentative"] > 0
    assert set(drop.selected) <= set(fix.selected) <= set(keep.selected)
    assert len(keep.selected) == drop.info["n_confirmed"] + drop.info["n_tentative"]


def test_ga_recovers_informative_and_is_deterministic(data) -> None:
    X, y, names = data
    kw = dict(seed=3, population=14, generations=8, **FAST_WRAPPER)
    r = select("ga", X, y, names, **kw)
    inf, noise = split_counts(r)
    assert inf == 3
    assert noise <= (len(names) - 3) // 2                # noise mostly rejected
    assert len(r.info["history"]) == 9
    assert np.all(np.diff(r.info["history"]) >= 0)      # elitism: best never gets worse
    r2 = select("ga", X, y, names, **kw)
    assert r2.selected == r.selected and r2.scores == r.scores


def test_lightgbm_rfe_and_top_n(data) -> None:
    X, y, names = data
    r = select("lightgbm", X, y, names, seed=0, n_jobs=4, lgbm_params=dict(n_estimators=80))
    inf, noise = split_counts(r)
    assert inf == 3 and noise <= 3
    ns = [c[0] for c in r.info["cv_curve"]]
    assert ns[0] == len(names) and ns[-1] == 1 and ns == sorted(ns, reverse=True)
    top3 = sorted(r.scores, key=r.scores.get, reverse=True)[:3]
    assert set(top3) == {"inf0", "inf1", "inf2"}
    t = select("lightgbm", X, y, names, seed=0, rule="top_n", n_features=4, lgbm_params=dict(n_estimators=80))
    assert len(t.selected) == 4 and {"inf0", "inf1", "inf2"} <= set(t.selected)


# ------------------------------------------------------------------ literature methods


@pytest.mark.parametrize("method", ["best_first", "rf_importance", "xgb_importance", "corr_filter"])
def test_filter_and_importance_methods(data, method: str) -> None:
    X, y, names = data
    r = select(method, X, y, names, seed=0, n_jobs=4)
    inf, noise = split_counts(r)
    assert inf == 3
    assert noise <= 12
    assert set(r.scores) == set(names)


@pytest.mark.parametrize("method,kw", [
    ("pso", dict(swarm=12, iterations=8)),
    ("evolutionary", dict(mu=4, lam=10, generations=8)),
])
def test_swarm_and_evolution_wrappers(data, method: str, kw: dict) -> None:
    X, y, names = data
    r = select(method, X, y, names, seed=0, **kw, **FAST_WRAPPER)
    inf, _ = split_counts(r)
    assert inf >= 2
    assert np.all(np.diff(r.info["history"]) >= -1e-12)


def test_corr_filter_drops_redundant() -> None:
    X, y, names = make_data(n=500, p=8)
    X = np.column_stack([X, X[:, 0] + 0.01 * np.random.default_rng(5).standard_normal(500)])
    names = names + ["inf0_copy"]
    r = select("corr_filter", X, y, names)
    assert ("inf0" in r.selected) != ("inf0_copy" in r.selected)


def test_vif_drops_collinear() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 6))
    X = np.column_stack([X, X[:, 0] + X[:, 1] + 0.01 * rng.standard_normal(400), np.ones(400)])
    names = [f"x{i}" for i in range(6)] + ["combo", "const"]
    r = select("vif", X, rng.integers(0, 2, 400), names)
    assert "const" not in r.selected
    assert len({"x0", "x1", "combo"} & set(r.selected)) == 2
    assert {"x2", "x3", "x4", "x5"} <= set(r.selected)
    assert all(r.scores[n] < 10 for n in r.selected)


def test_pca_is_a_train_fitted_transform(data) -> None:
    X, y, names = data
    tr, te = X[:400], X[400:]
    r = select("pca", tr, y[:400], names, seed=0, n_components=0.9)
    assert r.is_transform and r.transform is not None
    assert r.selected == names and len(r.output_names) == r.n_selected
    Z = r.apply(te)
    assert Z.shape == (200, r.n_selected) and np.isfinite(Z).all()
    # fitted on train only: train components are centred, test components need not be
    np.testing.assert_allclose(r.apply(tr).mean(axis=0), 0.0, atol=1e-8)
    assert r.info["explained_variance"] >= 0.9
    # apply finds columns by name in a DataFrame with a different column order
    df = pd.DataFrame(te, columns=names)[names[::-1]]
    np.testing.assert_allclose(r.apply(df), Z)
    k = select("pca", tr, y[:400], names, n_components=3)
    assert k.output_names == ["pc01", "pc02", "pc03"]


# ------------------------------------------------------------------ result helpers


def test_apply_to_frame_and_fallback(data) -> None:
    X, y, names = data
    df = pd.DataFrame(X, columns=names)
    r = select("best_first", df, pd.Series(y))
    assert r.input_names == names
    np.testing.assert_array_equal(r.apply(df), df[r.selected].to_numpy())
    np.testing.assert_array_equal(r.apply(X), df[r.selected].to_numpy())
    fr = r.to_frame()
    assert list(fr.columns) == ["feature", "selected", "score"] and len(fr) == len(names)
    assert fr["selected"].sum() == len(r.selected)
    # nothing passes alpha=0 -> min_features fallback adds the best-scored feature
    f = select("corr_filter", X, y, names, alpha=0.0, min_features=2)
    assert f.selected == ["inf0", "inf1"] and f.info["fallback_added"] == ["inf0", "inf1"]


# ------------------------------------------------------------------ opt-in benchmark


@pytest.mark.skipif(os.environ.get("POLYLAB_FS_TIMING") != "1", reason="set POLYLAB_FS_TIMING=1")
def test_timing_1700x90() -> None:
    """Default settings on 1,700 x 90 (5 informative). Prints a timing table."""
    X, y, names = make_data(n=1700, p=90, coefs=(1.2, -1.0, 0.8, 0.6, 0.5), seed=0)
    rows = []
    for m in [m for m in METHODS if m != "univariate"]:
        t0 = time.perf_counter()
        r = select(m, X, y, names, seed=0)
        inf, noise = split_counts(r)
        rows.append((m, time.perf_counter() - t0, inf, noise, r.n_selected))
    print("\nmethod           seconds  informative(5)  noise(85)  outputs")
    for m, s, inf, noise, k in rows:
        print(f"{m:15s} {s:8.1f}  {inf:14d}  {noise:9d}  {k:7d}")
    res = {m: (inf, noise) for m, _, inf, noise, _ in rows}
    for m in PAPER_METHODS:
        assert res[m][0] == 5
        assert res[m][1] <= 85 // 2
    assert max(s for m, s, *_ in rows if m in PAPER_METHODS) < 180


# ------------------------------------------------------------------ reviewer additions:
# hand-computed cases, no-look-ahead inside the training split, edge cases


def test_boruta_binomial_decision_hand_computed() -> None:
    """R Boruta's doTests: Bonferroni over ALL F features; alpha=0.01, F=90.

    All hits: P(H >= r) = 0.5**r; 90 * 0.5**13 = 0.011 (not yet), 90 * 0.5**14 = 0.0055.
    """
    hits = np.array([13, 0, 7])
    acc, rej = _boruta_decide(hits, 13, 90, 0.01)
    assert not acc.any() and not rej.any()
    acc, rej = _boruta_decide(np.array([14, 0, 7]), 14, 90, 0.01)
    np.testing.assert_array_equal(acc, [True, False, False])
    np.testing.assert_array_equal(rej, [False, True, False])
    # 20 runs, 17 hits: P(H >= 17) = (C(20,17)+C(20,18)+C(20,19)+1) / 2**20 = 1351 / 2**20
    p17 = 1351 / 2**20
    acc, _ = _boruta_decide(np.array([17]), 20, 1, p17 * 1.0001, correction="none")
    assert acc[0]
    acc, _ = _boruta_decide(np.array([17]), 20, 1, p17 * 0.9999, correction="none")
    assert not acc[0]


def test_boruta_pads_shadows_and_is_deterministic() -> None:
    """With 2 features, R Boruta still uses >= 5 shadows, so noise is rejected, not left tentative."""
    rng = np.random.default_rng(4)
    n = 500
    x = rng.standard_normal((n, 2))
    y = (x[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(int)
    kw = dict(seed=0, n_estimators=50, max_iter=40, n_jobs=4)
    r = select("boruta", x, y, ["sig", "noise"], **kw)
    assert r.info["decision"] == {"sig": "Confirmed", "noise": "Rejected"}
    assert r.selected == ["sig"]
    r2 = select("boruta", x, y, ["sig", "noise"], **kw)
    assert r2.info["hits"] == r.info["hits"] and r2.scores == r.scores


def test_lightgbm_rfe_fold_curves_ignore_later_rows(data) -> None:
    """Fold 0's RFE curve depends only on rows up to the end of fold 0's test block."""
    X, y, names = data
    kw = dict(seed=0, n_jobs=3, step=0.25, lgbm_params=dict(n_estimators=40))
    r = select("lightgbm", X, y, names, **kw)
    (_, te0), *_ = _ts_folds(len(y), 3)
    end = te0.max() + 1
    rng = np.random.default_rng(9)
    X2, y2 = X.copy(), y.copy()
    X2[end:] = rng.standard_normal(X2[end:].shape)
    y2[end:] = rng.integers(0, 2, len(y) - end)
    r2 = select("lightgbm", X2, y2, names, **kw)
    np.testing.assert_allclose(r2.info["cv_fold_scores"][0], r.info["cv_fold_scores"][0])
    assert r2.info["cv_fold_scores"][2] != r.info["cv_fold_scores"][2]   # sanity: later folds do change
    assert len(r.selected) == r.info["chosen_n"]


def test_wrapper_fold_score_ignores_later_rows() -> None:
    X, y, _ = make_data(n=300, p=6)
    sc = _SubsetScorer(X, y, 0, n_splits=3, n_estimators=10)
    tr0, te0 = sc.folds[0]
    params = sc.rf_params
    cols = np.arange(6)
    a = _rf_fold_score(X, y, sc.folds[0], cols, params, "roc_auc")
    X2, y2 = X.copy(), y.copy()
    X2[te0.max() + 1:] = 0.0
    y2[te0.max() + 1:] = 1 - y2[te0.max() + 1:]
    assert _rf_fold_score(X2, y2, sc.folds[0], cols, params, "roc_auc") == a


def _cfs_merit(X: np.ndarray, y: np.ndarray, idx: list[int]) -> float:
    k = len(idx)
    rcf = np.mean([abs(np.corrcoef(X[:, j], y)[0, 1]) for j in idx])
    rff = np.mean([abs(np.corrcoef(X[:, a], X[:, b])[0, 1]) for a in idx for b in idx if a < b]) if k > 1 else 0.0
    return k * rcf / np.sqrt(k + k * (k - 1) * rff)


def test_best_first_matches_hand_computed_cfs_optimum() -> None:
    """Hall's CFS merit, brute-forced over all 63 subsets of 6 features."""
    from itertools import combinations

    rng = np.random.default_rng(2)
    n = 400
    z = rng.standard_normal((n, 3))
    X = np.column_stack([z[:, 0], z[:, 0] + 0.3 * rng.standard_normal(n), z[:, 1], z[:, 2],
                         rng.standard_normal(n), z[:, 1] + 0.8 * rng.standard_normal(n)])
    y = (z[:, 0] + z[:, 1] + 0.7 * z[:, 2] + rng.standard_normal(n) > 0).astype(int)
    names = [f"x{i}" for i in range(6)]
    best = max((list(c) for k in range(1, 7) for c in combinations(range(6), k)),
               key=lambda c: _cfs_merit(X, y, c))
    r = select("best_first", X, y, names)
    assert r.selected == [names[i] for i in best]
    assert r.info["merit"] == pytest.approx(_cfs_merit(X, y, best), rel=1e-9)


def test_vif_scores_hand_computed() -> None:
    """Kept features' VIF = 1 / (1 - R^2) of the OLS (with intercept) on the other kept ones."""
    rng = np.random.default_rng(1)
    n = 300
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    X = np.column_stack([a, b, a + 0.5 * b + 0.6 * rng.standard_normal(n)])
    r = select("vif", X, rng.integers(0, 2, n), ["a", "b", "c"])
    assert r.selected == ["a", "b", "c"]                  # all VIF < 10 here
    for j, nm in enumerate(["a", "b", "c"]):
        others = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
        resid = X[:, j] - others @ np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        r2 = 1 - resid.var() / X[:, j].var()
        assert r.scores[nm] == pytest.approx(1 / (1 - r2), rel=1e-6)


def test_corr_filter_matches_scipy_pearsonr(data) -> None:
    from scipy.stats import pearsonr

    X, y, names = data
    r = select("corr_filter", X, y, names)
    for j in (0, 5, 20):
        res = pearsonr(X[:, j], y)
        assert r.scores[names[j]] == pytest.approx(abs(res.statistic), rel=1e-9)
        assert r.info["p_values"][names[j]] == pytest.approx(res.pvalue, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("method", ["boruta", "ga", "lightgbm", "corr_filter", "xgb_importance",
                                    "rf_importance", "best_first", "pso", "evolutionary"])
def test_single_class_rejected_for_supervised(method: str) -> None:
    X = np.random.default_rng(0).standard_normal((50, 3))
    with pytest.raises(ValueError, match="single class"):
        select(method, X, np.ones(50, dtype=int), ["a", "b", "c"])


def test_unsupervised_methods_accept_single_class() -> None:
    X = np.random.default_rng(0).standard_normal((50, 3))
    for m in ("none", "pca", "vif"):
        select(m, X, np.zeros(50, dtype=int), ["a", "b", "c"])


def test_apply_rejects_wrong_width(data) -> None:
    X, y, names = data
    r = select("corr_filter", X, y, names)
    with pytest.raises(ValueError):
        r.apply(X[:, :-1])
