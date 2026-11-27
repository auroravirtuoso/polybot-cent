"""Tests for polylab.metrics and polylab.stats (hand-computed values + sklearn/scipy cross-checks)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sklearn import metrics as skm

from polylab.metrics import (METRIC_KEYS, block_bootstrap, block_bootstrap_ci, calibration_curve,
                             classification_metrics, confusion, roc_auc, roc_curve)
from polylab.stats import (ACCEPT, REJECT, binomial_vs_half, brier_vs_market, diebold_mariano,
                           friedman, holm, mcnemar, wilcoxon_table)


# ----------------------------------------------------------------------------- metrics
def test_classification_metrics_hand_computed() -> None:
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.4, 0.6, 0.2, 0.8])  # pred 1 0 1 0 1 -> tp2 fn1 fp1 tn1
    m = classification_metrics(y, p)
    assert tuple(m) == METRIC_KEYS
    assert m["n"] == 5
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["mcc"] == pytest.approx(1 / 6)
    assert m["auc"] == pytest.approx(skm.roc_auc_score(y, p))
    assert m["brier"] == pytest.approx(skm.brier_score_loss(y, p))
    assert m["logloss"] == pytest.approx(skm.log_loss(y, p))
    assert confusion(y, p >= 0.5) == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}


def test_classification_metrics_match_sklearn_random() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.2, 400), 0.01, 0.99)
    p[::7] = np.round(p[::7], 1)  # some ties
    m = classification_metrics(y, p, threshold=0.55)
    pred = p >= 0.55
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(y, pred))
    assert m["precision"] == pytest.approx(skm.precision_score(y, pred))
    assert m["recall"] == pytest.approx(skm.recall_score(y, pred))
    assert m["f1"] == pytest.approx(skm.f1_score(y, pred))
    assert m["mcc"] == pytest.approx(skm.matthews_corrcoef(y, pred))
    assert m["auc"] == pytest.approx(skm.roc_auc_score(y, p))


def test_classification_metrics_edge_cases() -> None:
    # single class in y: AUC undefined, the rest finite
    m = classification_metrics([1, 1, 1], [0.2, 0.7, 0.9])
    assert math.isnan(m["auc"]) and m["accuracy"] == pytest.approx(2 / 3)
    assert m["mcc"] == 0.0 and np.isfinite(m["logloss"])
    # always predicts Down: precision / f1 / mcc -> 0, no warnings or errors
    m = classification_metrics([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0 and m["mcc"] == 0.0
    assert m["auc"] == pytest.approx(0.75)
    # extreme probabilities: log loss finite
    m = classification_metrics([0, 1], [1.0, 0.0])
    assert np.isfinite(m["logloss"]) and m["brier"] == 1.0
    # non-finite p dropped
    m = classification_metrics([1, 0, 1], [0.9, np.nan, 0.8])
    assert m["n"] == 2 and m["accuracy"] == 1.0
    # empty
    m = classification_metrics([], [])
    assert m["n"] == 0 and math.isnan(m["accuracy"])


def test_block_bootstrap_ci() -> None:
    rng = np.random.default_rng(0)
    n = 440
    y = rng.integers(0, 2, n)
    pred = np.where(rng.random(n) < 0.55, y, 1 - y)
    acc = (pred == y).mean()
    lo, hi = block_bootstrap_ci(y, pred, block=12, n=2000, seed=3)
    assert lo < acc < hi
    assert 0.06 < hi - lo < 0.13          # ~ +-4.6 pp for n = 440 (SPEC section 7)
    assert (lo, hi) == block_bootstrap_ci(y, pred, block=12, n=2000, seed=3)  # deterministic
    # block = 1 reduces to the iid bootstrap: width close to the normal approximation
    lo1, hi1 = block_bootstrap_ci(y, pred, block=1, n=4000, seed=1)
    se = math.sqrt(acc * (1 - acc) / n)
    assert hi1 - lo1 == pytest.approx(2 * 1.96 * se, rel=0.1)
    # perfectly correct -> degenerate CI; empty -> nan
    assert block_bootstrap_ci(y, y) == (1.0, 1.0)
    assert all(math.isnan(v) for v in block_bootstrap_ci([], []))


def test_block_bootstrap_circular_blocks_hand_checked() -> None:
    v = np.arange(10, dtype=float)
    # block = N: every replicate is a rotation of the whole series -> the exact mean
    assert block_bootstrap(v, block=10, n=50, seed=0) == pytest.approx(np.full(50, 4.5))
    # block = 4 on N = 10: ceil(10/4) = 3 wrapped blocks truncated to 10 values
    rng = np.random.default_rng(7)
    starts = rng.integers(0, 10, size=(5, 3))
    idx = ((starts[:, :, None] + np.arange(4)).reshape(5, -1)[:, :10]) % 10
    assert block_bootstrap(v, block=4, n=5, seed=7) == pytest.approx(v[idx].mean(axis=1))
    # probabilities instead of labels are rejected
    with pytest.raises(ValueError):
        block_bootstrap_ci([1, 0, 1], [0.7, 0.2, 0.6])


def test_block_bootstrap_widens_for_autocorrelated_errors() -> None:
    # runs of 20 identical outcomes: block bootstrap must be wider than iid
    correct = np.repeat(np.random.default_rng(2).integers(0, 2, 30), 20)
    y = np.ones_like(correct)
    w_iid = np.subtract(*block_bootstrap_ci(y, correct, block=1, seed=0)[::-1])
    w_blk = np.subtract(*block_bootstrap_ci(y, correct, block=20, seed=0)[::-1])
    assert w_blk > 1.8 * w_iid


def test_calibration_curve() -> None:
    rng = np.random.default_rng(4)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    cal = calibration_curve(y, p, n_bins=10)
    assert cal["n"].sum() == 5000 and len(cal) == 10
    assert np.allclose(cal["p_mean"], cal["y_rate"], atol=0.05)
    assert ((cal["y_lo"] <= cal["y_rate"]) & (cal["y_rate"] <= cal["y_hi"])).all()
    calq = calibration_curve(y, p, n_bins=5, strategy="quantile")
    assert calq["n"].sum() == 5000 and calq["n"].min() >= 900
    # degenerate: all predictions equal
    c1 = calibration_curve([0, 1, 1], [0.5, 0.5, 0.5], strategy="quantile")
    assert len(c1) == 1 and c1["y_rate"].iloc[0] == pytest.approx(2 / 3)


def test_roc_curve_matches_sklearn_and_auc() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300)
    p = np.round(np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.25, 300), 0, 1), 2)
    roc = roc_curve(y, p)
    fpr, tpr, _ = skm.roc_curve(y, p, drop_intermediate=False)
    assert np.allclose(roc["fpr"], fpr) and np.allclose(roc["tpr"], tpr)
    area = np.sum(np.diff(roc["fpr"]) * (roc["tpr"].to_numpy()[1:] + roc["tpr"].to_numpy()[:-1]) / 2)
    assert area == pytest.approx(roc_auc(y, p))
    assert roc["fpr"].iloc[-1] == 1.0 and roc["tpr"].iloc[-1] == 1.0
    one = roc_curve([1, 1], [0.3, 0.6])
    assert one["fpr"].isna().all()


# ------------------------------------------------------------------------------- stats
def test_wilcoxon_table_paper_style() -> None:
    keys = [f"seed={i}" for i in range(11)]
    rng = np.random.default_rng(0)
    best = pd.Series(0.60 + rng.normal(0, 0.005, 11), index=keys)
    worse = best - 0.05 - rng.random(11) * 0.01      # always lower -> statistic 0
    close = best + rng.normal(0, 0.01, 11)           # no systematic difference
    tab = wilcoxon_table({"A": best, "B": worse, "C": close})
    assert list(tab["model_a"]) == ["A", "A"] and list(tab["model_b"]) == ["B", "C"]
    rb = tab.iloc[0]
    assert rb["statistic"] == 0 and rb["n_pairs"] == 11
    assert rb["p_value"] == pytest.approx(2 / 2**11)  # paper Table 3: 0.0010
    assert rb["conclusion"] == REJECT
    assert tab.iloc[1]["conclusion"] in (REJECT, ACCEPT)
    assert (tab["p_holm"] >= tab["p_value"]).all()


def test_wilcoxon_table_pairs_on_keys_and_explicit_best() -> None:
    a = {"s0": 0.5, "s1": 0.6, "s2": 0.7, "s3": 0.55, "s4": 0.65, "s5": 0.62}
    b = {"s5": 0.40, "s4": 0.30, "s3": 0.20, "s2": 0.50, "s1": 0.45, "s9": 0.99}  # s0 missing, s9 extra
    tab = wilcoxon_table({"A": a, "B": b}, best="B")
    row = tab.iloc[0]
    assert row["model_a"] == "B" and row["n_pairs"] == 5
    assert row["mean_diff"] < 0
    expected = sps.wilcoxon([0.45, 0.50, 0.20, 0.30, 0.40], [0.6, 0.7, 0.55, 0.65, 0.62])
    assert row["p_value"] == pytest.approx(expected.pvalue)
    # identical scores -> p = 1
    tie = wilcoxon_table({"A": [0.5, 0.6], "B": [0.5, 0.6]}, best="A")
    assert tie.iloc[0]["p_value"] == 1.0 and tie.iloc[0]["conclusion"] == ACCEPT
    with pytest.raises(KeyError):
        wilcoxon_table({"A": a}, best="Z")


def test_wilcoxon_robust_to_float_noise_in_accuracies() -> None:
    # accuracies are k / n_test; equal integer gaps must tie exactly (float noise would
    # give 1/440 - gaps distinct ranks and change the statistic from 2 to 1)
    n = 440
    b = np.array([230, 240, 250, 236, 244, 252, 233, 247, 239, 251, 242])
    gaps = np.array([5, 1, 2, 5, 3, 2, 1, 2, 5, -1, 4])
    tab = wilcoxon_table({"A": (b + gaps) / n, "B": b / n}, best="A")
    exp = sps.wilcoxon(gaps.astype(float))           # same test on exact integer gaps
    assert tab.iloc[0]["statistic"] == exp.statistic == 2.0
    assert tab.iloc[0]["p_value"] == pytest.approx(exp.pvalue)


def test_wilcoxon_reproduces_paper_table3_p_values() -> None:
    # 11 seeds; statistic W -> paper's p: 0 -> .0010, 1 -> .0019, 2 -> .0029, 5 -> .0098, 13 -> .0830
    d = np.arange(1, 12, dtype=float)
    for neg, paper_p in [((), 0.0010), ((1,), 0.0019), ((2,), 0.0029), ((5,), 0.0098),
                         ((11, 2), 0.0830)]:
        dd = d.copy()
        dd[[r - 1 for r in neg]] *= -1
        tab = wilcoxon_table({"A": 0.5 + dd / 100, "B": np.full(11, 0.5)}, best="A")
        assert tab.iloc[0]["statistic"] == sum(neg)
        assert tab.iloc[0]["p_value"] == pytest.approx(paper_p, abs=1e-4)  # paper truncates


def test_friedman() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0.55, 0.01, (11, 1))
    mat = pd.DataFrame(base + np.array([0.05, 0.0, -0.02, -0.04]) + rng.normal(0, 0.003, (11, 4)),
                       columns=["best", "m2", "m3", "m4"])
    res = friedman(mat)
    exp = sps.friedmanchisquare(*mat.to_numpy().T)
    assert res["statistic"] == pytest.approx(exp.statistic)
    assert res["p_value"] == pytest.approx(exp.pvalue) and res["conclusion"] == REJECT
    assert res["mean_ranks"]["best"] == pytest.approx(1.0)
    assert res["n_blocks"] == 11 and res["k_models"] == 4
    # mapping input, too few models -> nan
    small = friedman({"a": [1, 2], "b": [2, 3]})
    assert math.isnan(small["p_value"])
    # all equal -> p = 1
    assert friedman(pd.DataFrame(np.ones((4, 3))))["p_value"] == 1.0


def test_binomial_vs_half() -> None:
    r = binomial_vs_half(60, 100)
    assert r["p_value"] == pytest.approx(sps.binomtest(60, 100).pvalue)
    assert r["p_value"] == pytest.approx(0.05689, abs=1e-4)
    assert r["ci_lo"] < 0.6 < r["ci_hi"] and r["accuracy"] == 0.6
    assert binomial_vs_half(60, 100, alternative="greater")["p_value"] < r["p_value"]
    assert math.isnan(binomial_vs_half(0, 0)["p_value"])


def test_mcnemar_exact() -> None:
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    a = np.array([1, 1, 1, 1, 1, 0, 0, 1])   # right on first 7
    b = np.array([0, 0, 0, 0, 0, 0, 0, 1])   # wrong on first 5
    r = mcnemar(y, a, b)
    assert (r["b"], r["c"]) == (5, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5**5)
    assert mcnemar(y, a, a)["p_value"] == 1.0
    # NaN predictions (no market price) are dropped
    b2 = b.astype(float)
    b2[0] = np.nan
    assert mcnemar(y, a, b2)["n"] == 7
    with pytest.raises(ValueError):          # probabilities instead of labels
        mcnemar(y, a, np.full(8, 0.6))


def test_holm() -> None:
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    adj = holm([0.5, np.nan, 0.6])
    assert np.isnan(adj[1]) and np.allclose(adj[[0, 2]], [1.0, 1.0])
    assert holm([]).size == 0


def test_diebold_mariano_and_brier_vs_market() -> None:
    rng = np.random.default_rng(7)
    n = 600
    q = rng.random(n)
    y = (rng.random(n) < q).astype(int)
    p_good = np.clip(q + rng.normal(0, 0.02, n), 0, 1)     # knows the true probability
    p_mkt = np.clip(0.5 + 0.3 * (q - 0.5), 0, 1)            # shrunk towards 0.5
    res = brier_vs_market(y, p_good, p_mkt)
    assert res["better"] == "model" and res["statistic"] < 0 and res["p_value"] < 0.01
    assert res["brier_model"] < res["brier_market"] and res["conclusion"] == REJECT
    # identical forecasts -> statistic 0, p = 1
    same = diebold_mariano(np.ones(10), np.ones(10))
    assert same["statistic"] == 0.0 and same["p_value"] == pytest.approx(1.0)
    # with lags = 0 and large n it is a one-sample t-test on the loss differential
    d_a, d_b = rng.random(200), rng.random(200)
    dm = diebold_mariano(d_a, d_b, lags=0)
    t = sps.ttest_1samp(d_a - d_b, 0.0)
    assert dm["statistic"] == pytest.approx(t.statistic, rel=0.01)
    # NaN market prices dropped
    p_mkt2 = p_mkt.copy()
    p_mkt2[:10] = np.nan
    assert brier_vs_market(y, p_good, p_mkt2)["n"] == n - 10


def test_wilcoxon_two_constants_is_not_a_test_and_friedman_drop_constant() -> None:
    # two deterministic models copied across 15 seeds/windows: one comparison, not 15 pairs
    tab = wilcoxon_table({"A": np.full(15, 0.54), "B": np.full(15, 0.53), "C": np.full(15, 0.54)}, best="A")
    b = tab.set_index("model_b")
    assert math.isnan(b.loc["B", "p_value"]) and b.loc["B", "conclusion"] == ""
    assert b.loc["C", "p_value"] == 1.0                       # equal constants: no difference
    # one constant side stays a valid one-sample comparison
    rng = np.random.default_rng(0)
    one = wilcoxon_table({"A": np.full(15, 0.54), "D": 0.50 + rng.normal(0, 0.01, 15)}, best="A")
    assert one.iloc[0]["p_value"] < 0.01
    mat = pd.DataFrame({"k1": np.full(6, 0.54), "k2": np.full(6, 0.53),
                        "s1": 0.5 + rng.normal(0, 0.01, 6), "s2": 0.5 + rng.normal(0, 0.01, 6),
                        "s3": 0.5 + rng.normal(0, 0.01, 6)})
    res = friedman(mat, drop_constant=True)
    assert res["dropped_constant"] == ["k1", "k2"] and res["k_models"] == 3
