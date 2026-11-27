"""Significance tests (SPEC.md section 7; paper Tables 3 and 4).

* :func:`wilcoxon_table` - best model vs each other model, Wilcoxon signed-rank test on
  scores paired over matched seeds / windows / folds (paper Table 3).
* :func:`friedman` - Friedman test over a blocks x models score matrix (paper Table 4).
* :func:`binomial_vs_half` - exact binomial test of accuracy against a coin flip.
* :func:`mcnemar` - exact McNemar test of two classifiers on the same samples
  (used for "model vs ``market``").
* :func:`diebold_mariano` / :func:`brier_vs_market` - paired test of per-sample losses
  (Brier score of the model vs the market price) with a HAC variance (consecutive
  5-minute markets are autocorrelated) and the Harvey-Leybourne-Newbold correction.
* :func:`holm` - Holm-Bonferroni step-down adjustment of a family of p-values.

The paper's conclusions read "Reject null" / "Accept null"; we keep that wording for
side-by-side comparison ("Accept null" means *failed to reject* at ``alpha``).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

__all__ = [
    "REJECT",
    "ACCEPT",
    "conclusion",
    "wilcoxon_table",
    "friedman",
    "binomial_vs_half",
    "mcnemar",
    "holm",
    "diebold_mariano",
    "brier_vs_market",
]

REJECT = "Reject null"
ACCEPT = "Accept null"

#: Scores are compared after rounding to this many decimals (removes float noise, see _wilcoxon).
_DIFF_DECIMALS = 12

ScoreSet = Mapping[Any, float] | pd.Series | Sequence[float] | np.ndarray


def conclusion(p: float, alpha: float = 0.05) -> str:
    """Paper-style verdict for a p-value ("" if p is NaN)."""
    if p is None or not np.isfinite(p):
        return ""
    return REJECT if p < alpha else ACCEPT


def _as_series(scores: ScoreSet) -> pd.Series:
    """Scores keyed by their pairing key (seed / window / fold); positional if unkeyed."""
    if isinstance(scores, pd.Series):
        s = scores
    elif isinstance(scores, Mapping):
        s = pd.Series(dict(scores), dtype=float)
    else:
        s = pd.Series(np.asarray(scores, dtype=float))
    s = s.astype(float)
    if s.index.has_duplicates:
        raise ValueError("duplicate pairing keys in a score set")
    return s


def holm(pvals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1). NaNs are left as NaN
    and do not count towards the family size."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    adj = np.maximum.accumulate((m - np.arange(m)) * pv[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank (statistic = min(W+, W-), as in the paper).

    Zero differences are dropped (``zero_method="wilcox"``); scipy uses the exact null
    distribution for small samples. All differences zero -> (0, 1).

    Differences are rounded to ``_DIFF_DECIMALS`` decimals first: scores such as accuracy
    are multiples of 1/n_test, and ``k1/n - k2/n`` vs ``k3/n - k4/n`` with equal integer
    gaps differ in the last ulp, which would otherwise break ties (and zero differences)
    and change both the ranks, the statistic and the p-value.
    """
    d = np.round(a - b, _DIFF_DECIMALS)
    if len(d) == 0:
        return float("nan"), float("nan")
    if np.all(d == 0):
        return 0.0, 1.0
    res = sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def _constant(x: np.ndarray) -> bool:
    """True if every score is the same value (up to float noise)."""
    r = np.round(np.asarray(x, dtype=float), _DIFF_DECIMALS)
    return bool(len(r) and np.all(r == r[0]))


def wilcoxon_table(scores_by_model: Mapping[str, ScoreSet], best: str | None = None,
                   alpha: float = 0.05) -> pd.DataFrame:
    """Paper Table 3: Wilcoxon signed-rank test of ``best`` vs every other model.

    Parameters
    ----------
    scores_by_model : model label -> scores (e.g. test accuracy) keyed by the pairing key
        (``{"seed=0": .53, ..., "win=30": .51}`` or a Series with that index). Models are
        paired on the keys they share (inner join); plain sequences pair by position.
    best : reference model; default = highest mean score.
    alpha : significance level for the conclusion.

    Returns a DataFrame (one row per comparison, ordered as given) with columns
    ``pair, model_a, model_b, n_pairs, mean_a, mean_b, mean_diff, statistic, p_value,
    p_holm, conclusion`` where ``conclusion`` uses the raw p-value like the paper.

    A pair whose two score sets are each a single replicated value (e.g. two deterministic
    models whose seed/window rows are copies of one fit) is one comparison, not ``n_pairs``
    independent ones: its statistic and p-value are NaN (conclusion "") unless the values are
    equal (p = 1).
    """
    series = {name: _as_series(s) for name, s in scores_by_model.items()}
    cols = ["pair", "model_a", "model_b", "n_pairs", "mean_a", "mean_b", "mean_diff",
            "statistic", "p_value", "p_holm", "conclusion"]
    if not series:
        return pd.DataFrame(columns=cols)
    if best is None:
        best = max(series, key=lambda k: np.nanmean(series[k].to_numpy()) if len(series[k]) else -np.inf)
    if best not in series:
        raise KeyError(f"best model {best!r} not in scores_by_model")
    ref = series[best]
    rows = []
    for name, s in series.items():
        if name == best:
            continue
        joined = pd.concat([ref.rename("a"), s.rename("b")], axis=1, join="inner").dropna()
        a, b = joined["a"].to_numpy(), joined["b"].to_numpy()
        stat, p = _wilcoxon(a, b)
        if len(a) > 1 and _constant(a) and _constant(b) and np.isfinite(p) and p < 1.0:
            # both sides are one value replicated (deterministic models copied across seeds /
            # windows): a single comparison, not len(a) independent pairs -> no test possible
            stat, p = float("nan"), float("nan")
        rows.append({
            "pair": f"{best} vs {name}", "model_a": best, "model_b": name, "n_pairs": len(a),
            "mean_a": float(a.mean()) if len(a) else np.nan,
            "mean_b": float(b.mean()) if len(b) else np.nan,
            "mean_diff": float((a - b).mean()) if len(a) else np.nan,
            "statistic": stat, "p_value": p,
        })
    out = pd.DataFrame(rows, columns=cols[:-2])
    out["p_holm"] = holm(out["p_value"].to_numpy()) if len(out) else []
    out["conclusion"] = [conclusion(p, alpha) for p in out["p_value"]]
    return out


def friedman(scores: pd.DataFrame | Mapping[str, ScoreSet], alpha: float = 0.05,
             drop_constant: bool = False) -> dict[str, Any]:
    """Paper Table 4: Friedman test that all models perform alike.

    ``scores`` is a blocks x models matrix (rows = matched seeds/windows/folds, columns =
    models) or a mapping model -> keyed scores (joined on keys). Rows with any NaN are
    dropped. Needs >= 3 models and >= 2 complete blocks, otherwise statistic/p are NaN.

    Returns ``{"statistic", "p_value", "n_blocks", "k_models", "conclusion",
    "mean_ranks"}`` where ``mean_ranks`` maps model -> average rank (1 = best, i.e.
    highest score).

    ``drop_constant`` removes models whose score is the same in every block (deterministic
    models replicated across seeds): two or more such columns keep a fixed relative order in
    every block, which breaks the exchangeability the Friedman null distribution assumes and
    inflates the statistic. The dropped names are returned under ``"dropped_constant"``.
    """
    if isinstance(scores, pd.DataFrame):
        mat = scores.astype(float)
    else:
        mat = pd.concat({k: _as_series(v) for k, v in scores.items()}, axis=1, join="inner")
    mat = mat.dropna(axis=0, how="any").round(_DIFF_DECIMALS)   # equal scores tie exactly
    dropped: list[str] = []
    if drop_constant and len(mat) > 1:
        const = [c for c in mat.columns if mat[c].nunique() == 1]
        dropped = [str(c) for c in const]
        mat = mat.drop(columns=const)
    n, k = mat.shape
    ranks = mat.rank(axis=1, ascending=False).mean(axis=0) if n else pd.Series(dtype=float)
    out: dict[str, Any] = {"statistic": float("nan"), "p_value": float("nan"), "n_blocks": int(n),
                           "k_models": int(k), "conclusion": "",
                           "mean_ranks": {str(c): float(v) for c, v in ranks.items()}}
    if drop_constant:
        out["dropped_constant"] = dropped
    if k < 3 or n < 2:
        return out
    vals = mat.to_numpy()
    if np.all(vals == vals[:, :1]):  # every block ties all models -> no evidence of a difference
        out.update(statistic=0.0, p_value=1.0, conclusion=ACCEPT)
        return out
    res = sps.friedmanchisquare(*vals.T)
    out.update(statistic=float(res.statistic), p_value=float(res.pvalue),
               conclusion=conclusion(float(res.pvalue), alpha))
    return out


def binomial_vs_half(correct: int, n: int, alternative: str = "two-sided",
                     alpha: float = 0.05) -> dict[str, float]:
    """Exact binomial test of ``correct`` successes out of ``n`` against p = 0.5.

    Returns ``{"k", "n", "accuracy", "p_value", "ci_lo", "ci_hi"}`` (Clopper-Pearson CI).
    ``alternative`` is passed to :func:`scipy.stats.binomtest` ("greater" asks "better
    than a coin?").
    """
    correct, n = int(correct), int(n)
    if n <= 0:
        return {"k": correct, "n": n, "accuracy": float("nan"), "p_value": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan")}
    res = sps.binomtest(correct, n, 0.5, alternative=alternative)
    ci = res.proportion_ci(confidence_level=1 - alpha, method="exact")
    return {"k": correct, "n": n, "accuracy": correct / n, "p_value": float(res.pvalue),
            "ci_lo": float(ci.low), "ci_hi": float(ci.high)}


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test that classifiers A and B have equal accuracy.

    ``b`` = samples A gets right and B wrong, ``c`` = A wrong and B right; under H0 the
    discordant pairs split 50/50: p = two-sided binomial test of min(b, c) out of b + c.
    Predictions are labels {0, 1}; rows where either is NaN are dropped (e.g. no market
    price: pass ``np.where(np.isfinite(m), m >= 0.5, np.nan)``).
    Returns ``{"b", "c", "n", "statistic", "p_value"}``; p = 1 when there are no
    discordant pairs.
    """
    y = np.asarray(y, dtype=float).ravel()
    a = np.asarray(pred_a, dtype=float).ravel()
    bb = np.asarray(pred_b, dtype=float).ravel()
    if not (y.shape == a.shape == bb.shape):
        raise ValueError("y, pred_a and pred_b must have the same length")
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(bb)
    if not (np.isin(a[ok], (0.0, 1.0)).all() and np.isin(bb[ok], (0.0, 1.0)).all()):
        raise ValueError("predictions must be class labels {0, 1} (NaN = no prediction), "
                         "not probabilities")
    ra, rb = a[ok] == y[ok], bb[ok] == y[ok]
    b = int(np.sum(ra & ~rb))
    c = int(np.sum(~ra & rb))
    p = 1.0 if b + c == 0 else float(sps.binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "n": int(ok.sum()), "statistic": float(min(b, c)), "p_value": p}


def _newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of ``d`` (Bartlett kernel), i.e. Var(mean) * n."""
    n = len(d)
    e = d - d.mean()
    lrv = float(e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * float(e[k:] @ e[:-k]) / n
    return lrv


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int | None = None,
                    alternative: str = "two-sided") -> dict[str, float]:
    """Diebold-Mariano test of equal expected loss for paired, time-ordered losses.

    ``d_t = loss_a_t - loss_b_t``; statistic = mean(d) / sqrt(LRV / n) with a Newey-West
    (Bartlett) long-run variance using ``lags`` lags (default ``floor(n ** (1/3))``), scaled
    by the Harvey-Leybourne-Newbold (1997) small-sample factor and compared with Student t
    (n - 1 df). Negative statistic = A has lower loss. ``alternative="less"`` tests
    "A has lower loss than B". Rows with a non-finite loss are dropped.

    Returns ``{"mean_diff", "statistic", "p_value", "n", "lags"}``.
    """
    la = np.asarray(loss_a, dtype=float).ravel()
    lb = np.asarray(loss_b, dtype=float).ravel()
    ok = np.isfinite(la) & np.isfinite(lb)
    d = la[ok] - lb[ok]
    n = len(d)
    nan = float("nan")
    if n < 3:
        return {"mean_diff": float(d.mean()) if n else nan, "statistic": nan, "p_value": nan,
                "n": n, "lags": 0}
    h = int(math.floor(n ** (1 / 3))) if lags is None else int(lags)
    lrv = _newey_west_var(d, h)
    mean = float(d.mean())
    if lrv <= 0:
        stat = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    else:
        # HLN correction with forecast horizon 1 (one market ahead): sqrt((n - 1) / n)
        stat = mean / math.sqrt(lrv / n) * math.sqrt((n - 1) / n)
    df = n - 1
    if alternative == "two-sided":
        p = 2 * sps.t.sf(abs(stat), df)
    elif alternative == "less":
        p = sps.t.cdf(stat, df)
    elif alternative == "greater":
        p = sps.t.sf(stat, df)
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    return {"mean_diff": mean, "statistic": float(stat), "p_value": float(p), "n": n, "lags": h}


def brier_vs_market(y: np.ndarray, p_model: np.ndarray, p_market: np.ndarray,
                    lags: int | None = None, alpha: float = 0.05) -> dict[str, Any]:
    """Is the model's Brier score different from the market price's? (DM test on squared errors.)

    Rows without a market price (NaN) are dropped. Returns the :func:`diebold_mariano`
    dict plus ``brier_model``, ``brier_market``, ``better`` ("model" / "market" / "tie")
    and ``conclusion``.
    """
    y = np.asarray(y, dtype=float).ravel()
    pm = np.asarray(p_model, dtype=float).ravel()
    pk = np.asarray(p_market, dtype=float).ravel()
    ok = np.isfinite(y) & np.isfinite(pm) & np.isfinite(pk)
    la, lb = (pm[ok] - y[ok]) ** 2, (pk[ok] - y[ok]) ** 2
    res: dict[str, Any] = diebold_mariano(la, lb, lags=lags)
    res["brier_model"] = float(la.mean()) if ok.any() else float("nan")
    res["brier_market"] = float(lb.mean()) if ok.any() else float("nan")
    md = res["mean_diff"]
    res["better"] = "tie" if not np.isfinite(md) or md == 0 else ("model" if md < 0 else "market")
    res["conclusion"] = conclusion(res["p_value"], alpha)
    return res
