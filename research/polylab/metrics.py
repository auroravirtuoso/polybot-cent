"""Classification metrics (SPEC.md section 7; paper eqs. 1-5) and curve helpers.

Everything here is plain numpy (no sklearn calls), robust to the edge cases that show up
on small test sets: a single class in ``y``, a model that always predicts one class, or
non-finite probabilities (e.g. ``mkt_p_up`` is NaN when a market had no book). Rows whose
probability is not finite are dropped and ``n`` reports how many rows were scored.

Conventions
-----------
* ``y`` is the true label, 1 = market resolved Up.
* ``p`` is the predicted P(Up). The predicted class is ``p >= threshold`` (ties -> Up).
* Undefined ratios follow sklearn's ``zero_division=0`` convention (precision with no
  positive predictions = 0, MCC with a zero denominator = 0); ROC-AUC with one class is NaN.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

__all__ = [
    "classification_metrics",
    "confusion",
    "block_bootstrap_ci",
    "block_bootstrap",
    "calibration_curve",
    "roc_curve",
    "roc_auc",
    "wilson_ci",
    "METRIC_KEYS",
]

#: Keys returned by :func:`classification_metrics`, in display order.
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "auc", "mcc", "brier", "logloss", "n")

_EPS = 1e-15


def _clean(y: np.ndarray | pd.Series, p: np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return (y int8, p float64) with rows of non-finite ``p`` or ``y`` removed."""
    y_arr = np.asarray(y, dtype=float).ravel()
    p_arr = np.asarray(p, dtype=float).ravel()
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"y and p have different lengths: {y_arr.shape} vs {p_arr.shape}")
    ok = np.isfinite(p_arr) & np.isfinite(y_arr)
    return y_arr[ok].astype(np.int8), p_arr[ok]


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    """Confusion counts for binary labels: ``{"tn", "fp", "fn", "tp"}``."""
    y = np.asarray(y).astype(bool).ravel()
    pred = np.asarray(pred).astype(bool).ravel()
    return {
        "tn": int(np.sum(~y & ~pred)),
        "fp": int(np.sum(~y & pred)),
        "fn": int(np.sum(y & ~pred)),
        "tp": int(np.sum(y & pred)),
    }


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties count 1/2). NaN if one class only."""
    y, p = _clean(y, p)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)  # average ranks for ties
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def classification_metrics(y: np.ndarray | pd.Series, p: np.ndarray | pd.Series,
                           threshold: float = 0.5) -> dict[str, float]:
    """Accuracy, precision, recall, F1, ROC-AUC, MCC (paper eqs. 1-5), Brier, log loss, n.

    Parameters
    ----------
    y : true labels {0, 1}.
    p : predicted P(Up); non-finite entries are dropped (``n`` counts the scored rows).
    threshold : predicted class is ``p >= threshold``.

    Returns a dict with exactly :data:`METRIC_KEYS`. With ``n == 0`` every metric is NaN.
    """
    y, p = _clean(y, p)
    n = len(y)
    if n == 0:
        out = {k: float("nan") for k in METRIC_KEYS}
        out["n"] = 0
        return out
    pred = p >= threshold
    c = confusion(y, pred)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    p_clip = np.clip(p, _EPS, 1 - _EPS)
    logloss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log1p(-p_clip))
    return {
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc(y, p),
        "mcc": mcc,
        "brier": float(np.mean((p - y) ** 2)),
        "logloss": float(logloss),
        "n": n,
    }


def block_bootstrap(values: np.ndarray, block: int = 12, n: int = 2000, seed: int = 0,
                    stat: Literal["mean"] = "mean") -> np.ndarray:
    """Circular moving-block bootstrap replicates of the mean of a time-ordered series.

    Each replicate concatenates ``ceil(N / block)`` blocks of ``block`` consecutive values,
    starting at uniform random positions (wrapping around the end), truncated to N values.
    Preserves short-range autocorrelation (consecutive 5-minute markets are not independent).
    Returns the ``n`` replicate means (empty array if ``values`` is empty).
    """
    if stat != "mean":
        raise ValueError("only stat='mean' is supported")
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    size = len(v)
    if size == 0:
        return np.empty(0)
    block = int(max(1, min(block, size)))
    n_blocks = -(-size // block)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    # chunk the replicates to bound memory (n * size indices at most ~4M per chunk)
    chunk = max(1, 4_000_000 // (n_blocks * block))
    offs = np.arange(block)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        starts = rng.integers(0, size, size=(hi - lo, n_blocks))
        idx = (starts[:, :, None] + offs).reshape(hi - lo, -1)[:, :size] % size
        out[lo:hi] = v[idx].mean(axis=1)
    return out


def block_bootstrap_ci(y: np.ndarray | pd.Series, pred: np.ndarray | pd.Series, block: int = 12,
                       n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile ``1 - alpha`` CI of accuracy via a circular moving-block bootstrap over time.

    ``y`` and ``pred`` are time-ordered labels {0, 1} (pass ``p >= threshold`` for
    probabilities; anything else raises ``ValueError``). Rows with non-finite ``pred`` are
    dropped. Returns ``(lo, hi)``; NaNs
    if there is nothing to score.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    pr = np.asarray(pred, dtype=float).ravel()
    if y_arr.shape != pr.shape:
        raise ValueError(f"y and pred have different lengths: {y_arr.shape} vs {pr.shape}")
    ok = np.isfinite(y_arr) & np.isfinite(pr)
    if not np.isin(pr[ok], (0.0, 1.0)).all():
        raise ValueError("pred must be class labels {0, 1} (pass p >= threshold, not probabilities)")
    correct = (y_arr[ok] == pr[ok]).astype(float)
    reps = block_bootstrap(correct, block=block, n=n, seed=seed)
    if reps.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def wilson_ci(k: np.ndarray | int, n: np.ndarray | int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion (vectorised).

    Returns (lo, hi); NaN where ``n == 0``.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = norm.ppf(1 - alpha / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        phat = k / n
        den = 1 + z**2 / n
        centre = (phat + z**2 / (2 * n)) / den
        half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / den
    lo = np.where(n > 0, centre - half, np.nan)
    hi = np.where(n > 0, centre + half, np.nan)
    return lo, hi


def calibration_curve(y: np.ndarray | pd.Series, p: np.ndarray | pd.Series, n_bins: int = 10,
                      strategy: Literal["uniform", "quantile"] = "uniform",
                      alpha: float = 0.05) -> pd.DataFrame:
    """Reliability table: per bin of predicted P(Up), mean prediction vs observed Up rate.

    ``strategy="uniform"`` uses equal-width bins on [0, 1]; ``"quantile"`` uses equal-count
    bins (useful when predictions cluster near 0.5). Empty bins are omitted.

    Returns columns ``bin_lo, bin_hi, p_mean, y_rate, n, y_lo, y_hi`` (Wilson CI of the Up
    rate), one row per non-empty bin, ordered by ``p_mean``.
    """
    y, p = _clean(y, p)
    cols = ["bin_lo", "bin_hi", "p_mean", "y_rate", "n", "y_lo", "y_hi"]
    if len(y) == 0:
        return pd.DataFrame(columns=cols)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([p.min(), p.max() + 1e-12])
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    cnt = np.bincount(b, minlength=nb)
    p_sum = np.bincount(b, weights=p, minlength=nb)
    y_sum = np.bincount(b, weights=y.astype(float), minlength=nb)
    keep = cnt > 0
    lo, hi = wilson_ci(y_sum[keep], cnt[keep], alpha)
    out = pd.DataFrame({
        "bin_lo": edges[:-1][keep], "bin_hi": edges[1:][keep],
        "p_mean": p_sum[keep] / cnt[keep], "y_rate": y_sum[keep] / cnt[keep],
        "n": cnt[keep].astype(int), "y_lo": lo, "y_hi": hi,
    })
    return out.sort_values("p_mean", ignore_index=True)


def roc_curve(y: np.ndarray | pd.Series, p: np.ndarray | pd.Series) -> pd.DataFrame:
    """ROC curve points (``fpr, tpr, threshold``), from (0, 0) to (1, 1).

    One point per distinct score (descending thresholds; the first row has threshold +inf).
    With a single class in ``y`` the undefined rate is NaN.
    """
    y, p = _clean(y, p)
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    # last index of each run of equal scores
    distinct = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1] if len(ps) else np.array([], dtype=int)
    tps = np.cumsum(ys)[distinct].astype(float)
    fps = (distinct + 1 - tps).astype(float)
    n_pos, n_neg = float(ys.sum()), float(len(ys) - ys.sum())
    tps, fps = np.r_[0.0, tps], np.r_[0.0, fps]
    thr = np.r_[np.inf, ps[distinct]]
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = tps / n_pos if n_pos else np.full_like(tps, np.nan)
        fpr = fps / n_neg if n_neg else np.full_like(fps, np.nan)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
