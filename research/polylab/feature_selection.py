"""Feature selection (SPEC.md section 6): the paper's three methods plus the literature's.

Paper (Omole & Enke 2024, section "Feature selection"):

* ``boruta``   -- Boruta (Kursa & Rudnicki 2010): shadow features, random-forest importance
                  Z-scores, MZSA, iterated two-sided binomial test with Bonferroni correction.
* ``ga``       -- genetic-algorithm wrapper, fitness = random forest scored by time-series CV.
* ``lightgbm`` -- LightGBM gain importance + recursive elimination scored by time-series CV
                  (or the paper's alternative "top n" rule).

Datasets the paper also uses: ``none`` (alias ``all``: every feature) and ``univariate``
(the price-only column, :data:`polylab.config.UNIVARIATE_FEATURE`).

Literature the paper cites (Tripathi & Sharma 2022; Zhu et al. 2023; Erfanian et al. 2022):
``corr_filter``, ``xgb_importance``, ``rf_importance``, ``best_first`` (forward best-first
search over CFS merit), ``pca`` (a *transform*, not a subset), ``pso`` (binary particle
swarm wrapper), ``vif`` (iterative VIF < 10) and ``evolutionary`` (a (mu+lambda) evolution
strategy with self-adaptive mutation, distinct from the GA).

Conventions
-----------
* Fit on the TRAINING split only (the runner does this); rows of ``X`` must be in time
  order. Every internal cross-validation is :class:`~sklearn.model_selection.TimeSeriesSplit`
  (expanding window, never shuffled), so no fold is ever scored on rows older than its
  training rows.
* Deterministic given ``seed`` (all randomness flows from ``numpy.random.default_rng(seed)``;
  parallel pools -- loky processes for the wrapper fitness, threads elsewhere -- gather
  results in submission order).
* Supervised methods need both classes in ``y`` (ValueError otherwise); ``none``,
  ``univariate``, ``pca`` and ``vif`` ignore ``y``.
* ``select`` always returns at least ``min_features`` (default 1) columns for subset
  methods: if a method selects nothing, the best-scored features are added and the fact is
  recorded in ``info["fallback_added"]``.
"""
from __future__ import annotations

import heapq
import inspect
import itertools
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.parallel import Parallel, delayed
from scipy import stats
from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import UNIVARIATE_FEATURE

__all__ = [
    "METHODS",
    "PAPER_METHODS",
    "BASIC_METHODS",
    "LIT_METHODS",
    "METHOD_INFO",
    "SelectionResult",
    "select",
]

PAPER_METHODS: list[str] = ["boruta", "ga", "lightgbm"]
BASIC_METHODS: list[str] = ["none", "univariate"]
LIT_METHODS: list[str] = [
    "corr_filter", "xgb_importance", "rf_importance", "best_first",
    "pca", "pso", "vif", "evolutionary",
]
METHODS: list[str] = PAPER_METHODS + BASIC_METHODS + LIT_METHODS
_ALIASES: dict[str, str] = {"all": "none"}
_UNSUPERVISED: frozenset[str] = frozenset({"none", "univariate", "pca", "vif"})

#: Display metadata per method: label, family ("paper" | "basic" | "lit"), kind
#: ("wrapper" | "embedded" | "filter" | "transform" | "fixed"), citation, and what the
#: per-feature ``scores`` mean (``higher_is_better`` is False only for ``vif``).
METHOD_INFO: dict[str, dict[str, Any]] = {
    "boruta": dict(label="Boruta", family="paper", kind="wrapper",
                   citation="Omole & Enke 2024 §Boruta; Kursa & Rudnicki 2010",
                   score="median RF importance Z-score over Boruta iterations", higher_is_better=True),
    "ga": dict(label="Genetic algorithm", family="paper", kind="wrapper",
               citation="Omole & Enke 2024 §GA; Chen & Zhou 2020",
               score="share of the final GA population that includes the feature", higher_is_better=True),
    "lightgbm": dict(label="LightGBM", family="paper", kind="embedded",
                     citation="Omole & Enke 2024 §LightGBM",
                     score="LightGBM gain importance (share of total), all features", higher_is_better=True),
    "none": dict(label="All features", family="basic", kind="fixed", citation="Omole & Enke 2024 (original dataset)",
                 score="none", higher_is_better=True),
    "univariate": dict(label="Univariate (price only)", family="basic", kind="fixed",
                       citation="Omole & Enke 2024 (univariate dataset)", score="1 for the price column",
                       higher_is_better=True),
    "corr_filter": dict(label="Correlation filter", family="lit", kind="filter",
                        citation="Tripathi & Sharma 2022 (cited by Omole & Enke 2024)",
                        score="|Pearson r| with the label", higher_is_better=True),
    "xgb_importance": dict(label="XGBoost importance", family="lit", kind="embedded",
                           citation="Zhu et al. 2023 (cited by Omole & Enke 2024)",
                           score="XGBoost gain importance (share of total)", higher_is_better=True),
    "rf_importance": dict(label="Random-forest importance", family="lit", kind="embedded",
                          citation="Zhu et al. 2023 (cited by Omole & Enke 2024)",
                          score="RF mean decrease in impurity (share of total)", higher_is_better=True),
    "best_first": dict(label="Best-first search (CFS)", family="lit", kind="filter",
                       citation="Erfanian et al. 2022 (cited by Omole & Enke 2024); Hall 1999 (CFS)",
                       score="|Pearson r| with the label", higher_is_better=True),
    "pca": dict(label="PCA", family="lit", kind="transform",
                citation="Erfanian et al. 2022 (cited by Omole & Enke 2024)",
                score="variance-weighted squared loading over kept components", higher_is_better=True),
    "pso": dict(label="Binary PSO", family="lit", kind="wrapper",
                citation="Erfanian et al. 2022 (cited by Omole & Enke 2024); Kennedy & Eberhart 1997",
                score="share of personal-best positions that include the feature", higher_is_better=True),
    "vif": dict(label="VIF < 10", family="lit", kind="filter",
                citation="Erfanian et al. 2022 (cited by Omole & Enke 2024)",
                score="VIF (final for kept features, at removal for dropped ones)", higher_is_better=False),
    "evolutionary": dict(label="(mu+lambda) evolution strategy", family="lit", kind="wrapper",
                         citation="Erfanian et al. 2022 (cited by Omole & Enke 2024)",
                         score="share of the final parent population that includes the feature",
                         higher_is_better=True),
}


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------


@dataclass
class SelectionResult:
    """Outcome of one feature-selection run (fitted on a training split).

    Attributes:
        method: canonical method key (``"all"`` is reported as ``"none"``).
        input_names: the feature names the method was fitted on (column order of ``X``).
        selected: input features kept (for ``pca``: every input, since all feed the PCs).
        scores: one float per input feature (``nan`` where not meaningful); see
            ``METHOD_INFO[method]["score"]`` for the meaning and direction.
        is_transform: True for ``pca`` -- the output columns are new components.
        transform: fitted transformer (``pca`` only) mapping input columns to components.
        output_names: names of the columns :meth:`apply` returns (``selected`` for subset
            methods, ``["pc01", ...]`` for ``pca``).
        info: method diagnostics (iterations, histories, decisions, timings, parameters).
        seconds: wall time of the selection.
    """

    method: str
    input_names: list[str]
    selected: list[str]
    scores: dict[str, float]
    is_transform: bool = False
    transform: TransformerMixin | None = None
    output_names: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.output_names:
            self.output_names = list(self.selected)

    @property
    def n_selected(self) -> int:
        """Number of output columns (selected features, or components for ``pca``)."""
        return len(self.output_names)

    def apply(self, X: np.ndarray | pd.DataFrame, feature_names: Sequence[str] | None = None) -> np.ndarray:
        """Map any split's feature matrix to the selected columns (or PCA components).

        ``X`` may be a DataFrame (columns located by name) or an array whose columns are
        named ``feature_names`` (default: the names the selection was fitted on).
        """
        if isinstance(X, pd.DataFrame):
            names = list(X.columns) if feature_names is None else list(feature_names)
            X = X.to_numpy()
        else:
            names = self.input_names if feature_names is None else list(feature_names)
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(names):
            raise ValueError(f"apply: X has shape {X.shape} but {len(names)} column names")
        pos = {n: i for i, n in enumerate(names)}
        wanted = self.input_names if self.is_transform else self.selected
        missing = [n for n in wanted if n not in pos]
        if missing:
            raise KeyError(f"apply: columns missing from X: {missing[:5]}")
        cols = X[:, [pos[n] for n in wanted]]
        if self.is_transform:
            assert self.transform is not None
            return np.asarray(self.transform.transform(cols), dtype=X.dtype if X.dtype.kind == "f" else np.float64)
        return cols

    def to_frame(self) -> pd.DataFrame:
        """One row per input feature: ``feature, selected, score`` (SPEC 9 features.parquet)."""
        chosen = set(self.selected)
        return pd.DataFrame({
            "feature": self.input_names,
            "selected": [n in chosen for n in self.input_names],
            "score": [float(self.scores.get(n, np.nan)) for n in self.input_names],
        })


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------


def select(
    method: str,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    feature_names: Sequence[str] | None = None,
    seed: int = 0,
    *,
    min_features: int = 1,
    **kw: Any,
) -> SelectionResult:
    """Run feature-selection ``method`` on a training split.

    Args:
        method: one of :data:`METHODS` (``"all"`` is accepted as an alias of ``"none"``).
        X: (n, F) finite features, rows in time order (oldest first). A DataFrame's columns
            are used as ``feature_names`` when those are not given.
        y: (n,) binary labels {0, 1}.
        feature_names: column names of ``X``.
        seed: random seed; the result is deterministic given the seed and inputs.
        min_features: subset methods return at least this many features (best-scored
            fill-ins, recorded in ``info["fallback_added"]``).
        **kw: method-specific options (see the ``_sel_<method>`` functions), e.g.
            ``n_splits``, ``population``, ``generations``, ``max_iter``. Unknown options
            raise TypeError, except ``n_jobs`` which every method accepts (ignored by the
            ones that do not parallelise).

    Returns:
        A :class:`SelectionResult`.
    """
    key = _ALIASES.get(method, method)
    if key not in _SELECTORS:
        raise ValueError(f"unknown feature-selection method {method!r}; choose from {METHODS}")
    Xa, ya, names = _prepare(X, y, feature_names)
    if key not in _UNSUPERVISED and np.unique(ya).size < 2:
        raise ValueError(f"{key}: y has a single class; supervised selection is undefined")
    fn = _SELECTORS[key]
    sig = inspect.signature(fn).parameters
    if "n_jobs" in kw and "n_jobs" not in sig and not any(v.kind is v.VAR_KEYWORD for v in sig.values()):
        kw.pop("n_jobs")                            # accepted everywhere for runner convenience
    t_start = time.perf_counter()
    res = fn(Xa, ya, names, seed, **kw)
    res.method = key
    res.input_names = list(names)
    if not res.is_transform and len(res.selected) < min(min_features, len(names)):
        res = _fill_to_min(res, min(min_features, len(names)))
    res.seconds = time.perf_counter() - t_start
    res.info.setdefault("seed", seed)
    return res


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _prepare(
    X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series, feature_names: Sequence[str] | None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate and convert inputs to (float64 array, int array, names)."""
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if feature_names is None else list(feature_names)
        Xa = X.to_numpy(dtype=np.float64)
    else:
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {Xa.shape}")
        names = [f"x{i}" for i in range(Xa.shape[1])] if feature_names is None else list(feature_names)
    y_raw = np.asarray(y).ravel()
    if not np.isin(y_raw, (0, 1)).all():
        raise ValueError("y must be binary {0, 1}")
    ya = y_raw.astype(np.int64)
    if Xa.shape[0] != ya.shape[0]:
        raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.shape[0]}")
    if Xa.shape[1] != len(names):
        raise ValueError(f"X has {Xa.shape[1]} columns but {len(names)} feature names")
    if len(set(names)) != len(names):
        raise ValueError("feature names must be unique")
    if not np.isfinite(Xa).all():
        raise ValueError("X contains non-finite values (impute first; SPEC 3)")
    return Xa, ya, names


def _result(names: list[str], mask: np.ndarray, scores: np.ndarray | None, **info: Any) -> SelectionResult:
    """Build a subset SelectionResult from a boolean mask over ``names``."""
    sc = np.full(len(names), np.nan) if scores is None else np.asarray(scores, dtype=float)
    return SelectionResult(
        method="", input_names=list(names),
        selected=[n for n, m in zip(names, mask) if m],
        scores={n: float(s) for n, s in zip(names, sc)},
        info=info,
    )


def _fill_to_min(res: SelectionResult, k: int) -> SelectionResult:
    """Add best-scored unselected features until ``k`` are selected."""
    better_high = METHOD_INFO[res.method].get("higher_is_better", True)
    chosen = set(res.selected)

    def rank_key(n: str) -> float:
        s = res.scores.get(n, np.nan)
        if not np.isfinite(s):
            return math.inf
        return -s if better_high else s

    pool = sorted((n for n in res.input_names if n not in chosen), key=lambda n: (rank_key(n), res.input_names.index(n)))
    added = pool[: k - len(res.selected)]
    chosen |= set(added)
    res.selected = [n for n in res.input_names if n in chosen]
    res.output_names = list(res.selected)
    res.info["fallback_added"] = added
    return res


def _abs_corr_with_y(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson r| between each column and y (0 for constant columns). Vectorised."""
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    denom = np.sqrt((Xc**2).sum(axis=0) * (yc**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc * yc[:, None]).sum(axis=0) / denom
    return np.nan_to_num(np.abs(r), nan=0.0)


def _abs_corr_matrix(X: np.ndarray) -> np.ndarray:
    """|Pearson r| between columns (0 off-diagonal for constant columns, 1 on the diagonal)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(X, rowvar=False)
    R = np.nan_to_num(np.abs(np.atleast_2d(R)), nan=0.0)
    np.fill_diagonal(R, 1.0)
    return R


def _score(y_true: np.ndarray, p: np.ndarray, scoring: str) -> float:
    """Score P(class 1) predictions; nan when undefined (single-class fold)."""
    if scoring == "roc_auc":
        return float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) == 2 else np.nan
    if scoring == "accuracy":
        return float(accuracy_score(y_true, p >= 0.5))
    if scoring == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, p >= 0.5)) if len(np.unique(y_true)) == 2 else np.nan
    if scoring == "neg_log_loss":
        return -float(log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
    raise ValueError(f"unknown scoring {scoring!r}")


def _booster_threads(n_jobs: int, cap: int = 8) -> int:
    """Thread count for LightGBM/XGBoost. Negative n_jobs -> min(cap, cores): on ~1-2k rows
    these libraries slow down sharply (5-10x measured) when spinning on every core of a
    shared machine."""
    if n_jobs > 0:
        return n_jobs
    return max(1, min(cap, (os.cpu_count() or 1) + 1 + n_jobs))


def _threads(n_jobs: int, backend: str = "threading") -> Parallel:
    """Worker pool; results always come back in submission order (deterministic)."""
    return Parallel(n_jobs=n_jobs, backend=backend)


def _ts_folds(n: int, n_splits: int, gap: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window, time-ordered CV folds (train strictly before test)."""
    return list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.zeros((n, 1))))


def _repair_empty(pop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Switch one random gene on in every all-zero row."""
    empty = np.flatnonzero(~pop.any(axis=1))
    if empty.size:
        pop[empty, rng.integers(0, pop.shape[1], size=empty.size)] = True
    return pop


def _random_population(size: int, p: int, rng: np.random.Generator, density: tuple[float, float]) -> np.ndarray:
    """Random bit strings; each individual has its own inclusion probability ~ U(density)."""
    dens = rng.uniform(density[0], density[1], size=size)[:, None]
    return _repair_empty(rng.random((size, p)) < dens, rng)


# --------------------------------------------------------------------------------------
# Wrapper fitness: random forest scored by time-series CV (GA, PSO, ES)
# --------------------------------------------------------------------------------------


def _rf_fold_score(
    X: np.ndarray, y: np.ndarray, fold: tuple[np.ndarray, np.ndarray], cols: np.ndarray,
    rf_params: dict[str, Any], scoring: str,
) -> float:
    """CV score of one RF on one time-ordered fold restricted to columns ``cols``."""
    tr, te = fold
    if len(np.unique(y[tr])) < 2:
        return np.nan
    rf = RandomForestClassifier(**rf_params)
    rf.fit(X[np.ix_(tr, cols)], y[tr])
    return _score(y[te], rf.predict_proba(X[np.ix_(te, cols)])[:, 1], scoring)


class _SubsetScorer:
    """Cached fitness of feature subsets: mean time-series-CV score of a random forest.

    fitness(mask) = mean_folds score(RF on X[:, mask]) - size_penalty * |mask| / F.
    The forest's random_state is the same for every subset, so subsets are compared on equal
    footing and the run is deterministic. (fold, subset) fits run in a joblib pool
    (``backend``: "loky" processes by default -- ~1.5x faster than threads for many small
    forests; "threading" avoids process start-up).
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seed: int,
        *,
        n_splits: int = 3,
        gap: int = 0,
        scoring: str = "roc_auc",
        n_estimators: int = 60,
        max_depth: int | None = 6,
        min_samples_leaf: int = 5,
        max_features: str | float = "sqrt",
        size_penalty: float = 0.02,
        n_jobs: int = -1,
        backend: str = "loky",
    ) -> None:
        self.X, self.y = X, y
        self.folds = _ts_folds(len(y), n_splits, gap)
        self.scoring = scoring
        self.size_penalty = size_penalty
        self.n_jobs = n_jobs
        self.backend = backend
        self.rf_params = dict(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=seed, n_jobs=1,
        )
        self.cache: dict[bytes, tuple[float, float]] = {}   # key -> (fitness, raw cv score)
        self.n_fits = 0

    def evaluate(self, masks: np.ndarray) -> np.ndarray:
        """Fitness of each boolean row of ``masks`` (-inf for the empty subset)."""
        masks = np.asarray(masks, dtype=bool)
        keys = [m.tobytes() for m in masks]
        todo: dict[bytes, np.ndarray] = {}
        for k, m in zip(keys, masks):
            if k not in self.cache and k not in todo and m.any():
                todo[k] = np.flatnonzero(m)
        tasks = [(k, f) for k in todo for f in range(len(self.folds))]
        if tasks:
            out = _threads(self.n_jobs, self.backend)(
                delayed(_rf_fold_score)(self.X, self.y, self.folds[f], todo[k], self.rf_params, self.scoring)
                for k, f in tasks
            )
            self.n_fits += len(tasks)
            per_key: dict[bytes, list[float]] = {}
            for (k, _), s in zip(tasks, out):
                per_key.setdefault(k, []).append(s)
            for k, vals in per_key.items():
                arr = np.asarray(vals, dtype=float)
                raw = float(np.nanmean(arr)) if np.isfinite(arr).any() else -math.inf
                self.cache[k] = (raw - self.size_penalty * len(todo[k]) / self.X.shape[1], raw)
        return np.array([self.cache[k][0] if k in self.cache else -math.inf for k in keys])

    def raw(self, mask: np.ndarray) -> float:
        """Un-penalised CV score of an already evaluated subset."""
        return self.cache.get(np.asarray(mask, dtype=bool).tobytes(), (-math.inf, -math.inf))[1]


_SCORER_KEYS = ("n_splits", "gap", "scoring", "n_estimators", "max_depth", "min_samples_leaf",
                "max_features", "size_penalty", "n_jobs", "backend")


def _make_scorer(X: np.ndarray, y: np.ndarray, seed: int, kw: dict[str, Any]) -> _SubsetScorer:
    unknown = set(kw) - set(_SCORER_KEYS)
    if unknown:
        raise TypeError(f"unexpected keyword argument(s) {sorted(unknown)}")
    return _SubsetScorer(X, y, seed, **kw)


# --------------------------------------------------------------------------------------
# Paper method 1: Boruta
# --------------------------------------------------------------------------------------


def _forest_importance(rf: RandomForestClassifier, kind: str) -> np.ndarray:
    """Per-feature importance of a fitted forest.

    ``"z"``: Z-score of the impurity importance over trees, mean / (sd / sqrt(T)) -- the
    analogue of R randomForest's scaled importance that Boruta (and the paper) calls a
    Z-score. ``"mean"``: plain mean decrease in impurity (as BorutaPy).
    """
    per_tree = np.array([t.feature_importances_ for t in rf.estimators_])
    mean = per_tree.mean(axis=0)
    if kind == "mean":
        return mean
    if kind != "z":
        raise ValueError(f"unknown importance {kind!r}")
    se = per_tree.std(axis=0, ddof=1) / math.sqrt(per_tree.shape[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(se > 0, mean / se, 0.0)
    return z


def _boruta_decide(
    hits: np.ndarray, runs: int, n_tests: int, alpha: float, correction: str = "bonferroni"
) -> tuple[np.ndarray, np.ndarray]:
    """Boruta's per-round test (R ``Boruta:::doTests``): masks (confirm, reject).

    Two one-sided exact binomial tests of each hit count against Bin(``runs``, 0.5):
    confirm if P(H >= hits) < alpha, reject if P(H <= hits) < alpha, after Bonferroni
    multiplication by ``n_tests`` (R adjusts over *all* attributes, decided or not).
    """
    p_acc = stats.binom.sf(hits - 1, runs, 0.5)    # P(H >= hits)
    p_rej = stats.binom.cdf(hits, runs, 0.5)       # P(H <= hits)
    if correction == "bonferroni":
        p_acc = np.minimum(1.0, p_acc * n_tests)
        p_rej = np.minimum(1.0, p_rej * n_tests)
    elif correction != "none":
        raise ValueError("correction must be 'bonferroni' or 'none'")
    return p_acc < alpha, p_rej < alpha


def _sel_boruta(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    max_iter: int = 100,
    alpha: float = 0.01,
    correction: str = "bonferroni",
    importance: str = "z",
    perc: float = 100.0,
    tentative: str = "drop",
    n_estimators: int = 200,
    max_depth: int | None = 7,
    min_samples_leaf: int = 1,
    n_jobs: int = -1,
) -> SelectionResult:
    """Boruta all-relevant selection (paper steps 1-6; Kursa & Rudnicki 2010).

    Each iteration: shadow copies of the still-undecided-or-confirmed features are shuffled
    column-wise (duplicated first until there are at least 5 shadows, as R Boruta does, so
    the MZSA is not the max of one or two values), an RF is trained on [real | shadow],
    importance Z-scores are computed and a
    feature scores a *hit* when its Z exceeds the MZSA (max Z among shadows; ``perc`` < 100
    uses that percentile instead, as BorutaPy). After iteration ``r`` each tentative feature
    is tested with two one-sided exact binomial tests of its hit count against Bin(r, 0.5)
    ("two-sided test on MZSA"); p-values are Bonferroni-adjusted over all F features, as in
    R's ``doTests`` (``correction="none"`` disables) and compared with ``alpha``: significantly more hits ->
    confirmed, significantly fewer -> rejected (and dropped from later forests). Stops when
    nothing is tentative or after ``max_iter`` forests.

    ``tentative``: what to do with features still undecided at the end -- ``"drop"`` (R
    Boruta's getSelectedAttributes default), ``"keep"``, or ``"rough_fix"`` (R
    TentativeRoughFix: keep if median Z > median MZSA).
    """
    if tentative not in ("drop", "keep", "rough_fix"):
        raise ValueError("tentative must be 'drop', 'keep' or 'rough_fix'")
    if correction not in ("bonferroni", "none"):
        raise ValueError("correction must be 'bonferroni' or 'none'")
    rng = np.random.default_rng(seed)
    n, p = X.shape
    status = np.zeros(p, dtype=np.int8)            # 0 tentative, 1 confirmed, -1 rejected
    hits = np.zeros(p, dtype=np.int64)
    imp_hist: list[np.ndarray] = []                # per iteration, nan where not in the forest
    mzsa_hist: list[float] = []
    decided_at = np.zeros(p, dtype=np.int64)
    runs = 0
    for runs in range(1, max_iter + 1):
        active = np.flatnonzero(status >= 0)
        k = active.size
        Xa = X[:, active]
        reps = -(-5 // k)                          # R: at least 5 shadow attributes
        shadows = rng.permuted(np.tile(Xa, (1, reps)) if reps > 1 else Xa, axis=0)  # shuffle each column
        rf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features="sqrt", random_state=int(rng.integers(2**31 - 1)), n_jobs=n_jobs,
        )
        rf.fit(np.hstack([Xa, shadows]), y)
        imp = _forest_importance(rf, importance)
        real, shadow = imp[:k], imp[k:]
        mzsa = float(np.percentile(shadow, perc))
        row = np.full(p, np.nan)
        row[active] = real
        imp_hist.append(row)
        mzsa_hist.append(mzsa)
        hits[active] += real > mzsa

        tent = np.flatnonzero(status == 0)
        to_acc, to_rej = _boruta_decide(hits[tent], runs, p, alpha, correction)
        acc, rej = tent[to_acc], tent[to_rej]
        status[acc], status[rej] = 1, -1
        decided_at[acc] = decided_at[rej] = runs
        if not (status == 0).any():
            break

    hist = np.vstack(imp_hist)
    with np.errstate(all="ignore"):
        med_imp = np.nanmedian(hist, axis=0)
    med_mzsa = float(np.median(mzsa_hist))
    still = np.flatnonzero(status == 0)
    mask = status == 1
    if tentative == "keep":
        mask[still] = True
    elif tentative == "rough_fix":
        mask[still[med_imp[still] > med_mzsa]] = True
    decision = np.where(status == 1, "Confirmed", np.where(status == -1, "Rejected", "Tentative"))
    return _result(
        names, mask, med_imp,
        iterations=runs, hits=dict(zip(names, hits.tolist())), decision=dict(zip(names, decision.tolist())),
        decided_at=dict(zip(names, decided_at.tolist())), median_mzsa=med_mzsa,
        n_confirmed=int((status == 1).sum()), n_rejected=int((status == -1).sum()),
        n_tentative=int(still.size), params=dict(max_iter=max_iter, alpha=alpha, correction=correction,
                                                 importance=importance, perc=perc, tentative=tentative,
                                                 n_estimators=n_estimators, max_depth=max_depth),
    )


# --------------------------------------------------------------------------------------
# Paper method 2: genetic algorithm wrapper
# --------------------------------------------------------------------------------------


def _sel_ga(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    population: int = 20,
    generations: int = 15,
    crossover_prob: float = 0.8,
    mutation_prob: float | None = None,
    tournament: int = 3,
    elitism: int = 2,
    init_density: tuple[float, float] = (0.05, 0.3),
    patience: int | None = None,
    **scorer_kw: Any,
) -> SelectionResult:
    """Genetic-algorithm wrapper (paper: initialise, evaluate, select, crossover, mutate).

    Chromosome = bit mask over features. Fitness = mean TimeSeriesSplit score (``scoring``,
    default ROC-AUC -- smoother than accuracy on ~1-2k rows) of a random forest on the
    subset, minus ``size_penalty`` (default 0.02) x fraction of features used, a mild
    parsimony pressure so pure-noise features are not kept by chance. Operators: tournament
    selection (size ``tournament``), uniform crossover (``crossover_prob``), bit-flip mutation
    (rate ``mutation_prob``, default 1/F), ``elitism`` best carried over unchanged.
    Individuals start with their own inclusion density ~ U(``init_density``) for diversity
    of subset sizes. Returns the best subset ever evaluated. ``patience`` stops early after
    that many generations without improvement. Scorer options: ``n_splits`` (3), ``gap``,
    ``scoring``, ``n_estimators`` (60), ``max_depth`` (6), ``min_samples_leaf`` (5),
    ``size_penalty``, ``n_jobs`` (-1).
    """
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    mut = 1.0 / p if mutation_prob is None else mutation_prob
    elitism = min(elitism, population)
    scorer = _make_scorer(X, y, seed, scorer_kw)
    pop = _random_population(population, p, rng, init_density)
    fit = scorer.evaluate(pop)
    best_i = int(np.argmax(fit))
    best_mask, best_fit = pop[best_i].copy(), float(fit[best_i])
    history = [best_fit]
    stale = 0

    def pick() -> np.ndarray:
        cand = rng.integers(0, population, size=tournament)
        return pop[cand[np.argmax(fit[cand])]]

    for _ in range(generations):
        order = np.argsort(-fit, kind="stable")
        children: list[np.ndarray] = [pop[i].copy() for i in order[:elitism]]
        while len(children) < population:
            a, b = pick(), pick()
            if rng.random() < crossover_prob:
                swap = rng.random(p) < 0.5
                c1, c2 = np.where(swap, a, b), np.where(swap, b, a)
            else:
                c1, c2 = a.copy(), b.copy()
            for c in (c1, c2):
                c ^= rng.random(p) < mut
                children.append(c)
        pop = _repair_empty(np.array(children[:population]), rng)
        fit = scorer.evaluate(pop)
        i = int(np.argmax(fit))
        if fit[i] > best_fit + 1e-12:
            best_mask, best_fit, stale = pop[i].copy(), float(fit[i]), 0
        else:
            stale += 1
        history.append(best_fit)
        if patience is not None and stale >= patience:
            break

    return _result(
        names, best_mask, pop.mean(axis=0),
        best_fitness=best_fit, best_cv_score=scorer.raw(best_mask), history=history,
        generations_run=len(history) - 1, n_subsets_evaluated=len(scorer.cache), n_fits=scorer.n_fits,
        params=dict(population=population, generations=generations, crossover_prob=crossover_prob,
                    mutation_prob=mut, tournament=tournament, elitism=elitism,
                    init_density=init_density, **scorer_kw),
    )


# --------------------------------------------------------------------------------------
# Paper method 3: LightGBM importance + recursive elimination
# --------------------------------------------------------------------------------------


def _lgbm_params(seed: int, n_jobs: int, overrides: dict[str, Any] | None) -> dict[str, Any]:
    params: dict[str, Any] = dict(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        importance_type="gain", random_state=seed, n_jobs=n_jobs, verbose=-1,
        deterministic=True, force_row_wise=True,
    )
    params.update(overrides or {})
    return params


def _sel_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    rule: str = "rfe",
    n_features: int | None = None,
    step: float = 0.1,
    rfe_min: int = 1,
    n_splits: int = 3,
    gap: int = 0,
    scoring: str = "roc_auc",
    se_factor: float = 1.0,
    lgbm_params: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> SelectionResult:
    """LightGBM embedded selection (paper: rank by importance, then top-n or recursive).

    Scores are the gain importances (shares of total gain) of a LightGBM fitted on all rows
    and all features.

    ``rule="rfe"`` (default): recursive feature elimination scored by TimeSeriesSplit CV,
    as sklearn's RFECV. A fixed size schedule (drop the ``step`` fraction, at least one,
    down to ``rfe_min``) is shared by all folds; within each fold, RFE runs on the fold's
    training rows only (drop the lowest-gain features of the model fitted at the current
    size) and every size is scored on the fold's test rows. Sizes are compared by the
    mean fold score (per-fold curves in ``info["cv_fold_scores"]``); the final subset is
    the same elimination run on the whole split down to the chosen size. (A single path
    ranked by fold-averaged gain would let later folds' training rows -- earlier folds'
    test rows -- shape the path those test rows then score.) The chosen size is the
    *smallest* one whose CV score is
    within ``se_factor`` standard errors of the best (the 1-SE rule, Breiman et al. 1984),
    which guards against keeping noise features on a noisy CV curve; ``se_factor=0``
    takes the best-scoring subset.

    ``rule="top_n"``: keep the ``n_features`` highest-gain features (default: all features
    with non-zero gain).
    """
    import lightgbm as lgb

    p = X.shape[1]
    full = lgb.LGBMClassifier(**_lgbm_params(seed, _booster_threads(n_jobs), lgbm_params)).fit(X, y)
    gain = np.asarray(full.booster_.feature_importance(importance_type="gain"), dtype=float)
    share = gain / gain.sum() if gain.sum() > 0 else gain

    if rule == "top_n":
        k = int((gain > 0).sum()) if n_features is None else min(int(n_features), p)
        order = np.argsort(-gain, kind="stable")
        mask = np.zeros(p, dtype=bool)
        mask[order[:k]] = True
        return _result(names, mask, share, rule="top_n", n_features=int(mask.sum()))
    if rule != "rfe":
        raise ValueError("rule must be 'rfe' or 'top_n'")

    floor = max(1, min(int(rfe_min), p))
    sizes = [p]
    while sizes[-1] > floor:
        cur = sizes[-1]
        sizes.append(cur - min(max(1, int(step * cur)), cur - floor))

    def path(
        rows: np.ndarray, test: np.ndarray | None, params: dict[str, Any], upto: int
    ) -> tuple[list[np.ndarray], list[float]]:
        """RFE on ``rows`` only, for sizes[0..upto]: feature set and (if ``test``) test score.

        The elimination order comes from models fitted on ``rows`` alone, so a fold's
        curve never depends on its test rows or anything later (sklearn RFECV-style).
        """
        if len(np.unique(y[rows])) < 2:
            return [], [np.nan] * (upto + 1)
        cur, feats, scores = np.arange(p), [], []
        for i in range(upto + 1):
            feats.append(cur.copy())
            if test is None and i == upto:
                break                                    # feature set known; no fit needed
            m = lgb.LGBMClassifier(**params).fit(X[np.ix_(rows, cur)], y[rows])
            if test is not None:
                scores.append(_score(y[test], m.predict_proba(X[np.ix_(test, cur)])[:, 1], scoring))
            if i < upto:
                imp = np.asarray(m.booster_.feature_importance(importance_type="gain"), dtype=float)
                cur = cur[np.sort(np.argsort(-imp, kind="stable")[: sizes[i + 1]])]
        return feats, scores

    folds = _ts_folds(len(y), n_splits, gap)
    fold_params = _lgbm_params(seed, 1, lgbm_params)
    out = _threads(n_jobs)(delayed(path)(tr, te, fold_params, len(sizes) - 1) for tr, te in folds)
    fold_scores = np.array([o[1] for o in out], dtype=float)          # (folds, sizes)
    steps: list[dict[str, Any]] = []
    for j, k in enumerate(sizes):
        ok = fold_scores[:, j][np.isfinite(fold_scores[:, j])]
        mean = float(ok.mean()) if ok.size else -math.inf
        se = float(ok.std(ddof=1) / math.sqrt(ok.size)) if ok.size > 1 else 0.0
        steps.append(dict(n=int(k), score=mean, se=se))

    best = max(steps, key=lambda s: (s["score"], -s["n"]))
    ok_steps = [s for s in steps if s["score"] >= best["score"] - se_factor * best["se"]]
    chosen = min(ok_steps, key=lambda s: (s["n"], -s["score"]))
    # Final subset: the same elimination run on the whole training split down to chosen n.
    j_star = sizes.index(chosen["n"])
    full_feats, _ = path(np.arange(len(y)), None, _lgbm_params(seed, _booster_threads(n_jobs), lgbm_params), j_star)
    mask = np.zeros(p, dtype=bool)
    mask[full_feats[j_star]] = True
    return _result(
        names, mask, share,
        rule="rfe", cv_curve=[(s["n"], s["score"], s["se"]) for s in steps],
        cv_fold_scores=fold_scores.tolist(),
        best_n=best["n"], best_score=best["score"], chosen_n=chosen["n"], chosen_score=chosen["score"],
        params=dict(step=step, n_splits=n_splits, scoring=scoring, se_factor=se_factor),
    )


# --------------------------------------------------------------------------------------
# Paper datasets: all features / univariate
# --------------------------------------------------------------------------------------


def _sel_none(X: np.ndarray, y: np.ndarray, names: list[str], seed: int) -> SelectionResult:
    """Every feature (the paper's original dataset)."""
    return _result(names, np.ones(len(names), dtype=bool), None)


def _sel_univariate(
    X: np.ndarray, y: np.ndarray, names: list[str], seed: int, *, feature: str = UNIVARIATE_FEATURE
) -> SelectionResult:
    """The single price-only column (the paper's univariate dataset)."""
    if feature not in names:
        raise ValueError(f"univariate: column {feature!r} not among the features")
    mask = np.array([n == feature for n in names])
    return _result(names, mask, mask.astype(float), feature=feature)


# --------------------------------------------------------------------------------------
# Literature: filters and importances
# --------------------------------------------------------------------------------------


def _sel_corr_filter(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    alpha: float = 0.05,
    redundancy: float = 0.9,
) -> SelectionResult:
    """Correlation filtering (relevance + redundancy).

    Relevance: keep features whose Pearson (point-biserial) correlation with the label is
    significant at ``alpha`` (two-sided t-test; ``alpha=1`` keeps all). Redundancy: visit
    survivors by decreasing |r| and drop any whose |r| with an already kept feature exceeds
    ``redundancy``.
    """
    n = len(y)
    r = _abs_corr_with_y(X, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / np.maximum(1e-300, 1 - r**2))
    pval = 2 * stats.t.sf(t, df=n - 2)
    R = _abs_corr_matrix(X)
    kept: list[int] = []
    for j in np.argsort(-r, kind="stable"):
        if pval[j] >= alpha:
            continue
        if kept and R[j, kept].max() > redundancy:
            continue
        kept.append(int(j))
    mask = np.zeros(len(names), dtype=bool)
    mask[kept] = True
    return _result(names, mask, r, p_values=dict(zip(names, pval.tolist())), alpha=alpha, redundancy=redundancy)


def _threshold_mask(imp: np.ndarray, threshold: str | float, top_n: int | None) -> np.ndarray:
    """SelectFromModel-style rule: top_n, or importance >= threshold ('mean', 'median', float)."""
    if top_n is not None:
        mask = np.zeros(imp.size, dtype=bool)
        mask[np.argsort(-imp, kind="stable")[: int(top_n)]] = True
        return mask
    thr = {"mean": imp.mean(), "median": np.median(imp)}.get(threshold, threshold)  # type: ignore[arg-type]
    return (imp >= float(thr)) & (imp > 0)


def _sel_xgb_importance(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    threshold: str | float = "mean",
    top_n: int | None = None,
    xgb_params: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> SelectionResult:
    """XGBoost gain importance; keep features with importance >= ``threshold`` (or ``top_n``)."""
    from xgboost import XGBClassifier

    params: dict[str, Any] = dict(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        importance_type="gain", tree_method="hist", random_state=seed,
        n_jobs=_booster_threads(n_jobs), verbosity=0,
    )
    params.update(xgb_params or {})
    m = XGBClassifier(**params).fit(X, y)
    imp = np.asarray(m.feature_importances_, dtype=float)
    return _result(names, _threshold_mask(imp, threshold, top_n), imp, threshold=threshold, top_n=top_n)


def _sel_rf_importance(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    threshold: str | float = "mean",
    top_n: int | None = None,
    n_estimators: int = 500,
    min_samples_leaf: int = 5,
    n_jobs: int = -1,
) -> SelectionResult:
    """Random-forest impurity importance; keep features >= ``threshold`` (or ``top_n``)."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features="sqrt",
        random_state=seed, n_jobs=n_jobs,
    ).fit(X, y)
    imp = rf.feature_importances_
    return _result(names, _threshold_mask(imp, threshold, top_n), imp, threshold=threshold, top_n=top_n)


def _sel_best_first(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    max_stale: int = 5,
    max_expansions: int = 2000,
) -> SelectionResult:
    """Forward best-first search over the CFS merit (Weka's BestFirst + CfsSubsetEval).

    merit(S) = k * mean|r(f, y)| / sqrt(k + k(k-1) * mean|r(f, f')|)  (Hall 1999).
    The open list is a priority queue of subsets; the best one is expanded by adding each
    remaining feature; the search stops after ``max_stale`` consecutive expansions that do
    not improve the best merit (Weka default 5) or ``max_expansions``. Deterministic.
    """
    p = X.shape[1]
    rcy = _abs_corr_with_y(X, y)
    R = _abs_corr_matrix(X)
    np.fill_diagonal(R, 0.0)
    counter = itertools.count()
    # node: (-merit, tiebreak, members tuple, sum_rcy, sum_pairs)
    open_list: list[tuple[float, int, tuple[int, ...], float, float]] = [(-0.0, next(counter), (), 0.0, 0.0)]
    visited: set[frozenset[int]] = {frozenset()}
    best_merit, best_set = 0.0, ()
    stale = expansions = 0
    while open_list and stale < max_stale and expansions < max_expansions:
        _, _, members, s_rcy, s_pairs = heapq.heappop(open_list)
        expansions += 1
        mem = np.array(members, dtype=int)
        cand = np.setdiff1d(np.arange(p), mem)
        if cand.size == 0:
            stale += 1
            continue
        k1 = mem.size + 1
        c_rcy = s_rcy + rcy[cand]
        c_pairs = s_pairs + (R[np.ix_(cand, mem)].sum(axis=1) if mem.size else np.zeros(cand.size))
        merit = c_rcy / np.sqrt(k1 + 2.0 * c_pairs)
        improved = False
        for j, m, a, b in zip(cand, merit, c_rcy, c_pairs):
            key = frozenset((*members, int(j)))
            if key in visited:
                continue
            visited.add(key)
            child = tuple(sorted(key))
            heapq.heappush(open_list, (-float(m), next(counter), child, float(a), float(b)))
            if m > best_merit + 1e-12:
                best_merit, best_set, improved = float(m), child, True
        stale = 0 if improved else stale + 1
    mask = np.zeros(p, dtype=bool)
    mask[list(best_set)] = True
    return _result(names, mask, rcy, merit=best_merit, expansions=expansions, max_stale=max_stale)


def _sel_vif(
    X: np.ndarray, y: np.ndarray, names: list[str], seed: int, *, threshold: float = 10.0
) -> SelectionResult:
    """Iterative VIF filter: drop the highest-VIF feature until every VIF < ``threshold``.

    VIF_j = [R^{-1}]_jj with R the correlation matrix of the remaining features (a tiny
    ridge keeps perfectly collinear sets invertible: they get huge VIFs and go first).
    Constant columns are dropped up front (VIF undefined; score inf). Ignores ``y``.
    """
    p = X.shape[1]
    vif_at = np.full(p, np.nan)
    const = X.std(axis=0) == 0
    vif_at[const] = np.inf
    keep = list(np.flatnonzero(~const))
    while len(keep) > 1:
        with np.errstate(invalid="ignore"):
            R = np.corrcoef(X[:, keep], rowvar=False)
        vif = np.diag(np.linalg.inv(R + 1e-9 * np.eye(len(keep))))
        j = int(np.argmax(vif))
        vif_at[keep] = vif
        if vif[j] < threshold:
            break
        keep.pop(j)
    if len(keep) == 1:
        vif_at[keep] = 1.0
    mask = np.zeros(p, dtype=bool)
    mask[keep] = True
    return _result(names, mask, vif_at, threshold=threshold)


def _sel_pca(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    n_components: int | float = 0.95,
    standardize: bool = True,
) -> SelectionResult:
    """PCA transform (not a subset). ``n_components``: int, or variance share to keep.

    Fitted on the training rows only; apply to other splits with ``result.apply(X)``. Inputs
    are re-standardised inside the pipeline (harmless if already standardised). Scores =
    sum over kept components of explained-variance-ratio x squared loading.
    """
    steps: list[tuple[str, Any]] = [("scale", StandardScaler())] if standardize else []
    if isinstance(n_components, (int, np.integer)):
        n_components = int(n_components)
        n_components = min(n_components, *X.shape)
    steps.append(("pca", PCA(n_components=n_components, svd_solver="full", random_state=seed)))
    pipe = Pipeline(steps).fit(X)
    pca: PCA = pipe.named_steps["pca"]
    contrib = (pca.explained_variance_ratio_[:, None] * pca.components_**2).sum(axis=0)
    k = pca.n_components_
    width = max(2, len(str(k)))
    return SelectionResult(
        method="pca", input_names=list(names), selected=list(names),
        scores={n: float(s) for n, s in zip(names, contrib)}, is_transform=True, transform=pipe,
        output_names=[f"pc{i + 1:0{width}d}" for i in range(k)],
        info=dict(n_components=int(k), explained_variance=float(pca.explained_variance_ratio_.sum()),
                  explained_variance_ratio=pca.explained_variance_ratio_.tolist()),
    )


# --------------------------------------------------------------------------------------
# Literature: binary particle swarm and (mu+lambda) evolution strategy (wrappers)
# --------------------------------------------------------------------------------------


def _sel_pso(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    swarm: int = 20,
    iterations: int = 15,
    inertia: tuple[float, float] = (0.9, 0.4),
    c1: float = 2.0,
    c2: float = 2.0,
    v_max: float = 6.0,
    transfer: str = "v",
    init_density: tuple[float, float] = (0.05, 0.3),
    **scorer_kw: Any,
) -> SelectionResult:
    """Binary particle swarm optimisation wrapper (Kennedy & Eberhart 1997).

    Velocity update v = w v + c1 r1 (pbest - x) + c2 r2 (gbest - x), clipped to +-``v_max``,
    inertia w decreasing linearly over ``inertia``. Position update by transfer function:
    ``"s"`` = original sigmoid (bit = 1 with prob. sigmoid(v)); ``"v"`` (default) = V-shaped
    |tanh(v)| bit-flip probability (Mirjalili & Lewis 2013), which keeps converged bits
    stable instead of re-randomising them at v ~ 0 -- far better in a 15-iteration budget.
    Fitness is the same RF / time-series-CV wrapper as the GA (see ``_SubsetScorer``).
    """
    if transfer not in ("s", "v"):
        raise ValueError("transfer must be 's' or 'v'")
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    scorer = _make_scorer(X, y, seed, scorer_kw)
    pos = _random_population(swarm, p, rng, init_density)
    vel = np.zeros((swarm, p))
    fit = scorer.evaluate(pos)
    pbest, pbest_fit = pos.copy(), fit.copy()
    g = int(np.argmax(fit))
    gbest, gbest_fit = pos[g].copy(), float(fit[g])
    history = [gbest_fit]
    for it in range(iterations):
        w = inertia[0] + (inertia[1] - inertia[0]) * it / max(1, iterations - 1)
        r1, r2 = rng.random((swarm, p)), rng.random((swarm, p))
        xf = pos.astype(float)
        vel = w * vel + c1 * r1 * (pbest - xf) + c2 * r2 * (gbest[None, :] - xf)
        vel = np.clip(vel, -v_max, v_max)
        u = rng.random((swarm, p))
        if transfer == "s":
            pos = u < 1.0 / (1.0 + np.exp(-vel))
        else:
            pos = pos ^ (u < np.abs(np.tanh(vel)))
        pos = _repair_empty(pos, rng)
        fit = scorer.evaluate(pos)
        better = fit > pbest_fit
        pbest[better], pbest_fit[better] = pos[better], fit[better]
        g = int(np.argmax(pbest_fit))
        if pbest_fit[g] > gbest_fit + 1e-12:
            gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])
        history.append(gbest_fit)
    return _result(
        names, gbest, pbest.mean(axis=0),
        best_fitness=gbest_fit, best_cv_score=scorer.raw(gbest), history=history,
        n_subsets_evaluated=len(scorer.cache), n_fits=scorer.n_fits,
        params=dict(swarm=swarm, iterations=iterations, inertia=inertia, c1=c1, c2=c2, v_max=v_max,
                    transfer=transfer, **scorer_kw),
    )


def _sel_evolutionary(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    seed: int,
    *,
    mu: int = 5,
    lam: int = 15,
    generations: int = 15,
    init_density: tuple[float, float] = (0.05, 0.3),
    tau: float | None = None,
    **scorer_kw: Any,
) -> SelectionResult:
    """(mu+lambda) evolution strategy with self-adaptive bit-flip rate (no crossover).

    Each individual carries its own mutation rate s. Offspring: pick a parent uniformly,
    s' = clip(s * exp(tau * N(0,1)), 1/F, 0.5) (log-normal self-adaptation, tau default
    1/sqrt(F)), flip each bit with prob. s'. Survivors: the best ``mu`` of parents and
    offspring together (plus-selection, truncation). This differs from the GA in having no
    recombination, deterministic truncation selection and self-adapted mutation strength.
    Fitness = the same RF / time-series-CV wrapper as the GA.
    """
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    tau = 1.0 / math.sqrt(p) if tau is None else tau
    lo, hi = 1.0 / p, 0.5
    scorer = _make_scorer(X, y, seed, scorer_kw)
    parents = _random_population(mu, p, rng, init_density)
    rates = np.full(mu, min(hi, 2.0 / p))
    fit = scorer.evaluate(parents)
    history = [float(fit.max())]
    for _ in range(generations):
        idx = rng.integers(0, mu, size=lam)
        child_rates = np.clip(rates[idx] * np.exp(tau * rng.standard_normal(lam)), lo, hi)
        children = parents[idx] ^ (rng.random((lam, p)) < child_rates[:, None])
        children = _repair_empty(children, rng)
        child_fit = scorer.evaluate(children)
        allp = np.vstack([parents, children])
        allf = np.concatenate([fit, child_fit])
        allr = np.concatenate([rates, child_rates])
        keep = np.argsort(-allf, kind="stable")[:mu]
        parents, fit, rates = allp[keep], allf[keep], allr[keep]
        history.append(float(fit[0]))
    best = parents[int(np.argmax(fit))]
    return _result(
        names, best, parents.mean(axis=0),
        best_fitness=float(fit.max()), best_cv_score=scorer.raw(best), history=history,
        final_rates=rates.tolist(), n_subsets_evaluated=len(scorer.cache), n_fits=scorer.n_fits,
        params=dict(mu=mu, lam=lam, generations=generations, tau=tau, **scorer_kw),
    )


_SELECTORS: dict[str, Callable[..., SelectionResult]] = {
    "boruta": _sel_boruta,
    "ga": _sel_ga,
    "lightgbm": _sel_lightgbm,
    "none": _sel_none,
    "univariate": _sel_univariate,
    "corr_filter": _sel_corr_filter,
    "xgb_importance": _sel_xgb_importance,
    "rf_importance": _sel_rf_importance,
    "best_first": _sel_best_first,
    "pca": _sel_pca,
    "pso": _sel_pso,
    "vif": _sel_vif,
    "evolutionary": _sel_evolutionary,
}
assert set(_SELECTORS) == set(METHODS)
