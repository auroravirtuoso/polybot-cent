"""Experiment runner (SPEC.md sections 8 and 9): ``python -m polylab.experiments``.

Runs every prediction method of :mod:`polylab.models` under the paper's protocols and writes
``results/<run_id>/`` (schema below), resumably and in parallel.

Protocols (SPEC section 8)
--------------------------
``paper``  (offset 0, the paper's chronological 80/20 split, fold 0)

* ``search``   random search per (model, dataset): ``TimeSeriesSplit(3)`` on the TRAIN rows
  only (never valid/test), ``n_iter`` candidates (classical 12, DL 6 by default; candidate 0
  is always the model's default = the paper's architecture), DL ``max_epochs`` capped at 100
  during the search, at seed 0 and W = 7. Paper models are searched per dataset; literature
  models once on ``all`` and the result is reused for every dataset / FS method / offset.
  One ``runs.parquet`` row per candidate (``study == "search"``, metrics = out-of-fold CV).
* ``seed``     paper models (cnn_lstm, lstnet, tcn, arima) x {boruta, ga, lightgbm, all,
  univariate}, seeds 0..10 at W = 7 (paper Fig. 6).
* ``window``   the same, W in {3, 5, 7, 14, 30} at seed 0 (paper Fig. 7).
* ``lit``      literature models (lit_dl, lit_ml) x the 5 datasets x seeds 0..2 at W = 7
  (deterministic models once).
* ``baseline`` the baselines once.
* ``fs_lit``   the literature's FS methods x {logreg, lightgbm, cnn_lstm}.

``offsets``  every offset in ``OFFSETS``: baselines, lit_ml (dataset ``all``), paper models
on ``boruta`` and ``all`` (seed 0, W = 7), each with the offset's own selection.

``walkforward``  expanding window; the last 50 % of markets split into 5 consecutive test
blocks (folds 1..5); each fold trains on everything before its block (last 10 % = valid)
and refits the scaler, the feature selection and the hyperparameter search (``search`` rows with
``protocol == "walkforward"``, TimeSeriesSplit CV on that fold's training rows only). Run for
the top-10 non-baseline (model, dataset) configs by mean paper-protocol test accuracy (W = 7
runs) plus all baselines. Pooled rows (``fold == -1``) score the concatenated out-of-sample
predictions of the 5 folds. Caveat: the configs are chosen on the paper test set, which is
exactly walk-forward folds 4-5, so the 5-fold pooled score is optimistic for them;
``stats.json`` ``walkforward.pooled_untouched`` pools only the folds whose test rows precede the
paper test set (no tuning or selection step saw their labels).

Conventions
-----------
* Day-of-week features are EXCLUDED everywhere (``EXCLUDE_FEATURES``): the record spans about a
  week, so test weekdays are absent from train and the features extrapolate.
* Scaler and feature selection are fitted on the training rows only, once per
  (offset, fold, method) and reused by every model / seed / window (``prep/*.pkl``).
  Selection seed is 0 (the paper varies the model seed, not the dataset).
* Models that use ``valid`` (early stopping: the neural nets, xgboost, lightgbm) get
  ``(train, valid)``; every other model is fitted on ``concat_splits(train, valid)``.
* Deterministic, window-agnostic results are not refitted: ``arima`` is fitted once per
  dataset and its seed/window-study rows are copies (``copied_from`` names the fitted run);
  the window study's W = 7 row of a stochastic model is a copy of its seed-0 run.
* Fold numbering: 0 = the chronological 80/20 split; 1..5 = walk-forward blocks; -1 = pooled.
* Resumable: run keys already in the output without an error are skipped; rows with an error
  are retried (``--no-retry-errors`` keeps them). Results are appended to
  ``parts/*.parquet`` as they arrive and consolidated at the end.
* A run that raises is recorded with its traceback in ``error``; it never stops the run.

Results (SPEC section 9): ``meta.json``, ``runs.parquet``, ``predictions.parquet``,
``features.parquet``, ``stats.json``, ``log.txt``; ``results/latest`` points at the newest
complete non-quick run (or at the quick run while no other exists).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import heapq
import json
import logging
import math
import multiprocessing as mp
import pickle
import platform
import subprocess
import sys
import time
import traceback
import warnings
import zlib
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from . import config, metrics, pipeline, stats
from . import feature_selection as fsel

__all__ = [
    "EXCLUDE_FEATURES", "RUN_COLUMNS", "PRED_COLUMNS", "FEATURE_COLUMNS", "Settings",
    "build_settings", "fold_split", "candidates", "run_key", "main",
]

LOG = logging.getLogger("polylab.experiments")

EXCLUDE_FEATURES: tuple[str, ...] = ("f_cal_dow_*",)
PAPER_MODELS = ["cnn_lstm", "lstnet", "tcn", "arima"]
FS_LIT_MODELS = ["logreg", "lightgbm", "cnn_lstm"]
OFFSET_PAPER_FS = ["boruta", "all"]
#: Models whose ``fit`` uses ``valid`` (early stopping); the rest train on train + valid.
VALID_USERS_EXTRA = {"xgboost", "lightgbm"}
SEARCH_EPOCH_CAP = 100
CV_SPLITS = 3
BOOT_N = 2000
BOOT_BLOCK = 12

#: runs.parquet columns: SPEC section 9 first, then extensions.
RUN_COLUMNS = [
    "run_key", "protocol", "study", "model", "family", "fs", "n_features", "window", "seed",
    "offset_s", "fold", "accuracy", "precision", "recall", "f1", "auc", "mcc", "brier",
    "logloss", "n_test", "acc_ci_lo", "acc_ci_hi", "train_acc", "fit_seconds", "params", "error",
    # extensions
    "label", "kind", "stochastic", "pred_up_rate", "valid_acc", "n_train", "n_valid",
    "uses_valid", "mkt_acc", "acc_minus_mkt", "brier_mkt", "brier_minus_mkt", "p_binom",
    "p_mcnemar", "p_brier_dm", "p_binom_holm", "p_mcnemar_holm", "p_brier_dm_holm",
    "search_group", "search_cv_acc", "copied_from", "derived", "test_first_id", "test_last_id",
    "train_info", "finished_utc",
]
_STR_COLS = {"run_key", "protocol", "study", "model", "family", "fs", "params", "error", "label",
             "kind", "search_group", "copied_from", "derived", "train_info", "finished_utc"}
_INT_COLS = {"n_features", "window", "seed", "offset_s", "fold", "n_test", "n_train", "n_valid",
             "test_first_id", "test_last_id"}
_BOOL_COLS = {"stochastic", "uses_valid"}
PRED_COLUMNS = ["run_key", "market_id", "t0_ms", "offset_s", "y", "p_up", "mkt_p_up", "up_bid", "up_ask"]
FEATURE_COLUMNS = ["fs", "offset_s", "fold", "feature", "selected", "score", "is_transform", "n_output"]

_MODEL_COST = {  # rough fit seconds at W=7 on ~1.7k rows (scheduling order and ETA only)
    "cnn_lstm": 9, "lstnet": 18, "tcn": 24, "arima": 0.5, "lstm": 4, "lstm_ar": 4, "cnn1d": 4,
    "gru": 4, "stack_lstm_gru": 12, "avg_lstm_gru": 4, "blend_lstm_gru": 5, "malstm_fcn": 18,
    "mlp": 1, "bnn": 2.5, "rf": 3, "svm": 1.5, "gp": 3, "gp_reg": 9, "extra_trees": 1.2,
    "svr": 1.3, "lssvr": 0.7, "bart_tree": 0.9,
}
_SEL_COST = {"boruta": 60, "ga": 200, "lightgbm": 40, "pso": 230, "evolutionary": 130,
             "rf_importance": 8, "xgb_importance": 2}


# ======================================================================================
# settings
# ======================================================================================

@dataclass
class Settings:
    run_id: str
    results_dir: str
    protocols: list[str]
    quick: bool = False
    jobs: int = 14
    n_iter_classical: int = 12
    n_iter_dl: int = 6
    max_epochs: int | None = None          # global cap on every model's max_epochs
    patience: int | None = None            # global cap on early-stopping patience
    seeds: list[int] = field(default_factory=lambda: list(config.SEEDS))
    windows: list[int] = field(default_factory=lambda: list(config.WINDOWS))
    lit_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    fs_lit_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    datasets: list[str] = field(default_factory=lambda: list(config.PAPER_DATASETS))
    fs_lit: list[str] = field(default_factory=lambda: list(fsel.LIT_METHODS))
    offsets: list[int] = field(default_factory=lambda: list(config.OFFSETS))
    wf_folds: int = 5
    wf_frac: float = 0.5
    wf_top: int = 10
    models: list[str] | None = None        # restrict the model universe (None = all)
    slice_n: int | None = None             # use only the last N markets of each offset
    retry_errors: bool = True
    update_latest: bool = True
    boot_n: int = BOOT_N
    fs_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    cache_dir: str | None = None

    @property
    def run_dir(self) -> Path:
        return Path(self.results_dir) / self.run_id


_QUICK_FS_KWARGS: dict[str, dict[str, Any]] = {
    "boruta": {"max_iter": 20, "n_estimators": 100},
    "ga": {"population": 8, "generations": 4, "n_estimators": 30},
    "lightgbm": {"rule": "top_n", "n_features": 15},
    "pso": {"swarm": 6, "iterations": 4, "n_estimators": 30},
    "evolutionary": {"mu": 3, "lam": 6, "generations": 4, "n_estimators": 30},
    "rf_importance": {"n_estimators": 100},
}


def build_settings(args: argparse.Namespace) -> Settings:
    quick = bool(args.quick)
    run_id = args.run_id or ("quick" if quick else time.strftime("%Y%m%d-%H%M%S", time.gmtime()))
    protocols = ["paper", "offsets", "walkforward"] if args.protocol == "all" else [args.protocol]
    S = Settings(run_id=run_id, results_dir=str(args.results_dir or config.RESULTS_DIR),
                 protocols=protocols, quick=quick, jobs=int(args.jobs))
    if quick:
        S.n_iter_classical = S.n_iter_dl = 2
        S.max_epochs, S.patience = 5, 3
        S.seeds, S.windows = [0, 1, 2], [3, 7, 14]
        S.lit_seeds = S.fs_lit_seeds = [0]
        S.wf_top = 3
        S.boot_n = 500
        S.fs_kwargs = {k: dict(v) for k, v in _QUICK_FS_KWARGS.items()}
    if args.n_iter_classical is not None:
        S.n_iter_classical = int(args.n_iter_classical)
    if args.n_iter_dl is not None:
        S.n_iter_dl = int(args.n_iter_dl)
    if args.max_epochs is not None:
        S.max_epochs = int(args.max_epochs)
    if args.models:
        S.models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.fs:
        allowed = {f.strip() for f in args.fs.split(",") if f.strip()}
        S.datasets = [d for d in S.datasets if d in allowed]
        S.fs_lit = [d for d in S.fs_lit if d in allowed]
    if args.offsets:
        S.offsets = [int(o) for o in args.offsets.split(",")]
    if args.seeds:
        S.seeds = [int(s) for s in args.seeds.split(",")]
    if args.windows:
        S.windows = [int(w) for w in args.windows.split(",")]
    if args.wf_top is not None:
        S.wf_top = int(args.wf_top)
    S.slice_n = args.slice
    S.retry_errors = not args.no_retry_errors
    S.update_latest = not args.no_latest
    if config.DEFAULT_WINDOW not in S.windows:
        S.windows = sorted(set(S.windows) | {config.DEFAULT_WINDOW})
    if 0 not in S.seeds:
        S.seeds = [0] + S.seeds
    if config.PRIMARY_OFFSET not in S.offsets:
        S.offsets = [config.PRIMARY_OFFSET] + S.offsets
    return S


# ======================================================================================
# model metadata, keys, candidates
# ======================================================================================

_REG_CACHE: dict[str, Any] = {}


def _registry() -> dict[str, Any]:
    if not _REG_CACHE:
        from .models import registry
        _REG_CACHE.update(registry.all_models())
    return _REG_CACHE


def model_info(name: str) -> dict[str, Any]:
    cls = _registry()[name]
    is_dl = cls.family == "lit_dl" or name in ("cnn_lstm", "lstnet", "tcn")
    return {
        "name": name, "family": cls.family, "kind": cls.kind, "stochastic": bool(cls.stochastic),
        "label": cls.label, "space": cls.search_space(), "defaults": cls.default_params(),
        "is_dl": is_dl, "uses_valid": is_dl or name in VALID_USERS_EXTRA,
    }


def _models_of(family: str, S: Settings) -> list[str]:
    out = [k for k, c in _registry().items() if c.family == family]
    return [m for m in out if S.models is None or m in S.models]


def _allowed(model: str, S: Settings) -> bool:
    return model in _registry() and (S.models is None or model in S.models)


def run_key(protocol: str, study: str, model: str, fs: str, window: int, seed: int,
            offset: int, fold: int | str) -> str:
    return f"{protocol}|{study}|{model}|{fs}|w{window}|s{seed}|o{offset}|f{fold}"


def cand_key(model: str, fs: str, idx: int, fold: int = 0) -> str:
    """Search-candidate run key; fold 0 = the paper split, fold k = walk-forward fold k's own search."""
    prot = "paper" if fold == 0 else "walkforward"
    return f"{prot}|search|{model}|{fs}|w{config.DEFAULT_WINDOW}|c{idx}|o0|f{fold}"


def sel_key(offset: int, fold: int, fs: str) -> str:
    return f"sel|o{offset}|f{fold}|{fs}"


def grp_key(model: str, fs: str, fold: int = 0) -> str:
    return f"grp|{model}|{fs}" if fold == 0 else f"grp|{model}|{fs}|f{fold}"


def candidates(model: str, fs: str, n_iter: int) -> list[dict[str, Any]]:
    """Deterministic random-search candidates (overrides of the defaults) for (model, dataset).

    Candidate 0 is ``{}`` (the model's defaults: the paper's / cited architecture); the others
    draw each hyperparameter uniformly by index from ``search_space()`` (values may be tuples),
    without duplicates. Seeded by a stable hash of ``model|fs`` so a resumed run regenerates
    the same list.
    """
    space = _registry()[model].search_space()
    out: list[dict[str, Any]] = [{}]
    if not space or n_iter <= 1:
        return out
    rng = np.random.default_rng(zlib.crc32(f"{model}|{fs}".encode()))
    seen = {json.dumps({}, sort_keys=True)}
    keys = sorted(space)
    for _ in range(50 * n_iter):
        if len(out) >= n_iter:
            break
        c = {k: space[k][int(rng.integers(len(space[k])))] for k in keys}
        sig = json.dumps(c, sort_keys=True, default=str)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(c)
    return out


def apply_caps(model: str, params: dict[str, Any], S: Settings, search: bool) -> dict[str, Any]:
    """Overrides + caps: DL ``max_epochs`` <= 100 during search; global quick caps."""
    defaults = _registry()[model].default_params()
    p = dict(params)
    if "max_epochs" in defaults:
        cur = int(p.get("max_epochs", defaults["max_epochs"]))
        if search:
            cur = min(cur, SEARCH_EPOCH_CAP)
        if S.max_epochs is not None:
            cur = min(cur, S.max_epochs)
        p["max_epochs"] = cur
    if "patience" in defaults and S.patience is not None:
        p["patience"] = min(int(p.get("patience", defaults["patience"])), S.patience)
    return p


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _clean_json(o: Any) -> Any:
    """Replace NaN/inf by None recursively (strict JSON)."""
    if o is None or o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean_json(v) for v in o.tolist()]
    return o


def _dumps(o: Any, **kw: Any) -> str:
    return json.dumps(_clean_json(o), default=_jsonable, allow_nan=False, **kw)


# ======================================================================================
# data access (main process and workers)
# ======================================================================================

def fold_split(n: int, fold: int, wf_folds: int = 5, wf_frac: float = 0.5) -> pipeline.ChronoSplit:
    """Positional split for ``fold``: 0 = paper 80/20; k = 1..wf_folds = walk-forward block k.

    Walk-forward: the last ``floor(wf_frac * n)`` rows are cut into ``wf_folds`` consecutive
    blocks; fold k tests on block k and trains on every earlier row (expanding window), the
    last ``VALID_FRAC_OF_TRAIN`` of them held out as ``valid``.
    """
    if fold == 0:
        return pipeline.chronological_split(n)
    if not 1 <= fold <= wf_folds:
        raise ValueError(f"fold must be 0..{wf_folds}")
    n_wf = int(math.floor(n * wf_frac))
    blocks = np.array_split(np.arange(n - n_wf, n), wf_folds)
    test = blocks[fold - 1]
    start = int(test[0])
    n_valid = int(round(config.VALID_FRAC_OF_TRAIN * start))
    idx = np.arange(start)
    return pipeline.ChronoSplit(idx[: start - n_valid], idx[start - n_valid:], test)


class DataStore:
    """Datasets, splits and fitted preprocessors, cached per process."""

    def __init__(self, S: Settings) -> None:
        self.S = S
        self.cache = Path(S.cache_dir) if S.cache_dir else None
        self._df: dict[int, pd.DataFrame] = {}
        self._ph: dict[int, np.ndarray] = {}
        self._prep: dict[tuple[int, int, str], pipeline.Preprocessor] = {}
        self._splits: dict[tuple, tuple] = {}

    # -- tables
    def df(self, offset: int) -> pd.DataFrame:
        if offset not in self._df:
            df = pipeline.load_dataset(offset, cache=self.cache)
            if self.S.slice_n:
                df = df.iloc[-int(self.S.slice_n):]
            self._df[offset] = df
        return self._df[offset]

    def cols(self, offset: int) -> list[str]:
        return pipeline.feature_columns(self.df(offset), exclude=EXCLUDE_FEATURES)

    def split(self, offset: int, fold: int) -> pipeline.ChronoSplit:
        return fold_split(len(self.df(offset)), fold, self.S.wf_folds, self.S.wf_frac)

    def price_hist_path(self, offset: int) -> Path:
        return self.S.run_dir / "cache" / f"price_hist_o{offset}.npy"

    def ensure_price_hist(self, offset: int) -> None:
        """Main process: compute BTC price histories once and share them with workers."""
        path = self.price_hist_path(offset)
        ids = self.df(offset).index.to_numpy(np.int64)
        idp = path.with_suffix(".ids.npy")
        if path.exists() and idp.exists() and np.array_equal(np.load(idp), ids):
            return
        from . import features
        P = features.price_history(ids, offset=offset, cache=self.cache)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path.with_suffix(".tmp.npy"), P)
        os.replace(path.with_suffix(".tmp.npy"), path)
        np.save(idp, ids)

    def price_hist(self, offset: int) -> np.ndarray:
        if offset not in self._ph:
            path = self.price_hist_path(offset)
            if path.exists():
                self._ph[offset] = np.load(path)
            else:
                from . import features
                self._ph[offset] = features.price_history(self.df(offset).index.to_numpy(np.int64),
                                                          offset=offset, cache=self.cache)
        return self._ph[offset]

    # -- preprocessors
    def prep_path(self, offset: int, fold: int, fs: str) -> Path:
        return self.S.run_dir / "prep" / f"o{offset}_f{fold}_{fs}.pkl"

    def prep(self, offset: int, fold: int, fs: str) -> pipeline.Preprocessor:
        k = (offset, fold, fs)
        if k not in self._prep:
            if len(self._prep) > 24:
                self._prep.clear()
            with open(self.prep_path(offset, fold, fs), "rb") as fh:
                self._prep[k] = pickle.load(fh)
        return self._prep[k]

    def splits(self, offset: int, fold: int, fs: str, window: int) -> tuple:
        k = (offset, fold, fs, window)
        if k not in self._splits:
            if len(self._splits) >= 6:
                self._splits.pop(next(iter(self._splits)))
            df = self.df(offset)
            self._splits[k] = pipeline.make_splits(
                df, self.cols(offset), window=window, split=self.split(offset, fold),
                prep=self.prep(offset, fold, fs), price_hist=self.price_hist(offset))
        return self._splits[k]


# ======================================================================================
# scoring
# ======================================================================================

def score_predictions(y: np.ndarray, p: np.ndarray, mkt: np.ndarray, boot_n: int = BOOT_N) -> dict[str, Any]:
    """Metrics of one prediction vector plus the per-run tests (binomial, McNemar, DM)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mkt = np.asarray(mkt, dtype=float)
    m = metrics.classification_metrics(y, p)
    out: dict[str, Any] = {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "auc", "mcc",
                                             "brier", "logloss")}
    out["n_test"] = int(m["n"])
    pred = (p >= 0.5).astype(float)
    lo, hi = metrics.block_bootstrap_ci(y, pred, block=BOOT_BLOCK, n=boot_n, seed=0)
    out.update(acc_ci_lo=lo, acc_ci_hi=hi, pred_up_rate=float(pred.mean()) if len(pred) else np.nan)
    ok = np.isfinite(mkt)
    mpred = np.where(ok, (mkt >= 0.5).astype(float), np.nan)
    if ok.any():
        out["mkt_acc"] = float(np.mean(mpred[ok] == y[ok]))
        out["acc_minus_mkt"] = float(np.mean(pred[ok] == y[ok])) - out["mkt_acc"]
        dm = stats.brier_vs_market(y, p, mkt)
        out.update(brier_mkt=dm["brier_market"], brier_minus_mkt=dm["brier_model"] - dm["brier_market"],
                   p_brier_dm=dm["p_value"], p_mcnemar=stats.mcnemar(y, pred, mpred)["p_value"])
    else:
        out.update(mkt_acc=np.nan, acc_minus_mkt=np.nan, brier_mkt=np.nan, brier_minus_mkt=np.nan,
                   p_brier_dm=np.nan, p_mcnemar=np.nan)
    out["p_binom"] = stats.binomial_vs_half(int(np.sum(pred == y)), len(y))["p_value"]
    return out


def _check_proba(p: Any, n: int) -> np.ndarray:
    p = np.asarray(p, dtype=float).ravel()
    if p.shape != (n,):
        raise ValueError(f"predict_proba returned shape {p.shape}, expected ({n},)")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("predict_proba returned values outside [0, 1] or non-finite")
    return p


def _acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) >= 0.5) == np.asarray(y).astype(bool))) if len(y) else np.nan


# ======================================================================================
# worker
# ======================================================================================

_STORE: DataStore | None = None


def _init_worker(settings: dict[str, Any]) -> None:
    global _STORE
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:  # pragma: no cover
        pass
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # pragma: no cover
        pass
    logging.getLogger("lightgbm").setLevel(logging.ERROR)
    _STORE = DataStore(Settings(**settings))


def _store() -> DataStore:
    assert _STORE is not None, "worker not initialised"
    return _STORE


def _injected_failure(model: str) -> None:
    bad = {m.strip() for m in os.environ.get("POLYLAB_FAIL_MODELS", "").split(",") if m.strip()}
    if model in bad:
        raise RuntimeError(f"injected failure for {model} (POLYLAB_FAIL_MODELS)")


def execute(job: dict[str, Any]) -> dict[str, Any]:
    """Run one job in a worker; never raises (errors are returned)."""
    t0 = time.perf_counter()
    try:
        if job["kind"] == "sel":
            res = _run_sel(job)
        elif job["kind"] == "cand":
            res = _run_cand(job)
        elif job["kind"] == "fit":
            res = _run_fit(job)
        else:
            raise ValueError(f"unknown job kind {job['kind']}")
        res.setdefault("error", None)
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        tb = traceback.format_exc()
        res = {"error": f"{type(exc).__name__}: {exc}\n{tb[-3500:]}"}
        if job["kind"] in ("cand", "fit"):
            res["rows"] = [_error_row(job, res["error"], k) for k in _job_keys(job)]
            res["preds"] = None
    res["key"] = job["key"]
    res["kind"] = job["kind"]
    res["seconds"] = time.perf_counter() - t0
    res["pid"] = os.getpid()
    return res


def _job_keys(job: dict[str, Any]) -> list[str]:
    if job["kind"] == "fit":
        return [job["key"]] + [c["key"] for c in job.get("copies", [])]
    return [job["key"]]


def _row_base(job: dict[str, Any], key: str | None = None) -> dict[str, Any]:
    info = job["minfo"]
    row = {c: None for c in RUN_COLUMNS}
    row.update(run_key=key or job["key"], protocol=job["protocol"], study=job["study"],
               model=job["model"], family=info["family"], fs=job["fs"], window=job["window"],
               seed=job["seed"], offset_s=job["offset"], fold=job["fold"], label=info["label"],
               kind=info["kind"], stochastic=info["stochastic"], uses_valid=info["uses_valid"],
               search_group=job.get("group"), search_cv_acc=job.get("group_cv_acc"),
               params=_dumps(job.get("params", {}), sort_keys=True),
               finished_utc=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"))
    if key and key != job["key"]:
        for c in job.get("copies", []):
            if c["key"] == key:
                row.update(study=c["study"], window=c["window"], seed=c["seed"], copied_from=job["key"])
    return row


def _error_row(job: dict[str, Any], err: str, key: str | None = None) -> dict[str, Any]:
    row = _row_base(job, key)
    row["error"] = err
    return row


def _run_sel(job: dict[str, Any]) -> dict[str, Any]:
    st = _store()
    off, fold, fs = job["offset"], job["fold"], job["fs"]
    df = st.df(off)
    sp = st.split(off, fold)
    cols = st.cols(off)
    t = time.perf_counter()
    prep = pipeline.fit_preprocessor(df.iloc[sp.train], cols, fs, seed=0, n_jobs=1,
                                     fs_kwargs=st.S.fs_kwargs.get(fs) or None)
    secs = time.perf_counter() - t
    path = st.prep_path(off, fold, fs)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = prep.selection.to_frame()
    frame.insert(0, "fold", fold)
    frame.insert(0, "offset_s", off)
    frame.insert(0, "fs", fs)
    frame["is_transform"] = bool(prep.selection.is_transform)
    frame["n_output"] = int(prep.selection.n_selected)
    sel_info = {k: v for k, v in prep.selection.info.items()
                if isinstance(v, (int, float, str, bool, type(None))) or k in ("fallback_added",)}
    info = {"fs": fs, "offset_s": off, "fold": fold, "n_input": len(cols),
            "n_selected": int(prep.selection.n_selected), "n_train_rows": int(len(sp.train)),
            "seconds": secs, "is_transform": bool(prep.selection.is_transform),
            "selected": list(prep.selection.selected) if not prep.selection.is_transform
            else list(prep.output_names), "info": sel_info,
            "fs_kwargs": st.S.fs_kwargs.get(fs) or {}}
    frame.to_parquet(path.with_suffix(".features.parquet"), index=False)
    path.with_suffix(".json").write_text(_dumps(info, indent=1))
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(prep, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return {"info": info}


def _make_model(job: dict[str, Any]):
    from .models.base import set_seed
    cls = _registry()[job["model"]]
    _injected_failure(job["model"])
    set_seed(int(job["seed"]))
    return cls(**job["params"])


def _run_cand(job: dict[str, Any]) -> dict[str, Any]:
    """One random-search candidate: TimeSeriesSplit CV on the training rows only."""
    from sklearn.model_selection import TimeSeriesSplit
    st = _store()
    tr, _va, _te = st.splits(job["offset"], job["fold"], job["fs"], job["window"])
    ys, ps, ms, tr_accs, n_fit = [], [], [], [], 0
    t = time.perf_counter()
    model = None
    for a, b in TimeSeriesSplit(n_splits=CV_SPLITS).split(np.arange(len(tr))):
        ftr, fte = tr.subset(a), tr.subset(b)
        model = _make_model(job)
        model.fit(ftr, None, int(job["seed"]))
        p = _check_proba(model.predict_proba(fte), len(fte))
        tr_accs.append(_acc(ftr.y, _check_proba(model.predict_proba(ftr), len(ftr))))
        ys.append(fte.y)
        ps.append(p)
        ms.append(fte.mkt_p_up)
        n_fit += len(ftr)
    secs = time.perf_counter() - t
    y, p, mk = np.concatenate(ys), np.concatenate(ps), np.concatenate(ms)
    row = _row_base(job)
    row.update(score_predictions(y, p, mk, boot_n=st.S.boot_n))
    row.update(n_features=tr.n_features, train_acc=float(np.mean(tr_accs)), fit_seconds=secs,
               n_train=n_fit // CV_SPLITS, n_valid=0,
               params=_dumps(model.params if model is not None else job["params"], sort_keys=True),
               train_info=_dumps({"cv_splits": CV_SPLITS, "fold_acc": [_acc(a, b) for a, b in zip(ys, ps)],
                                  "override": job["override"], "cand_idx": job["cand_idx"]}))
    return {"rows": [row], "preds": None}


def _run_fit(job: dict[str, Any]) -> dict[str, Any]:
    from .models.base import Split  # noqa: F401  (import check)
    st = _store()
    tr, va, te = st.splits(job["offset"], job["fold"], job["fs"], job["window"])
    info = job["minfo"]
    model = _make_model(job)
    if info["uses_valid"]:
        ftr, fva = tr, (va if len(va) else None)
    else:
        ftr, fva = (pipeline.concat_splits(tr, va) if len(va) else tr), None
    t = time.perf_counter()
    model.fit(ftr, fva, int(job["seed"]))
    secs = time.perf_counter() - t
    p = _check_proba(model.predict_proba(te), len(te))
    p_tr = _check_proba(model.predict_proba(ftr), len(ftr))
    valid_acc = _acc(va.y, _check_proba(model.predict_proba(va), len(va))) if fva is not None else np.nan
    try:
        tinfo = {k: v for k, v in model.train_info().items() if k not in ("train_loss", "valid_loss")}
    except Exception:  # pragma: no cover
        tinfo = {}
    base = _row_base(job)
    base.update(score_predictions(te.y, p, te.mkt_p_up, boot_n=st.S.boot_n))
    base.update(n_features=te.n_features, train_acc=_acc(ftr.y, p_tr), valid_acc=valid_acc,
                fit_seconds=secs, n_train=len(ftr), n_valid=len(fva) if fva is not None else 0,
                params=_dumps(model.params, sort_keys=True), train_info=_dumps(tinfo),
                test_first_id=int(te.ids[0]), test_last_id=int(te.ids[-1]))
    rows = [base]
    for c in job.get("copies", []):
        r = dict(base)
        r.update(run_key=c["key"], study=c["study"], window=c["window"], seed=c["seed"],
                 copied_from=job["key"])
        rows.append(r)
    pred = pd.DataFrame({
        "market_id": te.ids.astype(np.int64), "t0_ms": np.asarray(te.extra["t0_ms"], dtype=np.int64),
        "offset_s": np.int64(te.offset_s), "y": te.y.astype(np.int64), "p_up": p,
        "mkt_p_up": te.mkt_p_up.astype(float),
        "up_bid": np.asarray(te.extra.get("up_bid", np.full(len(te), np.nan)), dtype=float),
        "up_ask": np.asarray(te.extra.get("up_ask", np.full(len(te), np.nan)), dtype=float),
    })
    preds = pd.concat([pred.assign(run_key=r["run_key"]) for r in rows], ignore_index=True)[PRED_COLUMNS]
    return {"rows": rows, "preds": preds}


# ======================================================================================
# result store (incremental parquet parts, consolidation)
# ======================================================================================

def normalize_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Stable column order and dtypes for runs tables (parts may disagree on all-null columns)."""
    df = df.copy()
    for c in RUN_COLUMNS:
        if c not in df.columns:
            df[c] = None
    extra = [c for c in df.columns if c not in RUN_COLUMNS]
    df = df[RUN_COLUMNS + extra]
    for c in df.columns:
        if c in _STR_COLS:
            df[c] = df[c].astype(object).where(df[c].notna(), None)
        elif c in _INT_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        elif c in _BOOL_COLS:
            df[c] = df[c].astype("boolean")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.reset_index(drop=True)


class ResultStore:
    def __init__(self, run_dir: Path, flush_every: int = 25, flush_seconds: float = 60.0) -> None:
        self.dir = run_dir
        self.parts = run_dir / "parts"
        self.parts.mkdir(parents=True, exist_ok=True)
        self.flush_every, self.flush_seconds = flush_every, flush_seconds
        self.rows: dict[str, dict[str, Any]] = {}
        self._buf_rows: list[dict[str, Any]] = []
        self._buf_preds: list[pd.DataFrame] = []
        self._last_flush = time.time()
        frames = []
        if (run_dir / "runs.parquet").exists():
            frames.append(pd.read_parquet(run_dir / "runs.parquet"))
        frames += [pd.read_parquet(f) for f in sorted(self.parts.glob("runs-*.parquet"))]
        for fr in frames:
            for r in fr.to_dict("records"):
                self.rows[r["run_key"]] = {k: (None if _isnull(v) else v) for k, v in r.items()}

    def ok(self, key: str) -> bool:
        r = self.rows.get(key)
        return r is not None and not r.get("error")

    def present(self, key: str) -> bool:
        return key in self.rows

    def add(self, rows: Sequence[dict[str, Any]], preds: pd.DataFrame | None) -> None:
        for r in rows:
            self.rows[r["run_key"]] = r
            self._buf_rows.append(r)
        if preds is not None and len(preds):
            self._buf_preds.append(preds)
        if len(self._buf_rows) >= self.flush_every or time.time() - self._last_flush > self.flush_seconds:
            self.flush()

    def flush(self) -> None:
        stamp = f"{time.time_ns()}"
        if self._buf_rows:
            df = normalize_runs(pd.DataFrame(self._buf_rows))
            _atomic_parquet(df, self.parts / f"runs-{stamp}.parquet")
        if self._buf_preds:
            _atomic_parquet(pd.concat(self._buf_preds, ignore_index=True), self.parts / f"preds-{stamp}.parquet")
        self._buf_rows, self._buf_preds = [], []
        self._last_flush = time.time()

    def runs_frame(self) -> pd.DataFrame:
        if not self.rows:
            return normalize_runs(pd.DataFrame(columns=RUN_COLUMNS))
        return normalize_runs(pd.DataFrame(list(self.rows.values())))

    def consolidate(self, runs: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Write runs.parquet / predictions.parquet / features.parquet and drop the parts."""
        self.flush()
        runs = self.runs_frame() if runs is None else normalize_runs(runs)
        runs = runs.drop_duplicates("run_key", keep="last").reset_index(drop=True)
        pfiles = ([self.dir / "predictions.parquet"] if (self.dir / "predictions.parquet").exists() else [])
        pfiles += sorted(self.parts.glob("preds-*.parquet"))
        if pfiles:
            preds = pd.concat([pd.read_parquet(f) for f in pfiles], ignore_index=True)
            good = set(runs.loc[runs["error"].isna(), "run_key"])
            preds = preds[preds["run_key"].isin(good)]
            preds = preds.drop_duplicates(["run_key", "market_id"], keep="last")
            preds = preds.sort_values(["run_key", "t0_ms"], kind="mergesort").reset_index(drop=True)
        else:
            preds = pd.DataFrame(columns=PRED_COLUMNS)
        preds = preds[PRED_COLUMNS]
        feats = [pd.read_parquet(f) for f in sorted((self.dir / "prep").glob("*.features.parquet"))]
        feats_df = (pd.concat(feats, ignore_index=True) if feats else pd.DataFrame(columns=FEATURE_COLUMNS))
        _atomic_parquet(runs, self.dir / "runs.parquet")
        _atomic_parquet(preds, self.dir / "predictions.parquet")
        _atomic_parquet(feats_df[FEATURE_COLUMNS], self.dir / "features.parquet")
        for f in list(self.parts.glob("runs-*.parquet")) + list(self.parts.glob("preds-*.parquet")):
            f.unlink()
        self.rows = {r["run_key"]: {k: (None if _isnull(v) else v) for k, v in r.items()}
                     for r in runs.to_dict("records")}
        return runs, preds


def _isnull(v: Any) -> bool:
    try:
        return v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))
    except TypeError:  # pragma: no cover
        return False


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# ======================================================================================
# planning
# ======================================================================================

@dataclass
class Job:
    key: str
    kind: str                       # sel | cand | fit | group
    deps: set[str]
    cost: float
    spec: dict[str, Any]


class Planner:
    """Builds the job graph (deduplicated by key)."""

    def __init__(self, S: Settings) -> None:
        self.S = S
        self.jobs: dict[str, Job] = {}
        self.groups: dict[str, dict[str, Any]] = {}

    # -- nodes
    def sel(self, offset: int, fold: int, fs: str) -> str:
        k = sel_key(offset, fold, fs)
        if k not in self.jobs:
            cost = _SEL_COST.get(fs, 0.5) * (0.15 if self.S.quick else 1.0)
            self.jobs[k] = Job(k, "sel", set(), cost, {"offset": offset, "fold": fold, "fs": fs})
        return k

    def group(self, model: str, fs: str, fold: int = 0) -> str | None:
        """Search group for (model, dataset) at offset 0 on ``fold``'s training rows (None if no
        search space). Fold 0 = the paper split; walk-forward fold k gets its own search on its own
        training rows, because fold 0's TimeSeriesSplit CV scores rows that are walk-forward test
        rows (folds 1-3), which would leak their labels into the hyperparameters."""
        info = model_info(model)
        if not info["space"]:
            return None
        g = grp_key(model, fs, fold)
        if g in self.jobs:
            return g
        n_iter = self.S.n_iter_dl if info["is_dl"] else self.S.n_iter_classical
        cands = candidates(model, fs, n_iter)
        s = self.sel(0, fold, fs)
        keys = []
        prot = "paper" if fold == 0 else "walkforward"
        for i, ov in enumerate(cands):
            k = cand_key(model, fs, i, fold)
            keys.append(k)
            spec = self._spec(prot, "search", model, fs, config.DEFAULT_WINDOW, 0, 0, fold)
            spec.update(override=ov, cand_idx=i, params=apply_caps(model, ov, self.S, search=True))
            self.jobs[k] = Job(k, "cand", {s}, 2.0 * self._cost(model, config.DEFAULT_WINDOW), spec)
        self.groups[g] = {"model": model, "fs": fs, "cands": cands, "keys": keys}
        self.jobs[g] = Job(g, "group", set(keys), 0.0, {"model": model, "fs": fs})
        return g

    def fit(self, protocol: str, study: str, model: str, fs: str, window: int, seed: int,
            offset: int, fold: int, group_fs: str | None, copies: Iterable[tuple[str, int, int]] = (),
            group_fold: int = 0) -> str:
        k = run_key(protocol, study, model, fs, window, seed, offset, fold)
        if k in self.jobs:
            return k
        deps = {self.sel(offset, fold, fs)}
        g = self.group(model, group_fs, group_fold) if group_fs is not None else None
        if g:
            deps.add(g)
        spec = self._spec(protocol, study, model, fs, window, seed, offset, fold)
        spec["group"] = g
        spec["copies"] = [{"key": run_key(protocol, cs, model, fs, cw, cseed, offset, fold),
                           "study": cs, "window": cw, "seed": cseed} for cs, cw, cseed in copies]
        self.jobs[k] = Job(k, "fit", deps, self._cost(model, window), spec)
        return k

    # -- helpers
    def _spec(self, protocol, study, model, fs, window, seed, offset, fold) -> dict[str, Any]:
        return {"protocol": protocol, "study": study, "model": model, "fs": fs, "window": int(window),
                "seed": int(seed), "offset": int(offset), "fold": int(fold), "minfo": _minfo_small(model)}

    def _cost(self, model: str, window: int) -> float:
        c = _MODEL_COST.get(model, 0.3)
        info = model_info(model)
        if info["kind"] == "seq":
            c *= (max(window, 1) / 7.0) ** 0.7
        if self.S.quick and info["is_dl"]:
            c *= 0.4
        return c

    def search_fs(self, model: str, fs: str) -> str | None:
        """Which search group's parameters a run of (model, dataset/FS) uses."""
        info = model_info(model)
        if not info["space"]:
            return None
        if info["family"] == "paper" and fs in self.S.datasets:
            return fs
        return "all" if "all" in self.S.datasets else (self.S.datasets[0] if self.S.datasets else "all")

    # -- protocols
    def plan_paper(self) -> None:
        S = self.S
        W = config.DEFAULT_WINDOW
        for m in [m for m in PAPER_MODELS if _allowed(m, S)]:
            info = model_info(m)
            for d in S.datasets:
                gfs = self.search_fs(m, d)
                if info["stochastic"]:
                    for s in S.seeds:
                        cp = [("window", W, 0)] if s == 0 and W in S.windows else []
                        self.fit("paper", "seed", m, d, W, s, 0, 0, gfs, copies=cp)
                else:
                    cp = [("seed", W, s) for s in S.seeds if s != 0]
                    if info["kind"] != "seq":
                        cp += [("window", w, 0) for w in S.windows]
                    elif W in S.windows:
                        cp += [("window", W, 0)]
                    self.fit("paper", "seed", m, d, W, 0, 0, 0, gfs, copies=cp)
                for w in S.windows:
                    if w == W or (info["kind"] != "seq" and not info["stochastic"]):
                        continue
                    self.fit("paper", "window", m, d, w, 0, 0, 0, gfs)
        for fam in ("lit_dl", "lit_ml"):
            for m in _models_of(fam, S):
                info = model_info(m)
                for d in S.datasets:
                    for s in (S.lit_seeds if info["stochastic"] else [0]):
                        self.fit("paper", "lit", m, d, W, s, 0, 0, self.search_fs(m, d))
        for m in _models_of("baseline", S):
            self.fit("paper", "baseline", m, "all", W, 0, 0, 0, None)
        for fsm in S.fs_lit:
            for m in [m for m in FS_LIT_MODELS if _allowed(m, S)]:
                info = model_info(m)
                for s in (S.fs_lit_seeds if info["stochastic"] else [0]):
                    self.fit("paper", "fs_lit", m, fsm, W, s, 0, 0, self.search_fs(m, "all"))

    def plan_offsets(self) -> None:
        S = self.S
        W = config.DEFAULT_WINDOW
        for off in S.offsets:
            for m in _models_of("baseline", S):
                self.fit("offsets", "offset", m, "all", W, 0, off, 0, None)
            if "all" in S.datasets or not S.datasets:
                for m in _models_of("lit_ml", S):
                    self.fit("offsets", "offset", m, "all", W, 0, off, 0, self.search_fs(m, "all"))
            for m in [m for m in PAPER_MODELS if _allowed(m, S)]:
                for d in [d for d in OFFSET_PAPER_FS if d in S.datasets]:
                    self.fit("offsets", "offset", m, d, W, 0, off, 0, self.search_fs(m, d))

    def plan_walkforward(self, configs: list[tuple[str, str]]) -> None:
        S = self.S
        W = config.DEFAULT_WINDOW
        todo = list(configs) + [(m, "all") for m in _models_of("baseline", S)]
        for fold in range(1, S.wf_folds + 1):
            for m, d in todo:
                self.fit("walkforward", "walkforward", m, d, W, 0, 0, fold, self.search_fs(m, d),
                         group_fold=fold)


def _minfo_small(model: str) -> dict[str, Any]:
    i = model_info(model)
    return {k: i[k] for k in ("family", "kind", "stochastic", "label", "is_dl", "uses_valid")}


def walkforward_configs(runs: pd.DataFrame, top: int) -> list[tuple[str, str]]:
    """Top (model, fs) non-baseline configs by mean paper-protocol test accuracy at W = 7."""
    r = runs[(runs["protocol"] == "paper") & runs["study"].isin(["seed", "lit", "fs_lit"])
             & (runs["window"] == config.DEFAULT_WINDOW) & (runs["family"] != "baseline")
             & runs["error"].isna() & runs["copied_from"].isna()]
    if r.empty:
        return []
    g = r.groupby(["model", "fs"])["accuracy"].agg(["mean", "max", "count"]).reset_index()
    g = g.sort_values(["mean", "max", "model", "fs"], ascending=[False, False, True, True])
    return [(row.model, row.fs) for row in g.head(top).itertuples()]


# ======================================================================================
# scheduler
# ======================================================================================

class Scheduler:
    def __init__(self, S: Settings, store: ResultStore, planner: Planner) -> None:
        self.S, self.store, self.planner = S, store, planner
        self.done: set[str] = set()
        self.failed: dict[str, str] = {}
        self.chosen: dict[str, dict[str, Any]] = {}
        self.sel_info: dict[str, dict[str, Any]] = {}
        self.n_submitted = 0
        self.n_finished = 0
        self.n_errors = 0
        self._executor: ProcessPoolExecutor | None = None
        self._attempts: dict[str, int] = defaultdict(int)

    # -- completion state from disk
    def _complete(self, job: Job) -> bool:
        if job.kind == "sel":
            sp = job.spec
            path = self.S.run_dir / "prep" / f"o{sp['offset']}_f{sp['fold']}_{sp['fs']}.pkl"
            if path.exists():
                js = path.with_suffix(".json")
                if js.exists():
                    self.sel_info[job.key] = json.loads(js.read_text())
                return True
            return False
        if job.kind == "group":
            return False
        keys = [job.key] + [c["key"] for c in job.spec.get("copies", [])]
        if self.S.retry_errors:
            return all(self.store.ok(k) for k in keys)
        return all(self.store.present(k) for k in keys)

    def _pool(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.S.jobs, mp_context=mp.get_context("spawn"),
                initializer=_init_worker, initargs=(asdict(self.S),), max_tasks_per_child=100)
        return self._executor

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    # -- group resolution
    def _resolve_group(self, g: str) -> None:
        info = self.planner.groups[g]
        best = None
        for i, k in enumerate(info["keys"]):
            r = self.store.rows.get(k)
            if not r or r.get("error") or r.get("accuracy") is None or not np.isfinite(r["accuracy"]):
                continue
            ll = r.get("logloss")
            ll = ll if ll is not None and np.isfinite(ll) else np.inf
            cand = (-float(r["accuracy"]), ll, i)
            if best is None or cand < best:
                best = cand
        if best is None:
            self.chosen[g] = {"idx": 0, "override": {}, "cv_acc": None, "note": "search failed: defaults"}
            LOG.warning("search group %s: no successful candidate, using defaults", g)
        else:
            i = best[2]
            self.chosen[g] = {"idx": i, "override": info["cands"][i], "cv_acc": -best[0], "cv_logloss": best[1]}

    def _payload(self, job: Job) -> dict[str, Any]:
        spec = dict(job.spec)
        spec["key"], spec["kind"] = job.key, job.kind
        if job.kind == "fit":
            g = spec.get("group")
            ov = self.chosen.get(g, {}).get("override", {}) if g else {}
            spec["params"] = apply_caps(spec["model"], ov, self.S, search=False)
            spec["group_cv_acc"] = self.chosen.get(g, {}).get("cv_acc") if g else None
        return spec

    # -- main loop
    def run(self, jobs: dict[str, Job], label: str) -> None:
        t_start = time.time()
        remaining: dict[str, set[str]] = {}
        dependents: dict[str, list[str]] = defaultdict(list)
        for k, j in jobs.items():
            if k in self.done:
                continue
            if self._complete(j):
                self.done.add(k)
                continue
            remaining[k] = set()
        for k in list(remaining):
            for d in jobs[k].deps:
                if d not in self.done:
                    if d not in jobs:
                        raise KeyError(f"job {k} depends on unknown {d}")
                    remaining[k].add(d)
                    dependents[d].append(k)
        n_total = sum(1 for k in remaining if jobs[k].kind != "group")
        cost_left = sum(jobs[k].cost for k in remaining)
        LOG.info("[%s] %d jobs to run (%d already complete), est. %.0f cpu-s", label, n_total,
                 len(jobs) - len(remaining), cost_left)
        ready: list[tuple[int, float, int, str]] = []
        seq = 0
        rank = {"group": 0, "sel": 1, "cand": 2, "fit": 3}

        def push(k: str) -> None:
            # unlockers first (groups resolve instantly, selections and search candidates gate
            # many fits), then longest-processing-time first within a kind
            nonlocal seq
            heapq.heappush(ready, (rank[jobs[k].kind], -jobs[k].cost, seq, k))
            seq += 1

        for k, deps in remaining.items():
            if not deps:
                push(k)
        outstanding: dict[Future, Job] = {}
        finished_here = 0
        last_log = time.time()

        def complete(k: str) -> None:
            self.done.add(k)
            remaining.pop(k, None)
            for dk in dependents.pop(k, []):
                if dk in remaining:
                    remaining[dk].discard(k)
                    if not remaining[dk]:
                        push(dk)

        while ready or outstanding:
            while ready and len(outstanding) < self.S.jobs + 2:
                *_, k = heapq.heappop(ready)
                job = jobs[k]
                if job.kind == "group":
                    self._resolve_group(k)
                    complete(k)
                    continue
                bad = [d for d in job.deps if d in self.failed]
                if bad:
                    msg = f"dependency failed: {bad[0]}: {self.failed[bad[0]][:500]}"
                    payload = self._payload(job)
                    if job.kind in ("cand", "fit"):
                        self.store.add([_error_row(payload, msg, kk) for kk in _job_keys(payload)], None)
                        self.n_errors += 1
                    else:
                        self.failed[k] = msg
                    complete(k)
                    finished_here += 1
                    continue
                try:
                    fut = self._pool().submit(execute, self._payload(job))
                except BrokenProcessPool:
                    self._restart_pool(outstanding, ready, push, jobs)
                    push(k)
                    continue
                outstanding[fut] = job
                self.n_submitted += 1
            if not outstanding:
                if remaining and not ready:
                    LOG.error("[%s] %d jobs blocked by unresolved deps", label, len(remaining))
                break
            done_set, _ = wait(list(outstanding), timeout=30, return_when=FIRST_COMPLETED)
            broken = False
            for fut in done_set:
                job = outstanding.pop(fut)
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    broken = True
                    self._attempts[job.key] += 1
                    if self._attempts[job.key] >= 2:
                        res = {"key": job.key, "kind": job.kind, "seconds": 0.0,
                               "error": "worker process died (BrokenProcessPool) twice"}
                        payload = self._payload(job)
                        if job.kind in ("cand", "fit"):
                            res["rows"] = [_error_row(payload, res["error"], kk) for kk in _job_keys(payload)]
                            res["preds"] = None
                    else:
                        push(job.key)
                        continue
                except Exception as exc:  # pragma: no cover - should not happen (execute catches)
                    res = {"key": job.key, "kind": job.kind, "seconds": 0.0, "error": repr(exc)}
                self._handle(job, res)
                complete(job.key)
                finished_here += 1
                cost_left -= job.cost
            if broken:
                self._restart_pool(outstanding, ready, push, jobs)
            if time.time() - last_log > 30:
                last_log = time.time()
                el = time.time() - t_start
                LOG.info("[%s] progress %d/%d finished, %d running, %d errors, elapsed %.0fs, "
                         "est. remaining cpu-s %.0f (~%.0fs wall)", label, finished_here, n_total,
                         len(outstanding), self.n_errors, el, max(cost_left, 0),
                         max(cost_left, 0) / max(1, self.S.jobs))
        self.store.flush()
        LOG.info("[%s] finished %d jobs in %.0fs (%d errors so far)", label, finished_here,
                 time.time() - t_start, self.n_errors)

    def _restart_pool(self, outstanding, ready, push, jobs) -> None:
        LOG.error("process pool broke; restarting and resubmitting %d in-flight jobs", len(outstanding))
        for fut, job in list(outstanding.items()):
            self._attempts[job.key] += 1
            push(job.key)
        outstanding.clear()
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:  # pragma: no cover
            pass
        self._executor = None

    def _handle(self, job: Job, res: dict[str, Any]) -> None:
        self.n_finished += 1
        err = res.get("error")
        if job.kind == "sel":
            if err:
                self.failed[job.key] = err
                self.n_errors += 1
                LOG.error("selection %s failed: %s", job.key, err.splitlines()[0])
            else:
                self.sel_info[job.key] = res["info"]
                LOG.info("selection %s: %d of %d features in %.1fs", job.key, res["info"]["n_selected"],
                         res["info"]["n_input"], res["info"]["seconds"])
            return
        rows = res.get("rows") or []
        self.store.add(rows, res.get("preds"))
        if err:
            self.n_errors += 1
            LOG.error("run %s failed: %s", job.key, err.splitlines()[0])
        elif rows:
            r = rows[0]
            LOG.info("done %s acc=%.4f auc=%s up=%.2f fit=%.1fs", job.key, r["accuracy"],
                     f"{r['auc']:.3f}" if r.get("auc") is not None and np.isfinite(r["auc"]) else "nan",
                     r.get("pred_up_rate") or float("nan"), r.get("fit_seconds") or 0.0)


# ======================================================================================
# derived rows and statistics
# ======================================================================================

def pooled_walkforward(runs: pd.DataFrame, preds: pd.DataFrame, S: Settings,
                       folds: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """One row per walk-forward config scoring the concatenated predictions of all folds
    (or of ``folds`` only)."""
    wf = runs[(runs["protocol"] == "walkforward") & (runs["study"] == "walkforward") & (runs["fold"] >= 1)]
    if folds is not None:
        wf = wf[wf["fold"].isin(list(folds))]
    need = S.wf_folds if folds is None else len(list(folds))
    out = []
    for (m, d), g in wf.groupby(["model", "fs"]):
        if len(g) < need or g["error"].notna().any():
            continue
        pr = preds[preds["run_key"].isin(g["run_key"])].sort_values("t0_ms", kind="mergesort")
        if pr.empty:
            continue
        first = g.iloc[0].to_dict()
        row = {c: first.get(c) for c in RUN_COLUMNS}
        row.update(score_predictions(pr["y"].to_numpy(), pr["p_up"].to_numpy(), pr["mkt_p_up"].to_numpy(),
                                     boot_n=S.boot_n))
        row.update(run_key=run_key("walkforward", "walkforward", m, d, config.DEFAULT_WINDOW, 0, 0, "pooled"),
                   fold=-1, derived="pooled", train_acc=float(g["train_acc"].mean()),
                   valid_acc=float(g["valid_acc"].mean()), fit_seconds=float(g["fit_seconds"].sum()),
                   n_train=int(g["n_train"].max()), n_valid=None, n_features=None, copied_from=None,
                   test_first_id=int(pr["market_id"].iloc[0]), test_last_id=int(pr["market_id"].iloc[-1]),
                   train_info=_dumps({"folds": sorted(int(f) for f in g["fold"]),
                                      "fold_accuracy": dict(zip(g["fold"].astype(int).astype(str), g["accuracy"]))}),
                   finished_utc=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), error=None)
        out.append(row)
    return out


def untouched_folds(n: int, S: Settings) -> list[int]:
    """Walk-forward folds whose whole test block precedes the paper (fold 0) test set.

    The walk-forward configs are ranked on the paper test set, which coincides with the last
    folds' test blocks; only these earlier folds score rows that no tuning or selection step saw.
    """
    t0 = int(fold_split(n, 0).test[0])
    return [k for k in range(1, S.wf_folds + 1)
            if int(fold_split(n, k, S.wf_folds, S.wf_frac).test[-1]) < t0]


def pooled_untouched_stats(rows: list[dict[str, Any]], folds: list[int]) -> dict[str, Any]:
    """stats.json block for the walk-forward configs pooled over the untouched folds only."""
    cols = ["model", "fs", "accuracy", "acc_ci_lo", "acc_ci_hi", "auc", "brier", "brier_mkt", "mkt_acc",
            "acc_minus_mkt", "pred_up_rate", "p_binom", "p_mcnemar", "p_brier_dm", "n_test"]
    df = pd.DataFrame(rows)
    if df.empty:
        return {"folds": folds, "rows": []}
    df = df[cols].copy()
    for c in ("p_binom", "p_mcnemar", "p_brier_dm"):
        df[f"{c}_holm"] = stats.holm(df[c].to_numpy(float))
    df = df.sort_values("accuracy", ascending=False)
    return {"folds": folds,
            "note": "walk-forward configs pooled over the folds whose test rows precede the paper test set "
                    "(the configs were ranked on the paper test set = the later folds, and every fold tunes "
                    "its own hyperparameters on its own training rows), so no tuning or selection step saw "
                    "these labels; Holm over the rows of this table",
            "rows": df.to_dict("records")}


def _cfg_label(model: str, fs: str) -> str:
    lab = {"boruta": "Boruta", "ga": "GA", "lightgbm": "LightGBM", "all": "AllData",
           "univariate": "Univariate"}.get(fs, fs)
    try:
        ml = _registry()[model].label
    except KeyError:
        ml = model
    return f"{lab} + {ml}"


def _primary(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[(runs["study"] != "search") & runs["error"].isna() & runs["copied_from"].isna()
                & runs["derived"].isna()]


def add_holm(runs: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjust the per-run p-values over all primary runs (copies inherit their source's)."""
    runs = runs.copy()
    prim = _primary(runs)
    for c in ("p_binom", "p_mcnemar", "p_brier_dm"):
        adj = pd.Series(stats.holm(prim[c].to_numpy(float)), index=prim["run_key"].to_numpy())
        hc = f"{c}_holm"
        runs[hc] = runs["run_key"].map(adj)
        src = runs["copied_from"].map(adj)
        runs[hc] = runs[hc].fillna(src)
        # derived (pooled) rows: own family of their own
        der = runs["derived"].notna() & runs["error"].isna()
        if der.any():
            runs.loc[der, hc] = stats.holm(runs.loc[der, c].to_numpy(float))
    return runs


def _verdict(prim: pd.DataFrame) -> dict[str, Any]:
    nb = prim[prim["family"] != "baseline"]
    n = len(nb)
    cnt = lambda m: int(m.sum())  # noqa: E731
    best = nb.sort_values("accuracy", ascending=False).head(1)
    mk = prim[prim["model"] == "market"]
    return {
        "n_runs": int(len(prim)), "n_non_baseline": int(n),
        "market_accuracy": float(mk["accuracy"].mean()) if len(mk) else None,
        "best_run": best["run_key"].iloc[0] if len(best) else None,
        "best_accuracy": float(best["accuracy"].iloc[0]) if len(best) else None,
        "median_accuracy": float(nb["accuracy"].median()) if n else None,
        "beat_coin_raw_p05": cnt((nb["accuracy"] > 0.5) & (nb["p_binom"] < 0.05)),
        "beat_coin_holm": cnt((nb["accuracy"] > 0.5) & (nb["p_binom_holm"] < 0.05)),
        "beat_market_acc_raw_p05": cnt((nb["acc_minus_mkt"] > 0) & (nb["p_mcnemar"] < 0.05)),
        "beat_market_acc_holm": cnt((nb["acc_minus_mkt"] > 0) & (nb["p_mcnemar_holm"] < 0.05)),
        "worse_than_market_acc_holm": cnt((nb["acc_minus_mkt"] < 0) & (nb["p_mcnemar_holm"] < 0.05)),
        "beat_market_brier_raw_p05": cnt((nb["brier_minus_mkt"] < 0) & (nb["p_brier_dm"] < 0.05)),
        "beat_market_brier_holm": cnt((nb["brier_minus_mkt"] < 0) & (nb["p_brier_dm_holm"] < 0.05)),
        "worse_than_market_brier_holm": cnt((nb["brier_minus_mkt"] > 0) & (nb["p_brier_dm_holm"] < 0.05)),
        "expected_false_positives_at_p05": 0.05 * n,
        "share_above_market_acc": float((nb["acc_minus_mkt"] > 0).mean()) if n else None,
    }


def compute_stats(runs: pd.DataFrame, S: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {"alpha": 0.05, "notes": []}
    ok = runs[runs["error"].isna()]
    W = config.DEFAULT_WINDOW
    # ---------------- paper Tables 2-5 (offset 0, fold 0, paper models x datasets)
    pp = ok[(ok["protocol"] == "paper") & ok["model"].isin(PAPER_MODELS) & ok["study"].isin(["seed", "window"])]
    scores: dict[str, dict[str, float]] = {}
    table2 = []
    for (m, d), g in pp.groupby(["model", "fs"]):
        seed = g[(g["study"] == "seed") & (g["window"] == W)].set_index("seed")["accuracy"]
        win = g[(g["study"] == "window") & (g["seed"] == 0)].set_index("window")["accuracy"]
        lab = _cfg_label(m, d)
        keyed = {f"seed={int(s)}": float(a) for s, a in seed.items()}
        keyed.update({f"win={int(w)}": float(a) for w, a in win.items() if int(w) != W})
        scores[lab] = keyed
        allacc = pd.concat([seed, win])
        table2.append({
            "label": lab, "model": m, "fs": d,
            "seed_mean": float(seed.mean()) if len(seed) else None,
            "seed_sd": float(seed.std(ddof=1)) if len(seed) > 1 else 0.0 if len(seed) else None,
            "window_mean": float(win.mean()) if len(win) else None,
            "window_sd": float(win.std(ddof=1)) if len(win) > 1 else 0.0 if len(win) else None,
            "overall_max": float(allacc.max()) if len(allacc) else None,
            "n_seed": int(len(seed)), "n_window": int(len(win)),
            "seed_values": {str(int(k)): float(v) for k, v in seed.items()},
            "window_values": {str(int(k)): float(v) for k, v in win.items()},
        })
    order = {m: i for i, m in enumerate(PAPER_MODELS)}
    dorder = {d: i for i, d in enumerate(config.PAPER_DATASETS)}
    table2.sort(key=lambda r: (order.get(r["model"], 9), dorder.get(r["fs"], 9)))
    out["table2"] = table2
    out["notes"].append("Table 2: sd is the sample sd (ddof=1). arima is deterministic and ignores the "
                        "window, so its seed/window values are copies of one fit (sd 0).")
    if scores:
        wt = stats.wilcoxon_table(scores)
        out["table3"] = {"best": wt["model_a"].iloc[0] if len(wt) else next(iter(scores)),
                         "pairing": "matched keys: seed=0..10 at W=7 and win=W (seed 0) for W != 7",
                         "rows": wt.to_dict("records")}
        fr = stats.friedman(scores)
        out["table4"] = fr
        out["table4_no_constant"] = stats.friedman(scores, drop_constant=True)
        out["notes"].append(
            "Tables 3-4: arima's 15 'pairs' are copies of one deterministic fit. Wilcoxon pairs where both "
            "sides are such constants are one comparison, not 15, so their p-value is NaN (equal constants: "
            "p = 1). Several constant columns keep a fixed order in every Friedman block, which inflates the "
            "statistic; table4_no_constant repeats the test without them. All pairs share one test set, so "
            "these tests measure consistency across training randomness, not generalisation.")
        best_lab = out["table3"]["best"]
        b = next((r for r in table2 if r["label"] == best_lab), None)
        if b:
            br = pp[(pp["model"] == b["model"]) & (pp["fs"] == b["fs"])].sort_values("accuracy", ascending=False)
            cols = ["run_key", "accuracy", "recall", "precision", "f1", "auc", "mcc", "brier", "logloss",
                    "acc_ci_lo", "acc_ci_hi", "mkt_acc", "n_test", "study", "seed", "window"]
            out["table5"] = {"label": best_lab, "best_run": br.iloc[0][cols].to_dict(),
                             "mean_over_runs": br[["accuracy", "recall", "precision", "f1", "auc", "mcc"]]
                             .mean().to_dict()}
    # ---------------- per-run tests (primary runs; copies share their source's tests)
    prim = _primary(runs)
    per_run = prim[["run_key", "protocol", "study", "model", "fs", "offset_s", "fold", "seed", "window",
                    "accuracy", "n_test", "acc_ci_lo", "acc_ci_hi", "mkt_acc", "acc_minus_mkt", "brier",
                    "brier_mkt", "brier_minus_mkt", "p_binom", "p_binom_holm", "p_mcnemar",
                    "p_mcnemar_holm", "p_brier_dm", "p_brier_dm_holm"]]
    out["per_run"] = per_run.to_dict("records")
    out["notes"].append("per_run: p_binom = exact binomial test of accuracy vs 0.5 (two-sided); "
                        "p_mcnemar = exact McNemar vs the market-mid classifier (mkt_p_up >= 0.5) on the "
                        "same test rows; p_brier_dm = Diebold-Mariano (HAC, HLN) test of Brier vs the "
                        "market mid; *_holm = Holm-adjusted over all primary runs (copies and search "
                        "candidates excluded).")
    out["verdict"] = _verdict(prim)
    out["verdict"]["scope"] = "all primary runs (every protocol, offset and fold)"
    vb = {"paper_offset0": _verdict(prim[(prim["protocol"] == "paper") & (prim["offset_s"] == 0)])}
    for off, g in prim[prim["protocol"] == "offsets"].groupby("offset_s"):
        vb[f"offsets_o{int(off)}"] = _verdict(g)
    pooled_wf = runs[(runs["protocol"] == "walkforward") & (runs["fold"] == -1) & runs["error"].isna()]
    if len(pooled_wf):
        vb["walkforward_pooled"] = _verdict(pooled_wf)
    out["verdict_by_scope"] = vb
    out["notes"].append("verdict: counts of non-baseline runs whose accuracy beats 0.5 (binomial) or the "
                        "market (McNemar), or whose Brier beats the market's (DM), at p < .05 raw and "
                        "after Holm; expected_false_positives_at_p05 = 0.05 x runs (what chance alone gives "
                        "with raw p-values; runs are strongly correlated, so this is only a rough guide).")
    # ---------------- market reference per (protocol, offset, fold)
    mk = prim[prim["model"] == "market"]
    out["market"] = mk[["run_key", "protocol", "offset_s", "fold", "accuracy", "acc_ci_lo", "acc_ci_hi", "auc",
                        "brier", "n_test"]].to_dict("records")
    # ---------------- leaderboard (paper protocol, primary runs)
    lb = prim[(prim["protocol"] == "paper")].sort_values(["accuracy", "auc"], ascending=False).head(30)
    out["leaderboard_paper_top30"] = lb[["run_key", "model", "fs", "study", "seed", "window", "accuracy",
                                         "acc_ci_lo", "acc_ci_hi", "auc", "brier", "brier_mkt", "mkt_acc",
                                         "pred_up_rate", "p_mcnemar_holm"]].to_dict("records")
    # ---------------- literature study: Friedman / Wilcoxon over models, blocks = datasets
    # (a stochastic model's score in a block is its mean over seeds; a deterministic model has one
    # fit per dataset and a baseline one fit in all: repeating them across seeds as if they were
    # separate blocks would be pseudo-replication and overstate every p-value)
    lit = ok[(ok["protocol"] == "paper") & (ok["study"].isin(["lit", "seed", "baseline"]))
             & (ok["window"] == W) & ok["copied_from"].isna()]
    if not lit.empty:
        lit = lit[lit["seed"].isin(S.lit_seeds)]
        blocks: dict[str, dict[str, float]] = defaultdict(dict)
        for (m, fam, fs), g in lit.groupby(["model", "family", "fs"]):
            acc = float(g["accuracy"].mean())
            for d in (S.datasets if fam == "baseline" else [fs]):
                if d in S.datasets:
                    blocks[m][d] = acc
        sc = {m: v for m, v in blocks.items() if len(v) >= 2}
        if len(sc) >= 3:
            wt = stats.wilcoxon_table(sc)
            out["lit_wilcoxon"] = {"best": wt["model_a"].iloc[0] if len(wt) else None,
                                   "pairing": f"blocks = the {len(S.datasets)} datasets at W=7 (stochastic models: "
                                              "mean over seeds; baselines are dataset-independent, one value "
                                              f"in every block); smallest attainable two-sided p is "
                                              f"2/2^{len(S.datasets)}", "rows": wt.to_dict("records")}
            out["lit_friedman"] = stats.friedman(sc)
            out["lit_friedman_no_constant"] = stats.friedman(sc, drop_constant=True)
    # ---------------- walk-forward
    wf = ok[(ok["protocol"] == "walkforward") & (ok["study"] == "walkforward")]
    if not wf.empty:
        pooled = wf[wf["fold"] == -1].sort_values("accuracy", ascending=False)
        folds = wf[wf["fold"] >= 1]
        sc = {f"{r_m}|{r_f}": g.set_index("fold")["accuracy"].astype(float).to_dict()
              for (r_m, r_f), g in folds.groupby(["model", "fs"])}
        sc = {k: {f"fold={int(f)}": a for f, a in v.items()} for k, v in sc.items()}
        res: dict[str, Any] = {"pooled": pooled[["run_key", "model", "fs", "accuracy", "acc_ci_lo", "acc_ci_hi",
                                                 "auc", "brier", "brier_mkt", "mkt_acc", "acc_minus_mkt",
                                                 "p_mcnemar", "p_mcnemar_holm", "p_brier_dm", "n_test"]]
                               .to_dict("records")}
        if len(sc) >= 2:
            wt = stats.wilcoxon_table(sc)
            res["wilcoxon_folds"] = {"best": wt["model_a"].iloc[0] if len(wt) else None,
                                     "note": f"{S.wf_folds} paired folds: the smallest attainable two-sided "
                                             f"p is 2/2^{S.wf_folds}", "rows": wt.to_dict("records")}
        if len(sc) >= 3:
            res["friedman_folds"] = stats.friedman(sc)
        out["walkforward"] = res
    # ---------------- offsets
    of = _primary(runs)
    of = of[of["protocol"] == "offsets"]
    if not of.empty:
        out["offsets"] = (of.groupby(["model", "fs", "offset_s"])[["accuracy", "auc", "brier", "mkt_acc"]]
                          .mean().reset_index().to_dict("records"))
    return out


# ======================================================================================
# meta, symlinks
# ======================================================================================

def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "lightgbm", "xgboost", "statsmodels", "pyarrow"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            out[mod] = None
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(config.REPO_DIR), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:  # pragma: no cover
        return None


def dataset_meta(store: DataStore, S: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {"datasets": {}, "splits": {}, "class_balance": {}, "walkforward_folds": {}}
    for off in S.offsets:
        df = store.df(off)
        out["datasets"][str(off)] = {
            "n": int(len(df)), "n_features_total": int(len(pipeline.feature_columns(df))),
            "n_features_used": int(len(store.cols(off))),
            "first_id": int(df.index[0]), "last_id": int(df.index[-1]),
            "first_utc": pd.Timestamp(int(df.index[0]), unit="s", tz="UTC").isoformat(),
            "last_utc": pd.Timestamp(int(df.index[-1]), unit="s", tz="UTC").isoformat(),
            "up_rate": float(df["y"].mean()), "q_ok_rate": float(df["q_ok"].mean()) if "q_ok" in df else None,
        }
        sp = store.split(off, 0)
        out["splits"][str(off)] = sp.boundaries(df)
        out["class_balance"][str(off)] = {name: float(df["y"].iloc[idx].mean()) if len(idx) else None
                                          for name, idx in sp._asdict().items()}
    df0 = store.df(config.PRIMARY_OFFSET)
    for k in range(1, S.wf_folds + 1):
        sp = store.split(config.PRIMARY_OFFSET, k)
        b = sp.boundaries(df0)
        b["test_up_rate"] = float(df0["y"].iloc[sp.test].mean())
        out["walkforward_folds"][str(k)] = b
    return out


def data_fingerprint(store: DataStore, S: Settings) -> dict[str, list[int]]:
    """(rows, first id, last id) per offset: a run directory must not mix datasets."""
    return {str(off): [int(len(store.df(off))), int(store.df(off).index[0]), int(store.df(off).index[-1])]
            for off in S.offsets}


def write_meta(S: Settings, store: DataStore, sched: Scheduler | None, status: str,
               timings: dict[str, float], extra: dict[str, Any] | None = None) -> None:
    run_dir = S.run_dir
    path = run_dir / "meta.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    df0 = store.df(config.PRIMARY_OFFSET)
    all_cols = pipeline.feature_columns(df0)
    used = store.cols(config.PRIMARY_OFFSET)
    meta = {
        "run_id": S.run_id,
        "created": prev.get("created") or pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "status": status, "quick": S.quick, "protocols": S.protocols,
        "git_commit": _git_commit(),
        "data_fingerprint": data_fingerprint(store, S),
        "excluded_features": {"patterns": list(EXCLUDE_FEATURES),
                              "names": [c for c in all_cols if c not in used],
                              "reason": "the record spans about a week, so test weekdays are absent from "
                                        "train and day-of-week features extrapolate"},
        "folds": {"0": "paper chronological 80/20 split (last 10% of train = valid)",
                  "1..N": "walk-forward test blocks over the last 50% (expanding window)",
                  "-1": "walk-forward pooled over all folds (derived rows)"},
        "config": {**asdict(S), "train_frac": config.TRAIN_FRAC, "valid_frac_of_train": config.VALID_FRAC_OF_TRAIN,
                   "search_epoch_cap": SEARCH_EPOCH_CAP, "cv_splits": CV_SPLITS, "boot_block": BOOT_BLOCK,
                   "paper_models": PAPER_MODELS, "fs_lit_models": FS_LIT_MODELS,
                   "offset_paper_fs": OFFSET_PAPER_FS, "selection_seed": 0,
                   "valid_users": sorted(m for m in _registry() if model_info(m)["uses_valid"])},
        "versions": _versions(),
        "host": {"cpu_count": os.cpu_count(), "jobs": S.jobs, "platform": platform.platform()},
        **dataset_meta(store, S),
    }
    if sched is not None:
        sels = sorted(sched.sel_info.values(), key=lambda r: (r["offset_s"], r["fold"], r["fs"]))
        meta["selections"] = [{k: v for k, v in r.items() if k != "info"} | {"info": r.get("info", {})}
                              for r in sels]
        meta["selection_counts"] = {f"{r['fs']}|o{r['offset_s']}|f{r['fold']}": r["n_selected"] for r in sels}
        meta["search"] = {g: {**v, "override": v.get("override")} for g, v in sched.chosen.items()}
        meta["failed_selections"] = {k: v[:2000] for k, v in sched.failed.items()}
    else:
        for k in ("selections", "selection_counts", "search", "failed_selections"):
            if k in prev:
                meta[k] = prev[k]
    meta["timings"] = {**prev.get("timings", {}), **timings}
    if extra:
        meta.update(extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(_dumps(meta, indent=1))
    os.replace(tmp, path)


def _set_symlink(link: Path, target_name: str) -> None:
    tmp = link.with_name(link.name + ".tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(target_name, tmp)
    os.replace(tmp, link)


def update_latest(S: Settings) -> None:
    root = Path(S.results_dir)
    link = root / "latest"
    if not S.quick:
        _set_symlink(link, S.run_id)
        return
    # quick run: only point latest at it if latest is missing or not a complete run
    cur = link.resolve() if link.is_symlink() else None
    complete = False
    if cur is not None and (cur / "meta.json").exists():
        try:
            complete = json.loads((cur / "meta.json").read_text()).get("status") == "complete"
        except Exception:
            complete = False
    if not complete or (cur is not None and cur.name == S.run_id):
        _set_symlink(link, S.run_id)


# ======================================================================================
# main
# ======================================================================================

def _setup_logging(run_dir: Path) -> None:
    LOG.setLevel(logging.INFO)
    for h in list(LOG.handlers):
        LOG.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%SZ")
    fmt.converter = time.gmtime
    fh = logging.FileHandler(run_dir / "log.txt")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)
    LOG.propagate = False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m polylab.experiments", description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", choices=["paper", "offsets", "walkforward", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="tiny grid (smoke test / dashboard preview)")
    ap.add_argument("--jobs", type=int, default=max(1, min(14, (os.cpu_count() or 2) - 2)),
                    help="worker processes (default min(14, cores-2))")
    ap.add_argument("--run-id", default=None, help="output folder name (default: quick | UTC timestamp)")
    ap.add_argument("--results-dir", default=None, help=f"default {config.RESULTS_DIR}")
    ap.add_argument("--n-iter-classical", type=int, default=None, help="random-search candidates (default 12)")
    ap.add_argument("--n-iter-dl", type=int, default=None, help="random-search candidates for DL (default 6)")
    ap.add_argument("--max-epochs", type=int, default=None, help="cap every model's max_epochs")
    ap.add_argument("--models", default=None, help="comma list: restrict to these models")
    ap.add_argument("--fs", default=None, help="comma list: restrict datasets / FS methods")
    ap.add_argument("--offsets", default=None, help="comma list of offsets for the offsets study")
    ap.add_argument("--seeds", default=None, help="comma list of seeds for the seed study")
    ap.add_argument("--windows", default=None, help="comma list of windows for the window study")
    ap.add_argument("--wf-top", type=int, default=None, help="walk-forward: number of top configs (default 10)")
    ap.add_argument("--slice", type=int, default=None, help="use only the last N markets (tests)")
    ap.add_argument("--no-retry-errors", action="store_true", help="keep failed runs instead of retrying them")
    ap.add_argument("--no-latest", action="store_true", help="do not update results/latest")
    ap.add_argument("--dry-run", action="store_true", help="plan and print job counts, run nothing")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    S = build_settings(args)
    run_dir = S.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir)
    t_start = time.time()
    LOG.info("run %s: protocols=%s quick=%s jobs=%d dir=%s", S.run_id, S.protocols, S.quick, S.jobs, run_dir)
    unknown = [m for m in (S.models or []) if m not in _registry()]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    data = DataStore(S)
    for off in S.offsets:
        data.df(off)
    fp = data_fingerprint(data, S)
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        old = (json.loads(meta_path.read_text()).get("data_fingerprint") or {})
        clash = {k: (old[k], v) for k, v in fp.items() if k in old and list(old[k]) != v}
        if clash:
            raise SystemExit(f"results/{S.run_id} was produced from different data ({clash}); "
                             "use a new --run-id")
    for off in S.offsets:
        data.ensure_price_hist(off)
    store = ResultStore(run_dir)
    planner = Planner(S)
    want = set(S.protocols)
    if "walkforward" in want and "paper" not in want:
        if not any(r.get("protocol") == "paper" and not r.get("error") for r in store.rows.values()):
            LOG.info("walkforward needs paper-protocol results; adding the paper protocol")
            want.add("paper")
    if "paper" in want:
        planner.plan_paper()
    if "offsets" in want:
        planner.plan_offsets()
    counts = defaultdict(int)
    for j in planner.jobs.values():
        counts[j.kind] += 1
    LOG.info("planned (round 1): %s", dict(counts))
    if args.dry_run:
        return {"planned": dict(counts), "jobs": planner.jobs}
    write_meta(S, data, None, "running", {})
    sched = Scheduler(S, store, planner)
    timings: dict[str, float] = {}
    try:
        t = time.time()
        sched.run(planner.jobs, "round1")
        timings["round1_seconds"] = time.time() - t
        if "walkforward" in want:
            cfgs = walkforward_configs(store.runs_frame(), S.wf_top)
            LOG.info("walk-forward configs (top %d by mean paper accuracy): %s", S.wf_top, cfgs)
            planner.plan_walkforward(cfgs)
            t = time.time()
            sched.run(planner.jobs, "walkforward")
            timings["walkforward_seconds"] = time.time() - t
    finally:
        sched.shutdown()
        store.flush()
    t = time.time()
    runs, preds = store.consolidate()
    runs = runs[~(runs["derived"].notna())]
    pooled = pooled_walkforward(runs, preds, S) if "walkforward" in want else []
    clean = untouched_folds(len(data.df(config.PRIMARY_OFFSET)), S) if "walkforward" in want else []
    untouched = pooled_walkforward(runs, preds, S, folds=clean) if clean else []
    if pooled:
        runs = pd.concat([runs, normalize_runs(pd.DataFrame(pooled))], ignore_index=True)
    runs = add_holm(normalize_runs(runs))
    _atomic_parquet(normalize_runs(runs), run_dir / "runs.parquet")
    st = compute_stats(runs, S)
    st["walkforward_configs"] = [list(c) for c in walkforward_configs(runs, S.wf_top)] if "walkforward" in want else []
    if "walkforward" in st and clean:
        st["walkforward"]["pooled_untouched"] = pooled_untouched_stats(untouched, clean)
    (run_dir / "stats.tmp").write_text(_dumps(st, indent=1))
    os.replace(run_dir / "stats.tmp", run_dir / "stats.json")
    timings["stats_seconds"] = time.time() - t
    n_err = int(runs["error"].notna().sum())
    fam_secs = runs[runs["copied_from"].isna() & runs["derived"].isna()].groupby("family")["fit_seconds"].sum()
    summary = {
        "n_runs": int(len(runs)), "n_errors": n_err,
        "n_fitted": int((runs["copied_from"].isna() & runs["derived"].isna() & runs["error"].isna()).sum()),
        "n_predictions": int(len(preds)), "n_submitted_this_session": sched.n_submitted,
        "runs_by_study": runs.groupby("study").size().to_dict(),
        "fit_seconds_by_family": fam_secs.to_dict(),
    }
    timings["session_wall_seconds"] = time.time() - t_start
    prev_t = (json.loads((run_dir / "meta.json").read_text()).get("timings") or {})
    sessions = list(prev_t.get("sessions", [])) + [{
        "started_utc": pd.Timestamp(t_start, unit="s", tz="UTC").isoformat(timespec="seconds"),
        "wall_seconds": timings["session_wall_seconds"], "submitted": sched.n_submitted}]
    timings["sessions"] = sessions
    timings["total_seconds"] = float(sum(x["wall_seconds"] for x in sessions))
    summary["wall_seconds_total"] = timings["total_seconds"]
    write_meta(S, data, sched, "complete", timings, {"summary": summary})
    if S.update_latest:
        update_latest(S)
    LOG.info("run %s complete: %d runs, %d errors, %d submitted this session, %.0fs", S.run_id,
             summary["n_runs"], n_err, sched.n_submitted, time.time() - t_start)
    return summary


if __name__ == "__main__":
    main()
