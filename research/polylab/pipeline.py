"""From the cached feature table to model-ready ``Split`` objects (SPEC.md sections 4 and 8).

This is the glue the experiment runner uses for every run:

1. :func:`load_dataset` reads ``cache/dataset_off<offset>.parquet`` (one row per resolved
   market at decision time tau, indexed by market id in time order).
2. :func:`chronological_split` cuts it into train / valid / test by position: the first
   ``train_frac`` of rows is the paper's training set, whose last ``valid_frac_of_train`` is
   held out as the validation set for early stopping; the rest is the test set. Nothing is
   shuffled.
3. :func:`fit_preprocessor` fits a :class:`~sklearn.preprocessing.StandardScaler` and a
   feature-selection method (:func:`polylab.feature_selection.select`) on the TRAIN rows
   only (``valid`` and ``test`` never influence them).
4. :func:`make_splits` applies that preprocessor to the whole time-ordered table, builds the
   windowed sequences with :func:`polylab.models.base.make_sequences` over the full table
   (so the first test sample's window contains the last train/valid rows; those markets are
   earlier than it and fully known at its tau, so this is not leakage) and returns three
   :class:`~polylab.models.base.Split` objects carrying everything every model needs:
   ``price_hist`` (1-min BTC closes ending at tau), ``ptb``, ``mkt_p_up`` and the
   ``Split.extra`` keys read by the baselines in :mod:`polylab.models.classical`.

The selection step can be slow (Boruta ~1 min), and the runner reuses one selection for many
(model, seed, window) runs: fit it once with :func:`fit_preprocessor` and pass it to
:func:`make_splits` via ``prep=``.

``Split.extra`` keys (arrays aligned with the rows, all known at tau):

* ``prev1_up``        previous market's outcome, 1 Up / 0 Down / nan unknown (``prev_outcome``);
* ``prev_ret_bp``     (n, 2) ``ret_bp`` of the previous two markets, column 0 the most recent,
  nan unknown (``bart_tree`` AR lags, ``prev_outcome`` fallback);
* ``spot_minus_twap`` BTC spot minus Chainlink TWAP at tau, USD (``spot_vs_twap``, offset 0);
* ``spot_minus_ptb``  BTC spot at tau minus the price to beat, USD (``spot_vs_twap``, offset > 0);
* ``t0_ms``, ``up_bid``, ``up_ask`` (raw Up book at tau, nan = empty side) for the runner's
  ``predictions.parquet`` and the backtest.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd

from . import config
from . import feature_selection as fs
from . import features
from .models.base import Split, make_sequences

__all__ = [
    "FEATURE_PREFIX", "ChronoSplit", "Preprocessor", "load_dataset", "feature_columns",
    "chronological_split", "fit_preprocessor", "make_splits", "split_extra", "concat_splits",
]

FEATURE_PREFIX = "f_"
_NO_SELECTION = {"all", "none"}


# --------------------------------------------------------------------------------------
# Loading and splitting
# --------------------------------------------------------------------------------------

def load_dataset(offset: int = config.PRIMARY_OFFSET, cache: Path | None = None,
                 quality_ok_only: bool = False) -> pd.DataFrame:
    """Feature table at decision offset ``offset`` (seconds after t0), sorted by t0.

    Reads ``cache/dataset_off<offset>.parquet`` (built by ``python -m polylab.features --all``;
    computed in memory via :func:`polylab.features.build_dataset` if the file is missing).
    ``quality_ok_only`` drops rows whose ``q_ok`` flag is False (no book, observation gap,
    stale BTC, label mismatch: ~0.4% of rows); the default keeps every resolved market.
    """
    df = features.build_dataset(offset, cache=cache)
    df = df.sort_values("t0_ms", kind="mergesort")
    if df.index.has_duplicates:
        raise ValueError("dataset has duplicate market ids")
    if quality_ok_only and "q_ok" in df.columns:
        df = df[df["q_ok"].astype(bool)]
    return df


def feature_columns(df: pd.DataFrame, exclude: Sequence[str] = ()) -> list[str]:
    """The model input columns (prefix ``f_``) in table order, minus ``exclude``.

    ``exclude`` entries ending in ``*`` are prefixes, e.g. ``("f_cal_dow_*",)``: with only
    about a week of recordings the test days' weekdays are absent from train, so the
    day-of-week features extrapolate (standardised test mean of ``f_cal_dow_cos`` ~ -1.9).
    """
    pre = tuple(e[:-1] for e in exclude if e.endswith("*"))
    exact = {e for e in exclude if not e.endswith("*")}
    return [c for c in df.columns
            if c.startswith(FEATURE_PREFIX) and c not in exact and not (pre and c.startswith(pre))]


class ChronoSplit(NamedTuple):
    """Positional row indices (into the time-ordered table) of the three chronological parts."""

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray

    def frames(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """The three parts as DataFrames."""
        return df.iloc[self.train], df.iloc[self.valid], df.iloc[self.test]

    def boundaries(self, df: pd.DataFrame) -> dict[str, Any]:
        """First/last market id and UTC time of each part (for ``meta.json``)."""
        out: dict[str, Any] = {}
        for name, idx in self._asdict().items():
            if len(idx) == 0:
                out[name] = {"n": 0}
                continue
            ids = df.index.to_numpy()[[idx[0], idx[-1]]]
            out[name] = {
                "n": int(len(idx)), "first_id": int(ids[0]), "last_id": int(ids[1]),
                "first_utc": pd.Timestamp(int(ids[0]), unit="s", tz="UTC").isoformat(),
                "last_utc": pd.Timestamp(int(ids[1]), unit="s", tz="UTC").isoformat(),
            }
        return out


def chronological_split(df: pd.DataFrame | int, train_frac: float = config.TRAIN_FRAC,
                        valid_frac_of_train: float = config.VALID_FRAC_OF_TRAIN) -> ChronoSplit:
    """The paper's chronological split by position (``df`` time-ordered, or its length).

    The first ``floor(train_frac * n)`` rows form the paper's training set; its last
    ``round(valid_frac_of_train * n_train)`` rows become ``valid`` (early stopping) and the
    rest ``train``. The remaining rows are ``test``. With n = 2180: 1570 / 174 / 436.
    """
    n = df if isinstance(df, int) else len(df)
    if not 0 < train_frac < 1 or not 0 <= valid_frac_of_train < 1:
        raise ValueError("need 0 < train_frac < 1 and 0 <= valid_frac_of_train < 1")
    n_trval = int(np.floor(train_frac * n))
    n_valid = int(round(valid_frac_of_train * n_trval))
    n_train = n_trval - n_valid
    if n_train < 2 or n - n_trval < 1:
        raise ValueError(f"too few rows ({n}) for this split")
    idx = np.arange(n)
    return ChronoSplit(idx[:n_train], idx[n_train:n_trval], idx[n_trval:])


# --------------------------------------------------------------------------------------
# Preprocessing (fitted on train only)
# --------------------------------------------------------------------------------------

@dataclass
class Preprocessor:
    """Standardisation + feature selection fitted on the training rows.

    ``mean`` / ``scale`` are the StandardScaler statistics of ``feature_cols`` on train (a
    constant column gets scale 1, as in sklearn); ``selection`` maps standardised columns to
    the model inputs ``output_names`` (a subset, or PCA components for ``pca``).
    """

    feature_cols: list[str]
    mean: np.ndarray
    scale: np.ndarray
    selection: fs.SelectionResult
    clip: float | None = None

    @property
    def output_names(self) -> list[str]:
        return list(self.selection.output_names)

    @property
    def fs_method(self) -> str:
        return self.selection.method

    def standardise(self, df: pd.DataFrame) -> np.ndarray:
        """(n, F) standardised ``feature_cols`` (float64), clipped to ±``clip`` if set."""
        X = (df[self.feature_cols].to_numpy(np.float64) - self.mean) / self.scale
        if self.clip is not None:
            np.clip(X, -self.clip, self.clip, out=X)
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """(n, F_out) float32 model inputs for any rows of the table."""
        X = self.standardise(df)
        if self.selection.method == "none":
            out = X
        else:
            out = self.selection.apply(X, self.feature_cols)
        out = np.asarray(out, dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError("non-finite model inputs after preprocessing")
        return out


def fit_preprocessor(train_df: pd.DataFrame, feature_cols: Sequence[str], fs_method: str = "all",
                     seed: int = 0, *, clip: float | None = None, n_jobs: int = 1,
                     fs_kwargs: dict[str, Any] | None = None) -> Preprocessor:
    """Fit the scaler and ``fs_method`` on ``train_df`` (training rows only, time-ordered).

    ``fs_method`` is any key of :data:`polylab.feature_selection.METHODS` (or ``"all"``);
    ``n_jobs`` and ``fs_kwargs`` are passed to :func:`polylab.feature_selection.select`
    (keep ``n_jobs=1`` when the runner already parallelises across processes).
    """
    cols = list(feature_cols)
    if not cols:
        raise ValueError("no feature columns")
    X = train_df[cols].to_numpy(np.float64)
    if not np.isfinite(X).all():
        raise ValueError("training features must be finite")
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    scale = np.where(std > 1e-12 * np.maximum(1.0, np.abs(mean)), std, 1.0)
    Z = (X - mean) / scale
    if clip is not None:
        np.clip(Z, -clip, clip, out=Z)
    y = train_df["y"].to_numpy(np.int64)
    if fs_method in _NO_SELECTION:
        sel = fs.select("none", Z, y, cols, seed)
    else:
        sel = fs.select(fs_method, Z, y, cols, seed, n_jobs=n_jobs, **(fs_kwargs or {}))
    return Preprocessor(cols, mean, scale, sel, clip)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------

_PRICE_HIST_CACHE: dict[tuple[int, int, bytes], np.ndarray] = {}


def _price_hist(ids: np.ndarray, offset: int, cache: Path | None) -> np.ndarray:
    """``features.price_history`` memoised per (offset, ids) - it does not depend on W or FS."""
    key = (int(offset), hash(str(cache)), np.ascontiguousarray(ids, dtype=np.int64).tobytes())
    if key not in _PRICE_HIST_CACHE:
        if len(_PRICE_HIST_CACHE) > 16:
            _PRICE_HIST_CACHE.clear()
        _PRICE_HIST_CACHE[key] = features.price_history(ids, offset=offset, cache=cache)
    return _PRICE_HIST_CACHE[key]


def split_extra(df: pd.DataFrame, price_hist: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The ``Split.extra`` arrays for every row of ``df`` (raw, unstandardised columns).

    History features code outcomes +1/-1 with 0 = unknown (and impute unknown margins to 0),
    so a margin is marked unknown (nan) wherever its outcome is unknown. Spot-minus-TWAP
    falls back to the last 1-min close of ``price_hist`` where ``btc_tau`` is missing.
    """
    n = len(df)
    out: dict[str, np.ndarray] = {}
    if "f_hist_prev1" in df.columns:
        p1 = df["f_hist_prev1"].to_numpy(np.float64)
        out["prev1_up"] = np.where(p1 > 0, 1.0, np.where(p1 < 0, 0.0, np.nan))
        lags = []
        for k in (1, 2):
            m, o = f"f_hist_margin{k}_bp", f"f_hist_prev{k}"
            if m in df.columns and o in df.columns:
                lags.append(np.where(df[o].to_numpy(np.float64) != 0, df[m].to_numpy(np.float64), np.nan))
        if lags:
            out["prev_ret_bp"] = np.column_stack(lags)
    spot = df["btc_tau"].to_numpy(np.float64) if "btc_tau" in df.columns else np.full(n, np.nan)
    if price_hist is not None:
        spot = np.where(np.isfinite(spot), spot, np.asarray(price_hist, dtype=np.float64)[:, -1])
    ptb = df["ptb"].to_numpy(np.float64)
    twap = df["twap_tau"].to_numpy(np.float64) if "twap_tau" in df.columns else np.full(n, np.nan)
    offset = int(df["offset_s"].iloc[0]) if n and "offset_s" in df.columns else 0
    # at offset 0, TWAP(tau) = TWAP(t0) = ptb; use ptb where the causal estimate is missing
    twap = np.where(np.isfinite(twap), twap, ptb) if offset == 0 else twap
    out["spot_minus_twap"] = spot - twap
    out["spot_minus_ptb"] = spot - ptb
    out["t0_ms"] = df["t0_ms"].to_numpy(np.int64)
    for c in ("up_bid", "up_ask"):
        if c in df.columns:
            out[c] = df[c].to_numpy(np.float64)
    return out


def _build_split(df: pd.DataFrame, rows: np.ndarray, X_all: np.ndarray, S_all: np.ndarray,
                 P_all: np.ndarray, extra_all: dict[str, np.ndarray], names: list[str]) -> Split:
    part = df.iloc[rows]
    # np.array(copy=True): pandas' copy-on-write hands out read-only views, which torch
    # warns about and in-place code would trip over; every Split array is a writable copy
    col = lambda c, dt: np.array(part[c].to_numpy(dt), copy=True)  # noqa: E731
    return Split(
        X_tab=X_all[rows],
        X_seq=S_all[rows],
        y=col("y", np.int64),
        ret_bp=col("ret_bp", np.float64),
        price_hist=P_all[rows],
        ptb=col("ptb", np.float64),
        mkt_p_up=col("mkt_p_up", np.float64),
        feature_names=list(names),
        ids=np.array(part.index.to_numpy(np.int64), copy=True),
        offset_s=int(part["offset_s"].iloc[0]) if len(part) else 0,
        extra={k: v[rows] for k, v in extra_all.items()},
    )


def make_splits(df: pd.DataFrame, feature_cols: Sequence[str] | None = None,
                window: int = config.DEFAULT_WINDOW, fs_method: str = "all", seed: int = 0, *,
                split: ChronoSplit | None = None, prep: Preprocessor | None = None,
                clip: float | None = None, n_jobs: int = 1, fs_kwargs: dict[str, Any] | None = None,
                cache: Path | None = None, price_hist: np.ndarray | None = None
                ) -> tuple[Split, Split, Split]:
    """Model-ready ``(train, valid, test)`` splits of a time-ordered feature table.

    Args:
        df: table from :func:`load_dataset` (one offset, sorted by t0).
        feature_cols: candidate inputs (default: every ``f_`` column).
        window: sequence length W for ``X_seq`` (markets, oldest first, last = the sample).
        fs_method: feature-selection method fitted on train only (ignored when ``prep`` given).
        seed: seed of the feature selection.
        split: positional split (default :func:`chronological_split` with config fractions).
        prep: an already fitted :class:`Preprocessor` (fitted on this ``split.train``!) to
            reuse an expensive selection across runs.
        clip, n_jobs, fs_kwargs: see :func:`fit_preprocessor`.
        cache: cache directory for the BTC price history (default ``config.CACHE_DIR``).
        price_hist: (len(df), L) price history of every row, to bypass
            :func:`polylab.features.price_history` (tests, or a runner that holds it already).

    The scaler and selection see only ``split.train`` rows; sequences are built over the
    whole table so each sample's window holds the W most recent markets up to itself,
    whichever part they belong to (all are earlier markets, known at its tau).
    """
    if not df.index.is_monotonic_increasing:
        raise ValueError("df must be sorted by time (market id ascending)")
    if "offset_s" in df.columns and df["offset_s"].nunique() > 1:
        raise ValueError("df mixes several decision offsets")
    if window < 1:
        raise ValueError("window must be >= 1")
    cols = feature_columns(df) if feature_cols is None else list(feature_cols)
    split = split or chronological_split(df)
    if prep is None:
        prep = fit_preprocessor(df.iloc[split.train], cols, fs_method, seed,
                                clip=clip, n_jobs=n_jobs, fs_kwargs=fs_kwargs)
    elif list(prep.feature_cols) != cols:
        raise ValueError("prep was fitted on different feature columns")
    X_all = prep.transform(df)
    S_all = make_sequences(X_all, int(window))
    ids = df.index.to_numpy(np.int64)
    offset = int(df["offset_s"].iloc[0]) if "offset_s" in df.columns else config.PRIMARY_OFFSET
    if price_hist is None:
        P_all = _price_hist(ids, offset, cache)
    else:
        P_all = np.asarray(price_hist, dtype=np.float64)
        if P_all.ndim != 2 or len(P_all) != len(df):
            raise ValueError("price_hist must have one row per row of df")
    extra_all = split_extra(df, P_all)
    names = prep.output_names
    return tuple(_build_split(df, rows, X_all, S_all, P_all, extra_all, names)  # type: ignore[return-value]
                 for rows in split)


def concat_splits(a: Split, b: Split) -> Split:
    """Rows of ``a`` followed by rows of ``b`` (e.g. train + valid for a final refit).

    Both must come from the same :func:`make_splits` call (same features, window, offset)
    and ``b`` must follow ``a`` in time.
    """
    if a.feature_names != b.feature_names or a.window != b.window or a.offset_s != b.offset_s:
        raise ValueError("splits are not compatible")
    if len(a) and len(b) and a.ids[-1] >= b.ids[0]:
        raise ValueError("b must follow a in time")
    cat = lambda u, v: np.concatenate([u, v], axis=0)  # noqa: E731
    keys = set(a.extra) & set(b.extra)
    return Split(
        X_tab=cat(a.X_tab, b.X_tab), X_seq=cat(a.X_seq, b.X_seq), y=cat(a.y, b.y),
        ret_bp=cat(a.ret_bp, b.ret_bp), price_hist=cat(a.price_hist, b.price_hist),
        ptb=cat(a.ptb, b.ptb), mkt_p_up=cat(a.mkt_p_up, b.mkt_p_up),
        feature_names=list(a.feature_names), ids=cat(a.ids, b.ids), offset_s=a.offset_s,
        extra={k: cat(np.asarray(a.extra[k]), np.asarray(b.extra[k])) for k in keys},
    )
