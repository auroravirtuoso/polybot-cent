"""The contract every prediction method implements (SPEC.md section 4). Do not change.

A method is a ``Model`` subclass. The runner builds ``Split`` objects (already
standardised and feature-selected using the TRAINING split only), calls
``fit(train, valid, seed)`` once and ``predict_proba(split)`` on any split.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import numpy as np


@dataclass
class Split:
    """One chronological slice of samples (one sample = one market at decision time tau)."""

    X_tab: np.ndarray            # (n, F) float32, standardised features at tau
    X_seq: np.ndarray            # (n, W, F) float32; X_seq[i, -1] == X_tab[i]; oldest first
    y: np.ndarray                # (n,) int {0,1}; 1 = market resolved Up
    ret_bp: np.ndarray           # (n,) float; 1e4*(twap_close-twap_open)/twap_open (regression target)
    price_hist: np.ndarray       # (n, L) float64; BTC 1-min closes (USD, raw) ending at tau, oldest first
    ptb: np.ndarray              # (n,) float64; price to beat (TWAP at t0), USD
    mkt_p_up: np.ndarray         # (n,) float; Up mid at tau (market-implied P(Up)); nan if no book
    feature_names: list[str]
    ids: np.ndarray              # (n,) int64 market ids (t0 seconds), ascending
    offset_s: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_features(self) -> int:
        return self.X_tab.shape[1]

    @property
    def window(self) -> int:
        return self.X_seq.shape[1]

    def subset(self, idx: np.ndarray) -> "Split":
        """Rows ``idx`` (keeps everything aligned). ``idx`` should keep time order."""
        return replace(
            self,
            X_tab=self.X_tab[idx], X_seq=self.X_seq[idx], y=self.y[idx], ret_bp=self.ret_bp[idx],
            price_hist=self.price_hist[idx], ptb=self.ptb[idx], mkt_p_up=self.mkt_p_up[idx],
            ids=self.ids[idx], extra={k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(self.y) else v)
                                      for k, v in self.extra.items()},
        )


class Model:
    """Base class. Subclasses set the class attributes and implement fit/predict_proba."""

    name: ClassVar[str] = "base"          # registry key, e.g. "cnn_lstm"
    label: ClassVar[str] = "Base"         # display name, e.g. "CNN–LSTM"
    family: ClassVar[str] = "base"        # "paper" | "lit_dl" | "lit_ml" | "baseline"
    kind: ClassVar[str] = "tab"           # "seq" (uses X_seq) | "tab" (X_tab) | "series" (price_hist/ptb)
    stochastic: ClassVar[bool] = True     # False -> seed does not matter (runner fits once)
    citation: ClassVar[str] = ""          # where the paper mentions it, e.g. "Omole & Enke 2024 §CNN–LSTM"

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = {**self.default_params(), **params}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        """Discrete candidate values per hyperparameter for random search ({} = none)."""
        return {}

    def fit(self, train: Split, valid: Split | None, seed: int) -> "Model":
        raise NotImplementedError

    def predict_proba(self, split: Split) -> np.ndarray:
        """P(Up) for each sample, shape (n,), values in [0, 1], finite."""
        raise NotImplementedError

    def train_info(self) -> dict[str, Any]:
        """Optional diagnostics after fit (epochs run, chosen ARIMA order, ...)."""
        return {}


def make_sequences(X: np.ndarray, window: int) -> np.ndarray:
    """(n, F) rows in time order -> (n, W, F): row i's W most recent rows up to and incl. i.

    The first W-1 samples are padded by repeating the earliest row. Uses only rows at or
    before i, so no look-ahead (rows are markets at their own decision time).
    """
    n, f = X.shape
    idx = np.arange(n)[:, None] - np.arange(window - 1, -1, -1)[None, :]
    idx = np.clip(idx, 0, None)
    return X[idx].astype(np.float32, copy=False)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
