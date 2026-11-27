"""Shared PyTorch utilities for the neural-network models (``dl_paper``, ``dl_lit``).

Public API (keep it small and stable — other modules import it):

* :func:`train_binary` — fit a ``torch.nn.Module`` that outputs **logits** for a binary
  target: Adam, binary cross-entropy, mini-batches, early stopping on the validation loss
  with best-weights restore (Keras ``EarlyStopping(restore_best_weights=True)``).
* :func:`predict_binary` — P(class 1) as a float64 numpy array, optionally MC-dropout.
* :func:`keras_init_` — re-initialise a module with Keras' default initialisers
  (Glorot-uniform kernels, orthogonal recurrent kernels, zero biases, LSTM forget-gate
  bias 1), so translated Keras architectures start from the same distribution.
* :class:`TorchBinaryModel` — optional :class:`~polylab.models.base.Model` base class that
  wires the two functions to the ``fit``/``predict_proba`` contract; subclasses only
  implement :meth:`TorchBinaryModel.build`.
* :data:`KERAS_BN` — kwargs that make ``nn.BatchNorm1d`` behave like Keras'
  ``BatchNormalization`` defaults (momentum 0.99 ⇒ torch momentum 0.01, eps 1e-3).

Conventions
-----------
* A module's ``forward`` takes one tensor (or several, if ``X`` is a tuple of arrays) whose
  first dimension is the batch, and returns logits of shape ``(n,)`` or ``(n, 1)``.
  Training uses ``BCEWithLogitsLoss`` — mathematically identical to a sigmoid output
  layer + BCE, but numerically stable.
* Everything runs on CPU in float32 with ``torch.set_num_threads(1)`` (the experiment runner
  parallelises across processes); the previous thread count is restored afterwards.
* Determinism: the same ``seed`` (and the same data/params) gives bit-identical weights and
  predictions — the module must be *constructed* after :func:`seed_everything` (the
  :class:`TorchBinaryModel` base does this), and batches are shuffled with a dedicated
  seeded ``torch.Generator``.
"""
from __future__ import annotations

import contextlib
import copy
import math
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch import nn

from .base import Model, Split, set_seed

ArrayLike = np.ndarray | Sequence[np.ndarray]

#: ``nn.BatchNorm1d(C, **KERAS_BN)`` ≙ Keras ``BatchNormalization()`` defaults.
KERAS_BN: dict[str, float] = {"momentum": 0.01, "eps": 1e-3}

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU, "selu": nn.SELU,
    "sigmoid": nn.Sigmoid, "gelu": nn.GELU, "linear": nn.Identity, "swish": nn.SiLU,
}


def activation(name: str) -> nn.Module:
    """A fresh activation module by Keras-style name ('relu', 'tanh', 'elu', 'linear', ...)."""
    try:
        return _ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(f"unknown activation {name!r}; choose from {sorted(_ACTIVATIONS)}") from None


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU). Call before constructing a module."""
    set_seed(int(seed))


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """``torch.set_num_threads(1)`` for the duration of the block (restores the old value)."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def keras_init_(module: nn.Module) -> nn.Module:
    """Re-initialise ``module`` in place with Keras' default initialisers; returns it.

    Linear/Conv: Glorot-uniform weights, zero bias. LSTM/GRU: Glorot-uniform input
    kernels, an orthogonal recurrent kernel (one orthogonal matrix over all gates, exactly
    as Keras initialises its ``(units, gates*units)`` recurrent kernel — torch stores the
    transpose), zero biases, and for LSTM a forget-gate bias of 1 (Keras
    ``unit_forget_bias=True``). Batch-norm layers keep
    their (1, 0) defaults. Modules that set their own init afterwards (e.g. the TCN's
    He-normal convs) are unaffected if they re-init after calling this.
    """
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LSTM, nn.GRU)):
            gates = 4 if isinstance(m, nn.LSTM) else 3
            h = m.hidden_size
            for pname, p in m.named_parameters():
                if pname.startswith("weight_ih"):
                    # Keras' kernel is one (in, gates*h) matrix with glorot over the whole thing.
                    nn.init.xavier_uniform_(p)
                elif pname.startswith("weight_hh"):
                    # Keras: Orthogonal() on the whole (h, gates*h) recurrent kernel (orthonormal
                    # rows). torch's (gates*h, h) is its transpose -> orthonormal columns. Not
                    # per gate: per-gate blocks would have entries 2x (LSTM) too large.
                    nn.init.orthogonal_(p)
                elif pname.startswith("bias"):
                    nn.init.zeros_(p)
                    if gates == 4 and pname.startswith("bias_ih"):
                        p.data[h:2 * h] = 1.0  # torch gate order: input, forget, cell, output
    return module


def _as_tensors(X: ArrayLike) -> tuple[torch.Tensor, ...]:
    """numpy array(s) -> tuple of float32 CPU tensors (non-finite values -> 0)."""
    arrays = (X,) if isinstance(X, np.ndarray) else tuple(X)
    return tuple(torch.from_numpy(np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0,
                                                posinf=0.0, neginf=0.0)) for a in arrays)


def _logits(module: nn.Module, xs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    out = module(*xs)
    return out.reshape(out.shape[0])


def _eval_loss(module: nn.Module, xs: tuple[torch.Tensor, ...], y: torch.Tensor,
               batch_size: int) -> float:
    """Mean BCE of ``module`` (eval mode) on (xs, y)."""
    module.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total = 0.0
    with torch.no_grad():
        for s in range(0, len(y), batch_size):
            total += float(loss_fn(_logits(module, tuple(x[s:s + batch_size] for x in xs)),
                                   y[s:s + batch_size]))
    return total / max(len(y), 1)


def train_binary(
    module: nn.Module,
    Xtr: ArrayLike,
    ytr: np.ndarray,
    Xva: ArrayLike | None = None,
    yva: np.ndarray | None = None,
    *,
    seed: int = 0,
    lr: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 100,
    patience: int = 10,
    weight_decay: float = 0.0,
    grad_clip: float | None = None,
    valid_frac_fallback: float = 0.1,
    min_delta: float = 0.0,
) -> dict[str, Any]:
    """Train ``module`` (logit output) with Adam + BCE and early stopping; returns info.

    Parameters
    ----------
    module
        Freshly constructed module (construct it after :func:`seed_everything`).
    Xtr, ytr
        Training inputs (array, or tuple of arrays for multi-input modules; first dim = n)
        and {0,1} labels.
    Xva, yva
        Validation data for early stopping. If omitted/empty, the last
        ``valid_frac_fallback`` of the (chronological) training data is held out instead
        (at least 1 row; if training has < 10 rows, no early stopping: all epochs run).
    seed
        Seeds the batch-shuffling generator (weights depend on the seed used before
        construction).
    lr, batch_size, max_epochs, patience, weight_decay
        Adam learning rate, mini-batch size, epoch cap, epochs without a validation-loss
        improvement (> ``min_delta``) before stopping, Adam (L2) weight decay.
    grad_clip
        Optional max global gradient norm.

    Returns
    -------
    dict with ``epochs_run``, ``best_epoch`` (1-based), ``best_valid_loss``,
    ``train_loss`` / ``valid_loss`` (per-epoch lists), ``stopped_early``, ``fit_seconds``,
    ``n_train``, ``n_valid``. The module is left in eval mode holding the best weights.
    """
    t_start = time.perf_counter()
    xtr = _as_tensors(Xtr)
    ytr_t = torch.as_tensor(np.asarray(ytr, dtype=np.float32))
    n = len(ytr_t)
    if any(len(x) != n for x in xtr):
        raise ValueError("inputs and labels have different lengths")
    if n < 2:
        raise ValueError(f"train_binary needs at least 2 training samples, got {n}")
    if Xva is None or yva is None or len(yva) == 0:
        n_va = int(math.ceil(n * valid_frac_fallback)) if n >= 10 else 0
        if n_va:
            xva = tuple(x[n - n_va:] for x in xtr)
            yva_t = ytr_t[n - n_va:]
            xtr = tuple(x[:n - n_va] for x in xtr)
            ytr_t = ytr_t[:n - n_va]
            n -= n_va
        else:
            xva, yva_t = (), torch.empty(0)
    else:
        xva = _as_tensors(Xva)
        yva_t = torch.as_tensor(np.asarray(yva, dtype=np.float32))
    has_valid = len(yva_t) > 0

    batch_size = max(1, int(batch_size))
    gen = torch.Generator().manual_seed(int(seed))
    opt = torch.optim.Adam(module.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = nn.BCEWithLogitsLoss()
    train_hist: list[float] = []
    valid_hist: list[float] = []
    best_loss, best_epoch, best_state = math.inf, 0, copy.deepcopy(module.state_dict())
    stopped_early = False

    with single_thread():
        for epoch in range(1, int(max_epochs) + 1):
            module.train()
            perm = torch.randperm(n, generator=gen)
            running, seen = 0.0, 0
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                if len(idx) < 2:   # a trailing batch of 1 breaks BatchNorm; drop it
                    continue
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(_logits(module, tuple(x[idx] for x in xtr)), ytr_t[idx])
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(module.parameters(), float(grad_clip))
                opt.step()
                running += loss.item() * len(idx)
                seen += len(idx)
            train_hist.append(running / max(seen, 1))
            if not math.isfinite(train_hist[-1]):
                stopped_early = True       # diverged: keep the best weights seen so far
                break
            if has_valid:
                vloss = _eval_loss(module, xva, yva_t, max(batch_size, 512))
                valid_hist.append(vloss)
                if vloss < best_loss - min_delta:
                    best_loss, best_epoch = vloss, epoch
                    best_state = copy.deepcopy(module.state_dict())
                elif epoch - best_epoch >= patience:
                    stopped_early = True
                    break
            else:
                best_loss, best_epoch = train_hist[-1], epoch
                best_state = copy.deepcopy(module.state_dict())
        module.load_state_dict(best_state)
    module.eval()
    return {
        "epochs_run": len(train_hist), "best_epoch": best_epoch,
        "best_valid_loss": best_loss if has_valid else None,
        "train_loss": train_hist, "valid_loss": valid_hist, "stopped_early": stopped_early,
        "fit_seconds": time.perf_counter() - t_start, "n_train": int(n), "n_valid": int(len(yva_t)),
    }


def enable_mc_dropout(module: nn.Module) -> None:
    """Eval mode everywhere except dropout layers (for MC-dropout sampling)."""
    module.eval()
    for m in module.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout)):
            m.train()


def predict_binary(module: nn.Module, X: ArrayLike, *, batch_size: int = 1024,
                   mc_samples: int = 0, seed: int = 0) -> np.ndarray:
    """P(class 1) for each row of ``X``: float64 array of shape (n,), finite, in [0, 1].

    ``mc_samples > 0`` averages that many stochastic passes with dropout active
    (batch-norm stays in inference mode) — MC dropout (Gal & Ghahramani 2016); the passes
    are seeded with ``seed`` for reproducibility.
    """
    xs = _as_tensors(X)
    n = len(xs[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    passes = max(1, int(mc_samples))
    out = np.zeros(n, dtype=np.float64)
    with single_thread(), torch.no_grad(), torch.random.fork_rng(devices=[]):
        if mc_samples > 0:
            torch.manual_seed(int(seed))
            enable_mc_dropout(module)
        else:
            module.eval()
        for _ in range(passes):
            for s in range(0, n, batch_size):
                logit = _logits(module, tuple(x[s:s + batch_size] for x in xs))
                out[s:s + batch_size] += torch.sigmoid(logit.double()).numpy()
    module.eval()
    p = out / passes
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


class TorchBinaryModel(Model):
    """``Model`` base for torch classifiers trained with :func:`train_binary`.

    Subclasses set the class attributes, ``default_params`` (which should include the
    training keys ``lr, batch_size, max_epochs, patience, weight_decay``) and implement
    :meth:`build`. Override :meth:`inputs` to feed something other than ``split.X_seq``
    (``kind == "seq"``) / ``split.X_tab`` (otherwise).
    """

    stochastic = True

    #: Training hyperparameters understood by :meth:`fit` (with fallbacks).
    TRAIN_DEFAULTS: dict[str, Any] = {"lr": 1e-3, "batch_size": 64, "max_epochs": 100,
                                      "patience": 10, "weight_decay": 0.0}

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.module_: nn.Module | None = None
        self.info_: dict[str, Any] = {}

    def build(self, n_features: int, window: int) -> nn.Module:
        """Construct the (untrained) module for inputs of shape (n, window, n_features)."""
        raise NotImplementedError

    def inputs(self, split: Split) -> ArrayLike:
        return split.X_seq if self.kind == "seq" else split.X_tab

    def fit(self, train: Split, valid: Split | None, seed: int) -> "TorchBinaryModel":
        p = {**self.TRAIN_DEFAULTS, **self.params}
        with single_thread():
            seed_everything(seed)
            self.module_ = self.build(train.n_features, train.window)
        has_valid = valid is not None and len(valid) > 0
        self.info_ = train_binary(
            self.module_, self.inputs(train), train.y,
            self.inputs(valid) if has_valid else None, valid.y if has_valid else None,
            seed=seed, lr=p["lr"], batch_size=p["batch_size"], max_epochs=p["max_epochs"],
            patience=p["patience"], weight_decay=p["weight_decay"],
        )
        self.info_["n_params"] = int(sum(q.numel() for q in self.module_.parameters()))
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        if self.module_ is None:
            raise RuntimeError(f"{self.name}: predict_proba called before fit")
        return predict_binary(self.module_, self.inputs(split))

    def train_info(self) -> dict[str, Any]:
        return dict(self.info_)
