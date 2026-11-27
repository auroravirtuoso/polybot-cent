"""Neural networks the paper cites from the literature (SPEC section 5, family ``"lit_dl"``).

Omole & Enke (2024), § "Bitcoin price-prediction methods", review these neural methods
without specifying their architectures; each is implemented here as a binary P(Up)
classifier on this project's data, following the cited original as closely as the
source descriptions allow and keeping every model on the shared training protocol
(Adam, BCE, early stopping on ``valid`` with best-weights restore, batch 64, CPU,
one thread — :mod:`polylab.models._torch_common`).

=====================  ==========================================================  =======
key                    method (cited work)                                         input
=====================  ==========================================================  =======
``lstm``               LSTM (Wu et al. 2019 "conventional LSTM"; Ortu et al. 2022)  X_seq
``lstm_ar``            LSTM + linear autoregressive term (Wu et al. 2019)           X_seq
``cnn1d``              1-D CNN (Cavalli & Amoretti 2021)                            X_seq
``gru``                GRU (Ye et al. 2022 base learner)                            X_seq
``stack_lstm_gru``     stacking ensemble, LSTM + GRU + meta-learner (Ye et al.)     X_seq
``avg_lstm_gru``       average ensemble of LSTM and GRU (Ye et al. comparison)      X_seq
``blend_lstm_gru``     blending ensemble on a chronological holdout (Ye et al.)     X_seq
``malstm_fcn``         multivariate attention LSTM-FCN (Karim et al. 2019, Ortu)    X_seq
``mlp``                ANN / multilayer perceptron (Derbentsev; Erfanian; Ortu)     X_tab
``bnn``                Bayesian NN, Bayes-by-backprop (Jang & Lee 2018)             X_tab
=====================  ==========================================================  =======

Adaptations common to all: the cited studies mostly *regress* the next price; here every
model is a direction classifier (sigmoid output, BCE), as the paper and SPEC require.
Sequence models see the window of the W most recent markets' feature rows
(``Split.X_seq``); tabular models see the current row (``Split.X_tab``).

No look-ahead inside the ensembles: the stacking meta-learner is trained on out-of-fold
predictions from *expanding-window* folds (each base model only sees blocks strictly
before the block it predicts), and the blending meta-learner on a chronological holdout
at the end of the training split; ``valid`` is used only for early stopping of the final
base models, never for fitting a meta-learner.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn

from .base import Model, Split
from ._torch_common import (
    TorchBinaryModel,
    activation,
    keras_init_,
    seed_everything,
    single_thread,
)

__all__ = [
    "LSTMModel", "LSTMARModel", "CNN1DModel", "GRUModel", "StackLSTMGRU", "AvgLSTMGRU",
    "BlendLSTMGRU", "MALSTMFCNModel", "MLPModel", "BNNModel", "MODELS",
]

_CITE = "Omole & Enke 2024 §Bitcoin price-prediction methods"

#: Training hyperparameters shared by every torch model (SPEC §5 training protocol).
_TRAIN: dict[str, Any] = {"lr": 1e-3, "batch_size": 64, "max_epochs": 100, "patience": 10,
                          "weight_decay": 0.0}
_TRAIN_SPACE: dict[str, list[Any]] = {"lr": [1e-3, 3e-4], "batch_size": [32, 64]}

# --------------------------------------------------------------------------------------
# torch modules
# --------------------------------------------------------------------------------------


class _RNNNet(nn.Module):
    """Recurrent classifier: (n, W, F) -> LSTM/GRU stack -> last hidden state -> logit.

    With ``ar_order > 0`` a linear autoregressive term over the last ``ar_order`` input rows
    is added to the logit (Wu et al. 2019's LSTM+AR hybrid, structured like LSTNet's
    highway/AR component: a non-linear recurrent part plus a linear part on raw lags).
    """

    def __init__(self, n_features: int, window: int, *, cell: str, units: int, layers: int,
                 dropout: float, ar_order: int = 0) -> None:
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_features, units, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(units, 1)
        self.ar_order = min(int(ar_order), window)
        self.ar = nn.Linear(self.ar_order * n_features, 1) if self.ar_order > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        logit = self.head(self.drop(out[:, -1]))
        if self.ar is not None:
            logit = logit + self.ar(x[:, -self.ar_order:].reshape(x.shape[0], -1))
        return logit


class _CNN1DNet(nn.Module):
    """1-D CNN over the time axis: [Conv1D -> ReLU] x n_conv -> MaxPool -> Dense -> logit.

    Convolutions use 'same' padding so any window W >= 1 works; pooling is skipped when the
    window is shorter than the pool size.
    """

    def __init__(self, n_features: int, window: int, *, filters: int, kernel: int, n_conv: int,
                 pool: int, dense: int, dropout: float, act: str) -> None:
        super().__init__()
        convs: list[nn.Module] = []
        c_in = n_features
        for _ in range(n_conv):
            convs += [_SameConv1d(c_in, filters, kernel), activation(act)]
            c_in = filters
        self.convs = nn.Sequential(*convs)
        self.pool = nn.MaxPool1d(pool) if pool > 1 and window >= pool else nn.Identity()
        w_out = window // pool if isinstance(self.pool, nn.MaxPool1d) else window
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(filters * w_out, dense), activation(act),
                                  nn.Dropout(dropout), nn.Linear(dense, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.convs(x.transpose(1, 2))))


class _SameConv1d(nn.Conv1d):
    """Conv1d with Keras-style 'same' padding (asymmetric for even kernels: extra pad right).

    Pads explicitly instead of torch's ``padding="same"``, which warns and copies for even
    kernel sizes such as MLSTM-FCN's k=8.
    """

    def __init__(self, c_in: int, c_out: int, kernel: int) -> None:
        super().__init__(c_in, c_out, kernel)
        self._pad = ((kernel - 1) // 2, kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, self._pad))


class _SqueezeExcite(nn.Module):
    """Squeeze-and-excitation block (Hu et al. 2018) as used in MLSTM-FCN, reduction 16."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(),
                                nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (n, C, T)
        return x * self.fc(x.mean(dim=2)).unsqueeze(-1)


class _AttentionLSTM(nn.Module):
    """LSTM followed by additive (Bahdanau) attention over its outputs -> context vector.

    Simplification of Karim et al.'s ``AttentionLSTM`` layer, whose cell attends over the
    input sequence at every step and feeds that context into its gates; here attention
    pools the LSTM's output sequence instead (same idea, standard torch LSTM kernel).
    """

    def __init__(self, n_in: int, units: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_in, units, batch_first=True)
        self.proj = nn.Linear(units, units)
        self.score = nn.Linear(units, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)                                       # (n, T, H)
        alpha = torch.softmax(self.score(torch.tanh(self.proj(out))), dim=1)  # (n, T, 1)
        return (alpha * out).sum(dim=1)                             # (n, H)


class _MALSTMFCNNet(nn.Module):
    """Multivariate attention LSTM-FCN (Karim et al. 2019), binary head.

    LSTM branch: dimension shuffle (the LSTM steps over the F variables, each step a
    W-vector — Karim et al.'s choice, which keeps the recurrent part cheap) -> attention
    LSTM -> dropout 0.8. FCN branch over time: Conv1D(128, k8) -> BN -> ReLU -> SE ->
    Conv1D(256, k5) -> BN -> ReLU -> SE -> Conv1D(128, k3) -> BN -> ReLU -> global average
    pooling. Concatenate -> Dense(1) logit. 'same' padding keeps short windows valid.
    """

    def __init__(self, n_features: int, window: int, *, lstm_units: int, filters: tuple[int, int, int],
                 kernels: tuple[int, int, int], lstm_dropout: float, dim_shuffle: bool) -> None:
        super().__init__()
        self.dim_shuffle = dim_shuffle
        self.alstm = _AttentionLSTM(window if dim_shuffle else n_features, lstm_units)
        self.lstm_drop = nn.Dropout(lstm_dropout)
        layers: list[nn.Module] = []
        c_in = n_features
        for i, (c, k) in enumerate(zip(filters, kernels)):
            layers += [_SameConv1d(c_in, c, k), nn.BatchNorm1d(c, eps=1e-3, momentum=0.01),
                       nn.ReLU()]
            if i < len(filters) - 1:
                layers.append(_SqueezeExcite(c))
            c_in = c
        self.fcn = nn.Sequential(*layers)
        self.head = nn.Linear(lstm_units + filters[-1], 1)
        for m in self.fcn.modules():          # Karim et al. use he_uniform conv kernels
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (n, W, F)
        xt = x.transpose(1, 2)                             # (n, F, W)
        h_lstm = self.lstm_drop(self.alstm(xt if self.dim_shuffle else x))
        h_fcn = self.fcn(xt).mean(dim=2)
        return self.head(torch.cat([h_lstm, h_fcn], dim=1))


class _MLPNet(nn.Module):
    """Feed-forward ANN: [Dense -> act -> Dropout] per hidden layer -> Dense(1) logit."""

    def __init__(self, n_features: int, *, hidden: tuple[int, ...], dropout: float, act: str) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = n_features
        for h in hidden:
            layers += [nn.Linear(d, h), activation(act), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BayesLinear(nn.Module):
    """Fully factorised Gaussian variational linear layer (Blundell et al. 2015).

    Weights w ~ q = N(mu, softplus(rho)^2), prior p = N(0, prior_sigma^2). Sampling uses
    the local reparameterisation trick (Kingma et al. 2015): pre-activations are drawn
    from their exact Gaussian under q, which gives lower-variance gradients than sampling
    the weight matrix and is equivalent in distribution per example.
    """

    def __init__(self, d_in: int, d_out: int, *, prior_sigma: float, rho_init: float) -> None:
        super().__init__()
        bound = math.sqrt(6.0 / (d_in + d_out))  # Glorot-uniform means
        self.w_mu = nn.Parameter(torch.empty(d_out, d_in).uniform_(-bound, bound))
        self.w_rho = nn.Parameter(torch.full((d_out, d_in), float(rho_init)))
        self.b_mu = nn.Parameter(torch.zeros(d_out))
        self.b_rho = nn.Parameter(torch.full((d_out,), float(rho_init)))
        self.prior_sigma = float(prior_sigma)

    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """Training-time pass: local reparameterisation (fresh noise per example)."""
        mean = F.linear(x, self.w_mu, self.b_mu)
        if not sample:
            return mean
        var = F.linear(x * x, F.softplus(self.w_rho) ** 2, F.softplus(self.b_rho) ** 2)
        return mean + torch.sqrt(var + 1e-12) * torch.randn_like(mean)

    def sample_params(self, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """One weight/bias draw from q, using ``gen`` (for the posterior predictive)."""
        w = self.w_mu + F.softplus(self.w_rho) * torch.randn(self.w_mu.shape, generator=gen)
        b = self.b_mu + F.softplus(self.b_rho) * torch.randn(self.b_mu.shape, generator=gen)
        return w, b

    def kl(self) -> torch.Tensor:
        """Closed-form KL(q || p) summed over all weights and biases."""
        total = torch.zeros(())
        for mu, rho in ((self.w_mu, self.w_rho), (self.b_mu, self.b_rho)):
            sigma = F.softplus(rho)
            total = total + (math.log(self.prior_sigma) - torch.log(sigma)
                             + (sigma ** 2 + mu ** 2) / (2 * self.prior_sigma ** 2) - 0.5).sum()
        return total


class _BNNNet(nn.Module):
    """Bayesian MLP: BayesLinear -> act per hidden layer -> BayesLinear(1) logit."""

    def __init__(self, n_features: int, *, hidden: tuple[int, ...], act: str, prior_sigma: float,
                 rho_init: float) -> None:
        super().__init__()
        dims = [n_features, *hidden, 1]
        self.layers = nn.ModuleList(_BayesLinear(a, b, prior_sigma=prior_sigma, rho_init=rho_init)
                                    for a, b in zip(dims[:-1], dims[1:]))
        self.act = activation(act)

    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, sample)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x.reshape(x.shape[0])

    def forward_with(self, x: torch.Tensor, params: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """Deterministic pass with one sampled network (``params`` from ``sample_params``)."""
        for i, (w, b) in enumerate(params):
            x = F.linear(x, w, b)
            if i < len(params) - 1:
                x = self.act(x)
        return x.reshape(x.shape[0])

    def kl(self) -> torch.Tensor:
        return sum((layer.kl() for layer in self.layers), torch.zeros(()))


# --------------------------------------------------------------------------------------
# single models (TorchBinaryModel subclasses)
# --------------------------------------------------------------------------------------


class LSTMModel(TorchBinaryModel):
    """Plain LSTM classifier on the market window (Wu et al. 2019's conventional LSTM)."""

    name: ClassVar[str] = "lstm"
    label: ClassVar[str] = "LSTM"
    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "seq"
    citation: ClassVar[str] = f"{_CITE} (Wu et al. 2019; Ortu et al. 2022)"
    _cell: ClassVar[str] = "lstm"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"units": 64, "layers": 1, "dropout": 0.2, **_TRAIN}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"units": [32, 64, 128], "layers": [1, 2], "dropout": [0.0, 0.2, 0.5], **_TRAIN_SPACE}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        return keras_init_(_RNNNet(n_features, window, cell=self._cell, units=int(p["units"]),
                                   layers=int(p["layers"]), dropout=float(p["dropout"]),
                                   ar_order=int(p.get("ar_order", 0))))


class GRUModel(LSTMModel):
    """GRU classifier on the market window (Ye et al. 2022's second base learner)."""

    name = "gru"
    label = "GRU"
    citation = f"{_CITE} (Ye et al. 2022)"
    _cell = "gru"


class LSTMARModel(LSTMModel):
    """LSTM + linear autoregressive term on the last ``ar_order`` rows (Wu et al. 2019).

    Wu et al. couple an LSTM with an AR(2) model; here the AR part is a linear map of the
    last ``ar_order`` (default 2) feature rows added to the LSTM's logit, trained jointly.
    """

    name = "lstm_ar"
    label = "LSTM-AR"
    citation = f"{_CITE} (Wu et al. 2019, LSTM with AR(2))"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**super().default_params(), "ar_order": 2}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**super().search_space(), "ar_order": [1, 2, 3]}


class CNN1DModel(TorchBinaryModel):
    """One-dimensional CNN over the market window (Cavalli & Amoretti 2021).

    Omole & Enke give no layer sizes; this follows the usual 1D-CNN trend-classifier
    layout of the cited work (stacked Conv1D + ReLU, max-pooling, a dense layer, dropout).
    """

    name: ClassVar[str] = "cnn1d"
    label: ClassVar[str] = "1D-CNN"
    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "seq"
    citation: ClassVar[str] = f"{_CITE} (Cavalli & Amoretti 2021)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"filters": 64, "kernel": 3, "n_conv": 2, "pool": 2, "dense": 50, "dropout": 0.3,
                "act": "relu", **_TRAIN}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"filters": [32, 64, 128], "kernel": [2, 3, 5], "n_conv": [1, 2, 3], "dense": [25, 50, 100],
                "dropout": [0.0, 0.3, 0.5], **_TRAIN_SPACE}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        return keras_init_(_CNN1DNet(n_features, window, filters=int(p["filters"]), kernel=int(p["kernel"]),
                                     n_conv=int(p["n_conv"]), pool=int(p["pool"]), dense=int(p["dense"]),
                                     dropout=float(p["dropout"]), act=str(p["act"])))


class MALSTMFCNModel(TorchBinaryModel):
    """Multivariate attention LSTM-FCN (Karim et al. 2019), as compared by Ortu et al. 2022."""

    name: ClassVar[str] = "malstm_fcn"
    label: ClassVar[str] = "MALSTM-FCN"
    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "seq"
    citation: ClassVar[str] = f"{_CITE} (Ortu et al. 2022, MALSTM-FCN of Karim et al. 2019)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"lstm_units": 8, "filters": (128, 256, 128), "kernels": (8, 5, 3), "lstm_dropout": 0.8,
                "dim_shuffle": True, **_TRAIN}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        # Karim et al. grid-search the LSTM cells over {8, 64, 128}.
        return {"lstm_units": [8, 64, 128], "filters": [(128, 256, 128), (64, 128, 64)], **_TRAIN_SPACE}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        net = _MALSTMFCNNet(n_features, window, lstm_units=int(p["lstm_units"]),
                            filters=tuple(int(c) for c in p["filters"]),  # type: ignore[arg-type]
                            kernels=tuple(int(k) for k in p["kernels"]),  # type: ignore[arg-type]
                            lstm_dropout=float(p["lstm_dropout"]), dim_shuffle=bool(p["dim_shuffle"]))
        keras_init_(net.alstm)
        nn.init.xavier_uniform_(net.head.weight)
        nn.init.zeros_(net.head.bias)
        return net


class MLPModel(TorchBinaryModel):
    """ANN / multilayer perceptron on the current feature row."""

    name: ClassVar[str] = "mlp"
    label: ClassVar[str] = "MLP"
    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "tab"
    citation: ClassVar[str] = f"{_CITE} (Derbentsev et al. 2020 ANN; Erfanian et al. 2022; Ortu et al. 2022)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"hidden": (64, 32), "dropout": 0.2, "act": "relu", **_TRAIN}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"hidden": [(32,), (64,), (64, 32), (128, 64)], "dropout": [0.0, 0.2, 0.5],
                "act": ["relu", "tanh"], "weight_decay": [0.0, 1e-4], **_TRAIN_SPACE}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        return keras_init_(_MLPNet(n_features, hidden=tuple(int(h) for h in p["hidden"]),
                                   dropout=float(p["dropout"]), act=str(p["act"])))


# --------------------------------------------------------------------------------------
# Bayesian neural network (Bayes-by-backprop; needs its own ELBO training loop)
# --------------------------------------------------------------------------------------


def _mc_proba(net: _BNNNet, x: torch.Tensor, samples: int, seed: int, batch_size: int = 4096) -> np.ndarray:
    """Posterior-predictive P(1): mean sigmoid output over ``samples`` networks drawn from q.

    Each draw samples a whole weight set (from a dedicated generator seeded with ``seed``)
    and applies it to every row, so a row's prediction depends only on that row — not on
    how many or which other rows are scored with it (local-reparameterisation noise, used
    for training, would tie each row's noise to its position in the batch).
    """
    out = np.zeros(len(x), dtype=np.float64)
    if len(x) == 0:
        return out
    gen = torch.Generator().manual_seed(int(seed))
    net.eval()
    with torch.no_grad():
        for _ in range(max(1, samples)):
            params = [layer.sample_params(gen) for layer in net.layers]
            for s in range(0, len(x), batch_size):
                out[s:s + batch_size] += torch.sigmoid(net.forward_with(x[s:s + batch_size], params).double()).numpy()
    return out / max(1, samples)


def _bce_np(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))


class BNNModel(Model):
    """Bayesian neural network trained with Bayes-by-backprop (Blundell et al. 2015).

    Why Bayes-by-backprop rather than MC-dropout: Jang & Lee (2018) use a BNN with an
    explicit prior over the weights and a posterior inferred from data; Bayes-by-backprop
    is exactly that (a factorised Gaussian variational posterior, Gaussian prior, ELBO
    objective), whereas MC-dropout is a dropout network reinterpreted post hoc. It also
    keeps ``bnn`` genuinely different from ``mlp`` (which already uses dropout).

    Objective per mini-batch: mean BCE + ``kl_weight`` * KL(q||p) / n_train (the ELBO
    scaled per example; ``kl_weight`` < 1 is a "tempered" posterior, exposed for search).
    Early stopping on the validation log loss of the MC posterior predictive
    (``val_samples`` draws), best variational parameters restored. Prediction averages
    ``mc_samples`` whole-network draws from q (seeded), so each row's P(Up) is a
    deterministic function of that row alone. The cited study regresses prices; here it classifies.
    """

    name: ClassVar[str] = "bnn"
    label: ClassVar[str] = "BNN (Bayes-by-backprop)"
    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "tab"
    stochastic: ClassVar[bool] = True
    citation: ClassVar[str] = f"{_CITE} (Jang & Lee 2018)"

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.net_: _BNNNet | None = None
        self.seed_: int = 0
        self.info_: dict[str, Any] = {}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"hidden": (32,), "act": "relu", "prior_sigma": 1.0, "rho_init": -4.0, "kl_weight": 1.0,
                "mc_samples": 100, "val_samples": 10, "lr": 3e-3, "batch_size": 64, "max_epochs": 200,
                "patience": 20}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"hidden": [(16,), (32,), (64,), (32, 16)], "prior_sigma": [0.1, 0.5, 1.0],
                "kl_weight": [0.1, 1.0], "lr": [1e-3, 3e-3], "batch_size": [32, 64]}

    def fit(self, train: Split, valid: Split | None, seed: int) -> "BNNModel":
        p = self.params
        t_start = time.perf_counter()
        xtr, ytr = _to_tensor(train.X_tab), torch.as_tensor(np.asarray(train.y, dtype=np.float32))
        if valid is not None and len(valid) > 0:
            xva, yva = _to_tensor(valid.X_tab), np.asarray(valid.y, dtype=np.float64)
        elif len(ytr) >= 10:  # chronological fallback, as train_binary does
            n_va = int(math.ceil(0.1 * len(ytr)))
            xva, yva = xtr[-n_va:], ytr[-n_va:].numpy().astype(np.float64)
            xtr, ytr = xtr[:-n_va], ytr[:-n_va]
        else:
            xva, yva = xtr[:0], np.zeros(0)
        n = len(ytr)
        self.seed_ = int(seed)
        bs = max(2, int(p["batch_size"]))
        kl_scale = float(p["kl_weight"]) / max(n, 1)
        history: list[float] = []
        best, best_epoch = math.inf, 0
        loss = torch.zeros(())
        with single_thread():
            seed_everything(seed)
            net = _BNNNet(train.n_features, hidden=tuple(int(h) for h in p["hidden"]), act=str(p["act"]),
                          prior_sigma=float(p["prior_sigma"]), rho_init=float(p["rho_init"]))
            best_state = copy.deepcopy(net.state_dict())
            opt = torch.optim.Adam(net.parameters(), lr=float(p["lr"]))
            gen = torch.Generator().manual_seed(int(seed))
            for epoch in range(1, int(p["max_epochs"]) + 1):
                net.train()
                for idx in torch.randperm(n, generator=gen).split(bs):
                    opt.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(net(xtr[idx]), ytr[idx]) + kl_scale * net.kl()
                    loss.backward()
                    opt.step()
                if len(yva):
                    vloss = _bce_np(_mc_proba(net, xva, int(p["val_samples"]), seed + epoch), yva)
                else:
                    vloss = float(loss.detach())
                history.append(vloss)
                if vloss < best:
                    best, best_epoch, best_state = vloss, epoch, copy.deepcopy(net.state_dict())
                elif epoch - best_epoch >= int(p["patience"]):
                    break
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        with torch.no_grad():
            mean_sigma = float(torch.cat([F.softplus(l.w_rho).flatten() for l in net.layers]).mean())
        self.info_ = {"epochs_run": len(history), "best_epoch": best_epoch, "best_valid_loss": best,
                      "valid_loss": history, "mean_posterior_sigma": mean_sigma,
                      "fit_seconds": time.perf_counter() - t_start, "n_train": n,
                      "n_params": int(sum(q.numel() for q in net.parameters()))}
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("bnn: predict_proba called before fit")
        with single_thread():
            prob = _mc_proba(self.net_, _to_tensor(split.X_tab), int(self.params["mc_samples"]),
                             self.seed_ + 10_000)
        return np.clip(np.nan_to_num(prob, nan=0.5), 0.0, 1.0)

    def train_info(self) -> dict[str, Any]:
        return dict(self.info_)


# --------------------------------------------------------------------------------------
# LSTM + GRU ensembles (Ye et al. 2022)
# --------------------------------------------------------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _meta_fit(P: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression | None:
    """Logistic-regression meta-learner on base-model logits; None if y has one class."""
    if len(np.unique(y)) < 2:
        return None
    return LogisticRegression(C=C, max_iter=1000).fit(_logit(P), y)


class _LSTMGRUEnsemble(Model):
    """Shared plumbing: LSTM and GRU base learners with identical hyperparameters."""

    family: ClassVar[str] = "lit_dl"
    kind: ClassVar[str] = "seq"
    citation: ClassVar[str] = f"{_CITE} (Ye et al. 2022)"
    _BASES: ClassVar[tuple[type[LSTMModel], ...]] = (LSTMModel, GRUModel)

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.bases_: list[LSTMModel] = []
        self.meta_: LogisticRegression | None = None
        self.info_: dict[str, Any] = {}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return LSTMModel.default_params()

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return LSTMModel.search_space()

    def _base_params(self) -> dict[str, Any]:
        keys = LSTMModel.default_params()
        return {k: v for k, v in self.params.items() if k in keys}

    def _fit_bases(self, train: Split, valid: Split | None, seed: int) -> list[LSTMModel]:
        return [cls(**self._base_params()).fit(train, valid, seed) for cls in self._BASES]

    @staticmethod
    def _base_proba(bases: list[LSTMModel], split: Split) -> np.ndarray:
        """(n, n_bases) matrix of base-model P(Up)."""
        return np.column_stack([b.predict_proba(split) for b in bases])

    def _combine(self, P: np.ndarray) -> np.ndarray:
        if self.meta_ is None:
            return P.mean(axis=1)
        return self.meta_.predict_proba(_logit(P))[:, 1]

    def predict_proba(self, split: Split) -> np.ndarray:
        if not self.bases_:
            raise RuntimeError(f"{self.name}: predict_proba called before fit")
        p = self._combine(self._base_proba(self.bases_, split))
        return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)

    def train_info(self) -> dict[str, Any]:
        return dict(self.info_)

    def _base_info(self) -> dict[str, Any]:
        return {b.name: {k: v for k, v in b.train_info().items() if k not in ("train_loss", "valid_loss")}
                for b in self.bases_}

    def _meta_info(self) -> dict[str, Any]:
        if self.meta_ is None:
            return {"meta": "mean (fallback)"}
        return {"meta_coef": self.meta_.coef_.ravel().tolist(), "meta_intercept": float(self.meta_.intercept_[0])}


class AvgLSTMGRU(_LSTMGRUEnsemble):
    """Average ensemble: mean of the LSTM's and GRU's P(Up)."""

    name = "avg_lstm_gru"
    label = "Avg(LSTM, GRU)"
    citation = f"{_CITE} (Ye et al. 2022, average ensemble)"

    def fit(self, train: Split, valid: Split | None, seed: int) -> "AvgLSTMGRU":
        self.bases_ = self._fit_bases(train, valid, seed)
        self.meta_ = None
        self.info_ = {"bases": self._base_info()}
        return self


class BlendLSTMGRU(_LSTMGRUEnsemble):
    """Blending ensemble: bases fitted on the first part of train, meta-learner on the holdout.

    The last ``blend_frac`` of the training split (chronologically) is held out; LSTM and
    GRU are trained on the rest (early stopping on ``valid``), and a logistic-regression
    meta-learner is fitted on their holdout predictions. As in classic blending, the bases
    are not refitted on the holdout. With fewer than ``min_holdout`` holdout samples (or a
    one-class holdout) it falls back to averaging bases fitted on the whole training split.
    """

    name = "blend_lstm_gru"
    label = "Blend(LSTM, GRU)"
    citation = f"{_CITE} (Ye et al. 2022, blending ensemble)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**super().default_params(), "blend_frac": 0.2, "meta_C": 1.0, "min_holdout": 20}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**super().search_space(), "blend_frac": [0.15, 0.2, 0.3]}

    def fit(self, train: Split, valid: Split | None, seed: int) -> "BlendLSTMGRU":
        n = len(train)
        n_hold = int(round(n * float(self.params["blend_frac"])))
        if n_hold < int(self.params["min_holdout"]) or n - n_hold < 10:
            self.bases_ = self._fit_bases(train, valid, seed)
            self.meta_ = None
        else:
            cut = n - n_hold
            fit_part, hold = train.subset(np.arange(cut)), train.subset(np.arange(cut, n))
            self.bases_ = self._fit_bases(fit_part, valid, seed)
            self.meta_ = _meta_fit(self._base_proba(self.bases_, hold), hold.y, float(self.params["meta_C"]))
            if self.meta_ is None:  # one-class holdout: plain average, but of bases fitted on all of train
                self.bases_ = self._fit_bases(train, valid, seed)
        self.info_ = {"bases": self._base_info(), "n_holdout": n_hold if self.meta_ is not None else 0,
                      **self._meta_info()}
        return self


class StackLSTMGRU(_LSTMGRUEnsemble):
    """Stacking ensemble (Ye et al. 2022) with time-ordered out-of-fold predictions.

    The training split is cut into ``n_folds + 1`` consecutive blocks. For fold j the
    LSTM and GRU are trained on blocks 0..j-1 (early stopping on the last 10% of those —
    never on later data) and predict block j; the out-of-fold predictions of blocks
    1..n_folds train a logistic-regression meta-learner. The bases are then refitted on
    the whole training split (early stopping on ``valid``) for prediction. Costs
    2·(n_folds + 1) base fits. Too little data -> falls back to averaging.
    """

    name = "stack_lstm_gru"
    label = "Stack(LSTM, GRU)"
    citation = f"{_CITE} (Ye et al. 2022, stacking ensemble)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**super().default_params(), "n_folds": 3, "meta_C": 1.0, "min_block": 20}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**super().search_space(), "n_folds": [2, 3, 4]}

    def fit(self, train: Split, valid: Split | None, seed: int) -> "StackLSTMGRU":
        n, k = len(train), int(self.params["n_folds"])
        blocks = np.array_split(np.arange(n), k + 1)
        oof_P: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        if k >= 1 and min(len(b) for b in blocks) >= int(self.params["min_block"]):
            for j in range(1, k + 1):
                past = np.concatenate(blocks[:j])
                fold_bases = self._fit_bases(train.subset(past), None, seed + 1000 * j)
                held = train.subset(blocks[j])
                oof_P.append(self._base_proba(fold_bases, held))
                oof_y.append(held.y)
        self.meta_ = (_meta_fit(np.vstack(oof_P), np.concatenate(oof_y), float(self.params["meta_C"]))
                      if oof_P else None)
        self.bases_ = self._fit_bases(train, valid, seed)
        self.info_ = {"bases": self._base_info(), "n_oof": int(sum(len(y) for y in oof_y)),
                      **self._meta_info()}
        return self


MODELS: dict[str, type[Model]] = {
    cls.name: cls
    for cls in (LSTMModel, LSTMARModel, CNN1DModel, GRUModel, StackLSTMGRU, AvgLSTMGRU, BlendLSTMGRU,
                MALSTMFCNModel, MLPModel, BNNModel)
}
