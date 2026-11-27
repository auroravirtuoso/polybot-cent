"""The paper's three deep models (Omole & Enke 2024, § "Deep learning models"), in PyTorch.

* ``cnn_lstm`` — Conv1D(64, k3, ReLU) → BN → AvgPool(1) → Dropout .5 → LSTM128 → BN →
  Dropout .5 → LSTM80 → BN → Dropout .5 → Dense1 sigmoid (paper Fig. 2).
* ``lstnet`` — CNN branch Conv1D(128,k3) → Conv1D(64,k3) → TimeDistributed Dense 64/32/1 →
  GlobalAveragePooling1D; LSTM branch LSTM256 → LSTM128 → TD Dense 64/32/1 → GAP; AR branch
  TD Dense 64/32/1 over the raw inputs → GAP; the three (n, 1) outputs are added → Dense64 →
  Dropout .5 → Dense32 → Dropout .5 → Dense1 sigmoid (paper Fig. 3).
* ``tcn`` — TCN(64 filters, k3, dilations 1,2,4,8, ReLU, return_sequences) → Dropout .5 →
  TCN(64, k3, dilations 1,2,4,8,16, last step) → Dropout .5 → Dense1 sigmoid (paper Fig. 4),
  with ``keras-tcn`` semantics (Bai et al. 2018 residual blocks, see :class:`TCN`).

Input: ``Split.X_seq`` of shape (n, W, F), oldest step first. All models output a logit;
the sigmoid is applied by :func:`~polylab.models._torch_common.predict_binary` (training
uses BCE-with-logits — identical to sigmoid + BCE). Training (SPEC §5): Adam, BCE,
batch 64, ≤100 epochs, early stopping on the validation loss (patience 10) with best-weights
restore, single CPU thread.

Translation notes (Keras → PyTorch), applied consistently:

* Keras ``BatchNormalization`` normalises the last (feature) axis; after a sequence layer
  that is per channel over batch × time — :class:`SeqBatchNorm`. Keras defaults
  (momentum 0.99, eps 1e-3) via ``KERAS_BN``.
* Initialisation: Keras defaults (Glorot-uniform kernels, orthogonal recurrent kernels,
  zero biases, LSTM forget bias 1) via ``keras_init_``; TCN convolutions use He-normal,
  keras-tcn's default.
* Convolution padding is not stated in the paper. CNN–LSTM/LSTNet default to ``'same'``
  (length-preserving), because with the paper's own smallest window (W=3) two stacked
  ``'valid'`` k=3 convolutions (LSTNet) would produce a negative length. ``'valid'`` (Keras'
  default) is selectable via ``padding='valid'``; too-short inputs are then left-padded with
  zeros just enough to produce one output step. The TCN is causal, as keras-tcn.
* ``AveragePooling1D(pool_size=1)`` is the identity; kept (``pool_size`` param) for fidelity.
* The paper says LSTNet uses "a combination of ReLU, TanH and linear activations" without
  the exact map. Here: convolutions and hidden TD-dense layers use ``activation`` (ReLU),
  LSTMs tanh, the 1-unit TD heads are linear, and the AR branch is entirely linear
  (``ar_activation='linear'``) so that it stays an autoregressive (linear) component as in
  Lai et al. (2018).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn

from ._torch_common import KERAS_BN, TorchBinaryModel, activation, keras_init_

_PAPER = "Omole & Enke 2024, § Deep learning models"

#: Random-search candidates shared by the three models. The paper (§ Hyperparameter tuning)
#: tunes "learning rate, batch size, epoch count, dropout coefficient, LSTM units, CNN
#: filter dimensions, convolutional kernel dimensions, and activation functions" but does
#: not publish the ranges; these are modest, conventional ranges around its defaults.
_COMMON_SPACE: dict[str, list[Any]] = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3],
    "batch_size": [32, 64, 128],
    "max_epochs": [50, 100, 150],
    "dropout": [0.2, 0.3, 0.4, 0.5],
    "kernel_size": [2, 3, 5],
    "activation": ["relu", "tanh", "elu"],
}

_TRAIN_DEFAULTS: dict[str, Any] = {"lr": 1e-3, "batch_size": 64, "max_epochs": 100,
                                   "patience": 10, "weight_decay": 0.0}


# --------------------------------------------------------------------------- building blocks
class KerasConv1d(nn.Module):
    """Conv1D on (N, C, T) with Keras padding modes 'same' | 'valid' | 'causal'.

    'valid' left-pads with zeros only when the input is shorter than the receptive field
    ``(k-1)·d + 1`` (so tiny windows yield one output step instead of an error).
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, padding: str = "same",
                 dilation: int = 1) -> None:
        super().__init__()
        if padding not in ("same", "valid", "causal"):
            raise ValueError(f"padding must be 'same', 'valid' or 'causal', got {padding!r}")
        self.padding = padding
        self.span = (kernel_size - 1) * dilation      # receptive field − 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation,
                              padding="same" if padding == "same" else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding == "causal":
            x = nn.functional.pad(x, (self.span, 0))
        elif self.padding == "valid" and x.shape[-1] <= self.span:
            x = nn.functional.pad(x, (self.span + 1 - x.shape[-1], 0))
        return self.conv(x)


class SeqBatchNorm(nn.Module):
    """Keras ``BatchNormalization`` on a (N, T, C) sequence: per channel over batch × time."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(channels, **KERAS_BN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class KerasLSTM(nn.Module):
    """LSTM wrapper: ``return_sequences=True`` → (N, T, H); False → last hidden state (N, H)."""

    def __init__(self, in_size: int, hidden: int, return_sequences: bool) -> None:
        super().__init__()
        self.lstm = nn.LSTM(in_size, hidden, batch_first=True)
        self.return_sequences = return_sequences

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return out if self.return_sequences else out[:, -1, :]


def _td_dense_head(in_f: int, units: Sequence[int], act: str, final_act: str = "linear") -> nn.Sequential:
    """TimeDistributed Dense stack (nn.Linear acts on the last axis, i.e. per time step)."""
    layers: list[nn.Module] = []
    for i, u in enumerate(units):
        layers += [nn.Linear(in_f, u), activation(act if i < len(units) - 1 else final_act)]
        in_f = u
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- CNN–LSTM
class CNNLSTMNet(nn.Module):
    """Paper Fig. 2. Input (N, T, F) → logit (N,)."""

    def __init__(self, n_features: int, filters: int = 64, kernel_size: int = 3,
                 activation_name: str = "relu", pool_size: int = 1, lstm1_units: int = 128,
                 lstm2_units: int = 80, dropout: float = 0.5, padding: str = "same") -> None:
        super().__init__()
        self.conv = KerasConv1d(n_features, filters, kernel_size, padding)
        self.act = activation(activation_name)
        self.bn0 = nn.BatchNorm1d(filters, **KERAS_BN)
        self.pool_size = max(1, int(pool_size))
        self.drop0 = nn.Dropout(dropout)
        self.lstm1 = KerasLSTM(filters, lstm1_units, return_sequences=True)
        self.bn1 = SeqBatchNorm(lstm1_units)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = KerasLSTM(lstm1_units, lstm2_units, return_sequences=False)
        self.bn2 = nn.BatchNorm1d(lstm2_units, **KERAS_BN)
        self.drop2 = nn.Dropout(dropout)
        self.out = nn.Linear(lstm2_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn0(self.act(self.conv(x.transpose(1, 2))))          # (N, C, T')
        k = min(self.pool_size, h.shape[-1])                            # AveragePooling1D, 'valid'
        h = nn.functional.avg_pool1d(h, k, k) if k > 1 else h           # pool_size=1: identity
        h = self.drop0(h).transpose(1, 2)                               # (N, T', C)
        h = self.drop1(self.bn1(self.lstm1(h)))
        h = self.drop2(self.bn2(self.lstm2(h)))
        return self.out(h).squeeze(-1)


# --------------------------------------------------------------------------- LSTNet
class LSTNetNet(nn.Module):
    """Paper Fig. 3 (CNN + LSTM + AR branches, summed). Input (N, T, F) → logit (N,)."""

    def __init__(self, n_features: int, filters1: int = 128, filters2: int = 64,
                 kernel_size: int = 3, lstm1_units: int = 256, lstm2_units: int = 128,
                 activation_name: str = "relu", ar_activation: str = "linear",
                 dropout: float = 0.5, padding: str = "same") -> None:
        super().__init__()
        act = activation_name
        self.cnn = nn.ModuleList([KerasConv1d(n_features, filters1, kernel_size, padding),
                                  KerasConv1d(filters1, filters2, kernel_size, padding)])
        self.cnn_act = nn.ModuleList([activation(act), activation(act)])
        self.cnn_head = _td_dense_head(filters2, (64, 32, 1), act)
        self.lstm = nn.Sequential(KerasLSTM(n_features, lstm1_units, True),
                                  KerasLSTM(lstm1_units, lstm2_units, True))
        self.lstm_head = _td_dense_head(lstm2_units, (64, 32, 1), act)
        self.ar = _td_dense_head(n_features, (64, 32, 1), ar_activation)
        self.top = nn.Sequential(nn.Linear(1, 64), activation(act), nn.Dropout(dropout),
                                 nn.Linear(64, 32), activation(act), nn.Dropout(dropout),
                                 nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        for conv, act in zip(self.cnn, self.cnn_act):
            h = act(conv(h))
        c = self.cnn_head(h.transpose(1, 2)).mean(dim=1)               # GAP over time → (N, 1)
        r = self.lstm_head(self.lstm(x)).mean(dim=1)
        a = self.ar(x).mean(dim=1)
        return self.top(c + r + a).squeeze(-1)


# --------------------------------------------------------------------------- TCN
class ResidualBlock(nn.Module):
    """keras-tcn ``ResidualBlock`` (Bai et al. 2018) on (N, C, T).

    2 × [causal dilated Conv1D → activation → SpatialDropout1D]; the input is matched by a
    1×1 conv when channel counts differ. Returns ``(activation(input + branch), branch)``;
    the second element is the skip-connection output.
    """

    def __init__(self, in_ch: int, filters: int, kernel_size: int, dilation: int,
                 activation_name: str, dropout_rate: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(2):
            layers += [KerasConv1d(in_ch if i == 0 else filters, filters, kernel_size, "causal", dilation),
                       activation(activation_name), nn.Dropout1d(dropout_rate)]
        self.branch = nn.Sequential(*layers)
        self.match = nn.Conv1d(in_ch, filters, 1) if in_ch != filters else nn.Identity()
        self.final_act = activation(activation_name)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.branch(x)
        return self.final_act(self.match(x) + b), b


class TCN(nn.Module):
    """keras-tcn ``TCN`` layer (nb_stacks=1, padding='causal', use_skip_connections=True).

    Input/output (N, T, C). Output = sum of the residual blocks' skip outputs (keras-tcn
    semantics); ``return_sequences=False`` keeps only the last time step → (N, filters).
    """

    def __init__(self, in_ch: int, filters: int = 64, kernel_size: int = 3,
                 dilations: Sequence[int] = (1, 2, 4, 8), activation_name: str = "relu",
                 dropout_rate: float = 0.0, return_sequences: bool = False,
                 use_skip_connections: bool = True) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for i, d in enumerate(dilations):
            self.blocks.append(ResidualBlock(in_ch if i == 0 else filters, filters, kernel_size,
                                             int(d), activation_name, dropout_rate))
        self.return_sequences = return_sequences
        self.use_skip_connections = use_skip_connections
        self.receptive_field = 1 + 2 * (kernel_size - 1) * int(sum(dilations))

    def reset_parameters_he(self) -> None:
        """keras-tcn initialises its convolutions with He-normal kernels and zero biases.

        Keras' ``he_normal`` is a normal truncated at ±2σ whose σ is inflated by
        1/0.8796 so that the variance stays 2/fan_in (fan_in = in_channels · kernel_size).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                fan_in = m.in_channels * m.kernel_size[0]
                std = math.sqrt(2.0 / fan_in) / 0.87962566103423978
                nn.init.trunc_normal_(m.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        skips: list[torch.Tensor] = []
        for block in self.blocks:
            h, s = block(h)
            skips.append(s)
        if self.use_skip_connections:
            h = torch.stack(skips).sum(dim=0)
        h = h.transpose(1, 2)                                           # (N, T, C)
        return h if self.return_sequences else h[:, -1, :]


class TCNNet(nn.Module):
    """Paper Fig. 4. Input (N, T, F) → logit (N,)."""

    def __init__(self, n_features: int, filters: int = 64, kernel_size: int = 3,
                 dilations1: Sequence[int] = (1, 2, 4, 8),
                 dilations2: Sequence[int] = (1, 2, 4, 8, 16), activation_name: str = "relu",
                 dropout: float = 0.5, tcn_dropout: float = 0.0,
                 use_skip_connections: bool = True) -> None:
        super().__init__()
        self.tcn1 = TCN(n_features, filters, kernel_size, dilations1, activation_name,
                        tcn_dropout, return_sequences=True, use_skip_connections=use_skip_connections)
        self.drop1 = nn.Dropout(dropout)
        self.tcn2 = TCN(filters, filters, kernel_size, dilations2, activation_name,
                        tcn_dropout, return_sequences=False, use_skip_connections=use_skip_connections)
        self.drop2 = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.tcn1(x))
        h = self.drop2(self.tcn2(h))
        return self.out(h).squeeze(-1)


# --------------------------------------------------------------------------- Model classes
class CNNLSTM(TorchBinaryModel):
    """CNN–LSTM (paper's best model with Boruta features)."""

    name = "cnn_lstm"
    label = "CNN–LSTM"
    family = "paper"
    kind = "seq"
    citation = f"{_PAPER} — CNN–LSTM (Fig. 2; Lu et al. 2020)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**_TRAIN_DEFAULTS, "filters": 64, "kernel_size": 3, "activation": "relu",
                "pool_size": 1, "lstm1_units": 128, "lstm2_units": 80, "dropout": 0.5,
                "padding": "same"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**_COMMON_SPACE, "filters": [32, 64, 128], "lstm1_units": [64, 128, 256],
                "lstm2_units": [40, 80, 128]}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        return keras_init_(CNNLSTMNet(
            n_features, filters=int(p["filters"]), kernel_size=int(p["kernel_size"]),
            activation_name=p["activation"], pool_size=int(p["pool_size"]),
            lstm1_units=int(p["lstm1_units"]), lstm2_units=int(p["lstm2_units"]),
            dropout=float(p["dropout"]), padding=p["padding"]))


class LSTNet(TorchBinaryModel):
    """LSTNet: CNN + LSTM + AR components (Lai et al. 2018) as configured in the paper."""

    name = "lstnet"
    label = "LSTNet"
    family = "paper"
    kind = "seq"
    citation = f"{_PAPER} — LSTNet (Fig. 3; Lai et al. 2018, Ouyang et al. 2022)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**_TRAIN_DEFAULTS, "filters1": 128, "filters2": 64, "kernel_size": 3,
                "lstm1_units": 256, "lstm2_units": 128, "activation": "relu",
                "ar_activation": "linear", "dropout": 0.5, "padding": "same"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**_COMMON_SPACE, "filters1": [64, 128, 256], "filters2": [32, 64, 128],
                "lstm1_units": [128, 256], "lstm2_units": [64, 128]}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        return keras_init_(LSTNetNet(
            n_features, filters1=int(p["filters1"]), filters2=int(p["filters2"]),
            kernel_size=int(p["kernel_size"]), lstm1_units=int(p["lstm1_units"]),
            lstm2_units=int(p["lstm2_units"]), activation_name=p["activation"],
            ar_activation=p["ar_activation"], dropout=float(p["dropout"]), padding=p["padding"]))


class TCNModel(TorchBinaryModel):
    """Temporal convolutional network, two stacked keras-tcn layers (Bai et al. 2018)."""

    name = "tcn"
    label = "TCN"
    family = "paper"
    kind = "seq"
    citation = f"{_PAPER} — TCN (Fig. 4; Bai et al. 2018)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {**_TRAIN_DEFAULTS, "filters": 64, "kernel_size": 3, "dilations1": [1, 2, 4, 8],
                "dilations2": [1, 2, 4, 8, 16], "activation": "relu", "dropout": 0.5,
                "tcn_dropout": 0.0, "use_skip_connections": True}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {**_COMMON_SPACE, "filters": [32, 64, 128]}

    def build(self, n_features: int, window: int) -> nn.Module:
        p = self.params
        net = keras_init_(TCNNet(
            n_features, filters=int(p["filters"]), kernel_size=int(p["kernel_size"]),
            dilations1=tuple(p["dilations1"]), dilations2=tuple(p["dilations2"]),
            activation_name=p["activation"], dropout=float(p["dropout"]),
            tcn_dropout=float(p["tcn_dropout"]),
            use_skip_connections=bool(p["use_skip_connections"])))
        net.tcn1.reset_parameters_he()
        net.tcn2.reset_parameters_he()
        return net


MODELS: dict[str, type[TorchBinaryModel]] = {"cnn_lstm": CNNLSTM, "lstnet": LSTNet, "tcn": TCNModel}
