"""Tests for the paper's deep models (polylab.models.dl_paper) and _torch_common."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from polylab.models import _torch_common as tc
from polylab.models.base import Model, Split, make_sequences
from polylab.models.dl_paper import MODELS, TCN, KerasConv1d

NAMES = sorted(MODELS)


def make_split(X: np.ndarray, y: np.ndarray, window: int) -> Split:
    """A Split built from (n, F) rows in time order."""
    n, f = X.shape
    return Split(
        X_tab=X.astype(np.float32), X_seq=make_sequences(X.astype(np.float32), window),
        y=y.astype(int), ret_bp=np.zeros(n), price_hist=np.full((n, 120), 1e5),
        ptb=np.full(n, 1e5), mkt_p_up=np.full(n, 0.5), feature_names=[f"f_{i}" for i in range(f)],
        ids=np.arange(n, dtype=np.int64) * 300,
    )


def pattern_data(n: int, f: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """y_i depends on PAST rows only (lags 1 and 2 of feature 0): needs the sequence."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f))
    lag1 = np.r_[0.0, X[:-1, 0]]
    lag2 = np.r_[0.0, 0.0, X[:-2, 0]]
    y = (lag1 + lag2 > 0).astype(int)
    return X, y


def test_registry_contract() -> None:
    assert set(MODELS) == {"cnn_lstm", "lstnet", "tcn"}
    for key, cls in MODELS.items():
        assert issubclass(cls, Model)
        assert cls.name == key and cls.family == "paper" and cls.kind == "seq" and cls.citation
        p = cls.default_params()
        assert p["dropout"] == 0.5 and p["lr"] == 1e-3 and p["batch_size"] == 64
        space = cls.search_space()
        for hp in ("lr", "batch_size", "max_epochs", "dropout", "kernel_size", "activation"):
            assert space[hp], hp
        assert any("filters" in k for k in space)


def test_paper_defaults() -> None:
    p = MODELS["cnn_lstm"].default_params()
    assert (p["filters"], p["kernel_size"], p["lstm1_units"], p["lstm2_units"], p["pool_size"]) == (64, 3, 128, 80, 1)
    p = MODELS["lstnet"].default_params()
    assert (p["filters1"], p["filters2"], p["lstm1_units"], p["lstm2_units"]) == (128, 64, 256, 128)
    p = MODELS["tcn"].default_params()
    assert p["filters"] == 64 and list(p["dilations1"]) == [1, 2, 4, 8] and list(p["dilations2"]) == [1, 2, 4, 8, 16]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("window,n_feat", [(3, 1), (3, 90), (7, 26), (30, 1), (30, 90), (7, 1)])
def test_shapes(name: str, window: int, n_feat: int) -> None:
    X, y = pattern_data(80, n_feat, seed=1)
    tr, va, te = (make_split(X, y, window).subset(np.arange(a, b)) for a, b in [(0, 50), (50, 64), (64, 80)])
    m = MODELS[name](max_epochs=2)
    m.fit(tr, va, seed=0)
    p = m.predict_proba(te)
    assert p.shape == (16,) and p.dtype == np.float64
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    info = m.train_info()
    assert info["epochs_run"] == 2 and info["n_params"] > 0


@pytest.mark.parametrize("name", ["cnn_lstm", "lstnet"])
def test_valid_padding_tiny_window(name: str) -> None:
    X, y = pattern_data(40, 5, seed=2)
    s = make_split(X, y, 3)
    m = MODELS[name](padding="valid", max_epochs=1)
    m.fit(s.subset(np.arange(30)), s.subset(np.arange(30, 40)), seed=0)
    assert m.predict_proba(s).shape == (40,)


@pytest.mark.parametrize("name", NAMES)
def test_learns_sequence_pattern(name: str) -> None:
    X, y = pattern_data(1000, 4, seed=3)
    s = make_split(X, y, 7)
    tr, va, te = s.subset(np.arange(0, 720)), s.subset(np.arange(720, 800)), s.subset(np.arange(800, 1000))
    m = MODELS[name](max_epochs=25, patience=6)
    m.fit(tr, va, seed=0)
    acc = float(np.mean((m.predict_proba(te) >= 0.5) == te.y))
    assert acc > 0.75, f"{name}: test accuracy {acc:.3f}"


@pytest.mark.parametrize("name", NAMES)
def test_seed_determinism(name: str) -> None:
    X, y = pattern_data(200, 6, seed=4)
    s = make_split(X, y, 5)
    tr, va = s.subset(np.arange(150)), s.subset(np.arange(150, 200))
    p = [MODELS[name](max_epochs=3).fit(tr, va, seed=sd).predict_proba(s) for sd in (7, 7, 8)]
    np.testing.assert_array_equal(p[0], p[1])
    assert not np.array_equal(p[0], p[2])


def test_tcn_is_causal() -> None:
    """Changing late time steps must not change TCN outputs at earlier steps."""
    torch.manual_seed(0)
    tcn = TCN(3, 8, 3, (1, 2, 4), return_sequences=True).eval()
    x = torch.randn(2, 10, 3)
    x2 = x.clone()
    x2[:, 6:] += 5.0
    with torch.no_grad():
        a, b = tcn(x), tcn(x2)
    torch.testing.assert_close(a[:, :6], b[:, :6])
    assert not torch.allclose(a[:, 6:], b[:, 6:])
    assert tcn.receptive_field == 1 + 2 * 2 * 7


def test_keras_conv_padding_lengths() -> None:
    x = torch.randn(2, 4, 3)
    assert KerasConv1d(4, 5, 3, "same")(x).shape == (2, 5, 3)
    assert KerasConv1d(4, 5, 3, "causal", dilation=4)(x).shape == (2, 5, 3)
    assert KerasConv1d(4, 5, 5, "valid")(x).shape == (2, 5, 1)
    assert KerasConv1d(4, 5, 3, "valid")(torch.randn(2, 4, 9)).shape == (2, 5, 7)


def test_train_binary_early_stopping_restores_best() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5)).astype(np.float32)
    y = rng.integers(0, 2, 300)                            # pure noise -> overfits, stops early
    tc.seed_everything(0)
    net = tc.keras_init_(torch.nn.Sequential(torch.nn.Linear(5, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)))
    info = tc.train_binary(net, X[:200], y[:200], X[200:], y[200:], seed=0, lr=1e-2,
                           max_epochs=200, patience=5)
    assert info["stopped_early"] and info["epochs_run"] == info["best_epoch"] + 5
    assert info["best_valid_loss"] == pytest.approx(min(info["valid_loss"]))
    # the module holds the best weights: its validation loss equals the best one
    p = tc.predict_binary(net, X[200:])
    bce = -np.mean(y[200:] * np.log(p) + (1 - y[200:]) * np.log(1 - p))
    assert bce == pytest.approx(info["best_valid_loss"], rel=1e-4)


def test_train_binary_fallback_valid_and_multi_input() -> None:
    class Two(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = torch.nn.Linear(3, 1), torch.nn.Linear(2, 1)

        def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
            return self.a(xa) + self.b(xb)

    rng = np.random.default_rng(1)
    xa, xb = rng.standard_normal((100, 3)), rng.standard_normal((100, 2))
    y = (xa[:, 0] + xb[:, 1] > 0).astype(int)
    tc.seed_everything(0)
    net = Two()
    info = tc.train_binary(net, (xa, xb), y, seed=0, max_epochs=5)
    assert info["n_train"] == 90 and info["n_valid"] == 10
    assert tc.predict_binary(net, (xa, xb)).shape == (100,)
    # MC dropout path is reproducible and returns valid probabilities
    tc.seed_everything(0)
    drop = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))
    p1 = tc.predict_binary(drop, xa, mc_samples=10, seed=3)
    p2 = tc.predict_binary(drop, xa, mc_samples=10, seed=3)
    np.testing.assert_array_equal(p1, p2)
    assert not drop.training


def test_thread_count_restored() -> None:
    before = torch.get_num_threads()
    with tc.single_thread():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("name", NAMES)
def test_fit_time_realistic_size(name: str, record_property: pytest.RecordProperty) -> None:
    """1,700 samples × W=7 × F=30 with the paper's defaults, 2 epochs (time is printed)."""
    X, y = pattern_data(1700, 30, seed=5)
    s = make_split(X, y, 7)
    tr, va = s.subset(np.arange(1530)), s.subset(np.arange(1530, 1700))
    m = MODELS[name](max_epochs=2, patience=100)
    t = time.perf_counter()
    m.fit(tr, va, seed=0)
    dt = time.perf_counter() - t
    per_epoch = dt / m.train_info()["epochs_run"]
    record_property("seconds_per_epoch", per_epoch)
    print(f"\n{name}: {dt:.2f}s for 2 epochs ({per_epoch:.3f} s/epoch, {m.train_info()['n_params']} params)")
    assert per_epoch < 5.0


# --------------------------------------------------------------------------- review additions
def _lstm_params(i: int, h: int) -> int:
    """torch nn.LSTM parameter count (two bias vectors per gate block)."""
    return 4 * h * (i + h) + 8 * h


def _dense(i: int, o: int) -> int:
    return i * o + o


def test_architecture_parameter_counts() -> None:
    """Hand-computed parameter counts pin the paper's layer sizes and their wiring (F=10)."""
    f = 10
    expected = {
        # Conv1D(64,k3) + BN, LSTM128 + BN, LSTM80 + BN, Dense1
        "cnn_lstm": (f * 64 * 3 + 64) + 2 * 64 + _lstm_params(64, 128) + 2 * 128
                    + _lstm_params(128, 80) + 2 * 80 + _dense(80, 1),
        # CNN branch, LSTM branch, AR branch (TD dense 64/32/1 each), top Dense64/32/1 on the (n,1) sum
        "lstnet": (f * 128 * 3 + 128) + (128 * 64 * 3 + 64) + _dense(64, 64) + _dense(64, 32) + _dense(32, 1)
                  + _lstm_params(f, 256) + _lstm_params(256, 128) + _dense(128, 64) + _dense(64, 32) + _dense(32, 1)
                  + _dense(f, 64) + _dense(64, 32) + _dense(32, 1)
                  + _dense(1, 64) + _dense(64, 32) + _dense(32, 1),
        # TCN1: 4 residual blocks (2 convs k3 each, 1x1 matching conv in the first), TCN2: 5 blocks
        "tcn": (f * 64 * 3 + 64) + (64 * 64 * 3 + 64) + (f * 64 + 64) + 3 * 2 * (64 * 64 * 3 + 64)
               + 5 * 2 * (64 * 64 * 3 + 64) + _dense(64, 1),
    }
    for name, n in expected.items():
        tc.seed_everything(0)
        net = MODELS[name]().build(f, 7)
        assert sum(p.numel() for p in net.parameters()) == n, name


@pytest.mark.parametrize("name", NAMES)
def test_no_lookahead_and_batch_independence(name: str) -> None:
    """P(Up) of sample i depends only on rows <= i, and not on which other samples are predicted.

    Perturbing every feature row after k (as the future would) must leave predictions for
    samples <= k unchanged; predicting a subset must equal the full prediction (inference
    batch-norm uses running statistics, never the test batch's).
    """
    X, y = pattern_data(120, 5, seed=6)
    s = make_split(X, y, 7)
    m = MODELS[name](max_epochs=2).fit(s.subset(np.arange(80)), s.subset(np.arange(80, 100)), seed=0)
    k = 99
    X2 = X.copy()
    X2[k + 1:] += np.random.default_rng(0).normal(0.0, 5.0, X2[k + 1:].shape)
    p1, p2 = m.predict_proba(s), m.predict_proba(make_split(X2, y, 7))
    np.testing.assert_allclose(p1[:k + 1], p2[:k + 1], rtol=0, atol=1e-6)
    assert not np.allclose(p1[k + 1:], p2[k + 1:])
    idx = np.arange(30, 47)
    np.testing.assert_allclose(m.predict_proba(s.subset(idx)), p1[idx], rtol=0, atol=1e-6)


def test_keras_init_lstm() -> None:
    """Keras LSTM init: orthogonal recurrent kernel over all gates, forget bias 1, other biases 0."""
    tc.seed_everything(0)
    h = 16
    lstm = tc.keras_init_(torch.nn.LSTM(5, h, batch_first=True))
    w = lstm.weight_hh_l0.detach()                         # (4h, h) = Keras kernel transposed
    torch.testing.assert_close(w.T @ w, torch.eye(h), atol=1e-5, rtol=0)
    b = (lstm.bias_ih_l0 + lstm.bias_hh_l0).detach()
    assert torch.all(b[h:2 * h] == 1.0) and torch.all(b[:h] == 0) and torch.all(b[2 * h:] == 0)


def test_tcn_he_normal_init() -> None:
    """TCN convs: Keras he_normal (variance 2/fan_in, truncated at 2 sigma)."""
    tc.seed_everything(0)
    tcn = TCN(128, 128, 3, (1,))
    tcn.reset_parameters_he()
    w = tcn.blocks[0].branch[0].conv.weight.detach()        # fan_in = 128 * 3
    sigma = (2.0 / (128 * 3)) ** 0.5
    assert float(w.var()) == pytest.approx(sigma ** 2, rel=0.05)
    assert float(w.abs().max()) <= 2 * sigma / 0.87962566103423978 + 1e-6


def test_train_binary_early_stopping_counting_hand_case() -> None:
    """lr=0: the weights never move, so every validation loss equals the initial BCE (computed by
    hand); the best epoch is 1 and training stops exactly ``patience`` epochs later."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((50, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    tc.seed_everything(0)
    net = torch.nn.Linear(3, 1)
    with torch.no_grad():
        z = (torch.from_numpy(X[40:]) @ net.weight.T + net.bias).squeeze(-1).double().numpy()
    bce = float(np.mean(np.logaddexp(0.0, z) - y[40:] * z))
    info = tc.train_binary(net, X[:40], y[:40], X[40:], y[40:], seed=0, lr=0.0, max_epochs=50, patience=4)
    assert info["best_epoch"] == 1 and info["epochs_run"] == 5 and info["stopped_early"]
    assert info["valid_loss"] == pytest.approx([bce] * 5, rel=1e-5)


def test_train_binary_rejects_too_few_samples() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        tc.train_binary(torch.nn.Linear(3, 1), np.zeros((1, 3)), np.array([1]), max_epochs=1)


def test_single_class_and_nan_inputs() -> None:
    """All-Up training labels and NaN features must still give finite probabilities."""
    X, y = pattern_data(60, 4, seed=7)
    X[::3, 1] = np.nan
    y[:] = 1
    s = make_split(X, y, 5)
    for name in NAMES:
        p = MODELS[name](max_epochs=2).fit(s.subset(np.arange(40)), s.subset(np.arange(40, 50)), seed=0).predict_proba(s)
        assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)), name
