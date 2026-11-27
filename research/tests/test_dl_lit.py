"""Tests for polylab.models.dl_lit (literature neural networks, family "lit_dl").

Small synthetic data keeps the default run fast. The full timing study on 1,700 training
samples for every model runs only with ``POLYLAB_SLOW_TESTS=1``; a single-model timing
check (LSTM, 1,700 samples) always runs.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import pytest

from polylab.models import dl_lit
from polylab.models.base import Model, Split, make_sequences
from polylab.models.dl_lit import MODELS

EXPECTED = {"lstm", "lstm_ar", "cnn1d", "gru", "stack_lstm_gru", "avg_lstm_gru", "blend_lstm_gru",
            "malstm_fcn", "mlp", "bnn"}

#: Shrunk hyperparameters so a fit takes well under a second on tiny data.
FAST: dict[str, dict[str, Any]] = {
    "lstm": {"units": 16}, "lstm_ar": {"units": 16}, "gru": {"units": 16},
    "avg_lstm_gru": {"units": 16}, "blend_lstm_gru": {"units": 16, "min_holdout": 10},
    "stack_lstm_gru": {"units": 16, "n_folds": 2, "min_block": 10},
    "cnn1d": {"filters": 16, "dense": 16},
    "malstm_fcn": {"filters": (16, 32, 16), "lstm_units": 8},
    "mlp": {"hidden": (16,)}, "bnn": {"hidden": (16,), "mc_samples": 20, "val_samples": 4},
}


def make_split(n: int, n_features: int = 6, window: int = 5, *, seed: int = 0, lag_only: bool = False,
               noise: float = 0.3) -> Split:
    """Synthetic chronological split. Label depends on the current row's feature 0 and the
    previous row's feature 1 (``lag_only``: only on the previous row -> needs X_seq)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features)).astype(np.float32)
    prev = np.vstack([X[:1], X[:-1]])
    z = prev[:, 1] if lag_only else X[:, 0] + 0.7 * prev[:, 1]
    z = z + noise * rng.standard_normal(n)
    return Split(
        X_tab=X, X_seq=make_sequences(X, window), y=(z > 0).astype(np.int64), ret_bp=z.astype(np.float64),
        price_hist=np.full((n, 120), 9e4), ptb=np.full(n, 9e4), mkt_p_up=np.full(n, 0.5),
        feature_names=[f"f_{i}" for i in range(n_features)], ids=np.arange(n, dtype=np.int64) * 300,
    )


def chrono(split: Split, n_train: int, n_valid: int) -> tuple[Split, Split, Split]:
    n = len(split)
    return (split.subset(np.arange(n_train)), split.subset(np.arange(n_train, n_train + n_valid)),
            split.subset(np.arange(n_train + n_valid, n)))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p > 0.5).astype(int) == y).mean())


# ---------------------------------------------------------------------------- contract


def test_registry_contract() -> None:
    assert set(MODELS) == EXPECTED
    for key, cls in MODELS.items():
        assert issubclass(cls, Model)
        assert cls.name == key
        assert cls.family == "lit_dl"
        assert cls.kind in {"seq", "tab"}
        assert cls.label and cls.citation.startswith("Omole & Enke 2024")
        assert cls.stochastic
        defaults, space = cls.default_params(), cls.search_space()
        assert space, f"{key}: empty search space"
        assert set(space) <= set(defaults), f"{key}: search keys not in defaults"
        assert all(isinstance(v, list) and v for v in space.values())
    assert {k for k, c in MODELS.items() if c.kind == "tab"} == {"mlp", "bnn"}


def test_search_space_samples_build() -> None:
    """Every value of every search dimension yields a model that fits and predicts."""
    rng = np.random.default_rng(1)
    tr, va, te = chrono(make_split(160, window=3), 100, 30)
    for key in ("lstm_ar", "cnn1d", "malstm_fcn", "mlp", "bnn"):
        cls = MODELS[key]
        for dim, values in cls.search_space().items():
            if dim in {"lr", "batch_size", "weight_decay", "kl_weight", "prior_sigma"}:
                continue
            params = {**FAST[key], dim: values[int(rng.integers(len(values)))], "max_epochs": 1}
            p = cls(**params).fit(tr, va, 0).predict_proba(te)
            assert p.shape == (len(te),) and np.isfinite(p).all(), (key, dim, params)


# -------------------------------------------------------------- shapes and determinism


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_shapes_range_and_determinism(key: str) -> None:
    tr, va, te = chrono(make_split(220), 150, 30)
    params = {**FAST[key], "max_epochs": 3}
    m1 = MODELS[key](**params).fit(tr, va, seed=7)
    p1 = m1.predict_proba(te)
    assert p1.shape == (len(te),) and p1.dtype.kind == "f"
    assert np.isfinite(p1).all() and (p1 >= 0).all() and (p1 <= 1).all()
    # same seed -> bit-identical; predicting twice is stable (MC sampling is seeded too)
    p2 = MODELS[key](**params).fit(tr, va, seed=7).predict_proba(te)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(p1, m1.predict_proba(te))
    # another seed -> different weights
    p3 = MODELS[key](**params).fit(tr, va, seed=8).predict_proba(te)
    assert not np.array_equal(p1, p3)
    assert isinstance(m1.train_info(), dict)


@pytest.mark.parametrize("key", ["lstm", "mlp", "bnn"])
def test_without_valid_and_window_one(key: str) -> None:
    """valid=None (chronological fallback) and W=1 both work; NaN inputs give finite output."""
    tr, _, te = chrono(make_split(120, window=1), 90, 0)
    te.X_tab[0, 0] = np.nan
    te.X_seq[0, -1, 0] = np.nan
    p = MODELS[key](**FAST[key], max_epochs=2).fit(tr, None, 0).predict_proba(te)
    assert p.shape == (len(te),) and np.isfinite(p).all()


def test_predict_before_fit_raises() -> None:
    te = make_split(10)
    for key, cls in MODELS.items():
        with pytest.raises(RuntimeError):
            cls().predict_proba(te)


# ------------------------------------------------------------------------------ learning


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_learns_synthetic_pattern(key: str) -> None:
    tr, va, te = chrono(make_split(900, seed=3), 600, 100)
    params = {**FAST[key], "max_epochs": 40, "patience": 6}
    p = MODELS[key](**params).fit(tr, va, seed=0).predict_proba(te)
    # Bayes accuracy is ~0.88 for seq models, ~0.75 for tab models (they miss the lagged term)
    assert accuracy(p, te.y) > 0.62, key


def test_sequence_models_use_the_window() -> None:
    """Label depends only on the previous row: LSTM must beat chance, MLP must not."""
    tr, va, te = chrono(make_split(900, seed=5, lag_only=True), 600, 100)
    p_lstm = MODELS["lstm"](**FAST["lstm"], max_epochs=40).fit(tr, va, 0).predict_proba(te)
    p_mlp = MODELS["mlp"](**FAST["mlp"], max_epochs=40).fit(tr, va, 0).predict_proba(te)
    assert accuracy(p_lstm, te.y) > 0.75
    assert accuracy(p_mlp, te.y) < 0.62


def test_lstm_ar_uses_only_trailing_rows() -> None:
    net = MODELS["lstm_ar"](units=4, ar_order=2).build(n_features=3, window=5)
    assert net.ar is not None and net.ar.in_features == 2 * 3
    assert MODELS["lstm_ar"](units=4, ar_order=9).build(3, 5).ar.in_features == 5 * 3  # clipped to W


# ---------------------------------------------------------------- ensembles: no leakage


def _record_fits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, np.ndarray, Any]]:
    calls: list[tuple[str, np.ndarray, Any]] = []
    orig = dl_lit.TorchBinaryModel.fit

    def spy(self: Any, train: Split, valid: Split | None, seed: int) -> Any:
        calls.append((self.name, train.ids.copy(), None if valid is None else valid.ids.copy()))
        return orig(self, train, valid, seed)

    monkeypatch.setattr(dl_lit.TorchBinaryModel, "fit", spy)
    return calls


def test_stacking_is_time_ordered(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_fits(monkeypatch)
    meta_inputs: list[np.ndarray] = []
    orig_proba = dl_lit._LSTMGRUEnsemble._base_proba

    def spy_proba(bases: list[Any], split: Split) -> np.ndarray:
        meta_inputs.append(split.ids.copy())
        return orig_proba(bases, split)

    monkeypatch.setattr(dl_lit._LSTMGRUEnsemble, "_base_proba", staticmethod(spy_proba))
    tr, va, te = chrono(make_split(260), 200, 30)
    m = MODELS["stack_lstm_gru"](**{**FAST["stack_lstm_gru"], "n_folds": 3}, max_epochs=2).fit(tr, va, 0)
    assert len(calls) == 2 * (3 + 1)
    fold_calls, final_calls = calls[:-2], calls[-2:]
    for (name, train_ids, valid_ids), held_ids in zip(fold_calls, [h for h in meta_inputs[:3] for _ in range(2)]):
        assert valid_ids is None                       # no early stopping on later data
        assert train_ids.max() < held_ids.min()        # bases only see the past of their OOF block
    assert sorted(n for n, *_ in final_calls) == ["gru", "lstm"]
    for _, train_ids, valid_ids in final_calls:
        np.testing.assert_array_equal(train_ids, tr.ids)
        np.testing.assert_array_equal(valid_ids, va.ids)
    assert m.meta_ is not None and m.train_info()["n_oof"] == 150
    assert not np.isin(np.concatenate(meta_inputs[:3]), va.ids).any()


def test_blending_holdout_is_last_part_of_train(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_fits(monkeypatch)
    tr, va, te = chrono(make_split(260), 200, 30)
    m = MODELS["blend_lstm_gru"](**FAST["blend_lstm_gru"], max_epochs=2).fit(tr, va, 0)
    assert m.meta_ is not None and m.train_info()["n_holdout"] == 40
    for _, train_ids, valid_ids in calls:
        np.testing.assert_array_equal(train_ids, tr.ids[:160])
        np.testing.assert_array_equal(valid_ids, va.ids)


def test_average_is_mean_of_bases() -> None:
    tr, va, te = chrono(make_split(200), 140, 30)
    m = MODELS["avg_lstm_gru"](**FAST["avg_lstm_gru"], max_epochs=2).fit(tr, va, 0)
    P = np.column_stack([b.predict_proba(te) for b in m.bases_])
    np.testing.assert_allclose(m.predict_proba(te), P.mean(axis=1))


def test_ensembles_fall_back_to_mean_on_tiny_train() -> None:
    tr, va, te = chrono(make_split(80), 50, 10)
    for key in ("stack_lstm_gru", "blend_lstm_gru"):
        m = MODELS[key](units=8, max_epochs=1).fit(tr, va, 0)
        assert m.meta_ is None
        assert np.isfinite(m.predict_proba(te)).all()


# --------------------------------------------------------------------------- bnn specifics


def test_bnn_is_bayesian() -> None:
    """Posterior sampling: different MC draws disagree; KL term is positive and finite."""
    tr, va, te = chrono(make_split(300), 220, 40)
    m = MODELS["bnn"](**FAST["bnn"], max_epochs=10).fit(tr, va, 0)
    assert m.net_ is not None
    import torch

    with torch.no_grad():
        kl = float(m.net_.kl())
    assert np.isfinite(kl) and kl > 0

    x = torch.from_numpy(te.X_tab)
    with torch.no_grad():
        a, b = m.net_(x), m.net_(x)
        mean = m.net_(x, sample=False)
    assert not torch.equal(a, b)
    assert torch.equal(mean, m.net_(x, sample=False))
    assert m.train_info()["mean_posterior_sigma"] > 0


# ------------------------------------------------------------------------------- timings


def test_timing_lstm_1700_samples() -> None:
    s = make_split(2000, n_features=40, window=7, seed=11)
    tr, va, te = chrono(s, 1530, 170)
    t = time.perf_counter()
    p = MODELS["lstm"]().fit(tr, va, 0).predict_proba(te)
    assert time.perf_counter() - t < 30
    assert accuracy(p, te.y) > 0.7


@pytest.mark.skipif(os.environ.get("POLYLAB_SLOW_TESTS") != "1", reason="set POLYLAB_SLOW_TESTS=1")
@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_timing_all_1700_samples(key: str) -> None:
    """Default hyperparameters, 1,700 train+valid samples, 40 features, W=7."""
    s = make_split(2125, n_features=40, window=7, seed=11)
    tr, va, te = chrono(s, 1530, 170)
    t = time.perf_counter()
    p = MODELS[key]().fit(tr, va, 0).predict_proba(te)
    elapsed = time.perf_counter() - t
    print(f"\n{key}: {elapsed:.1f}s, acc {accuracy(p, te.y):.3f}")
    assert elapsed < 90
    assert accuracy(p, te.y) > 0.6


# ------------------------------------------------------- no look-ahead / row independence


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_no_look_ahead_and_row_independence(key: str) -> None:
    """A sample's P(Up) depends only on rows at or before it, and not on which other rows
    are scored with it: changing *later* raw rows (and rebuilding the windows with
    ``make_sequences``) or scoring only a prefix leaves earlier predictions unchanged."""
    s = make_split(260)
    tr, va, te = chrono(s, 180, 30)
    m = MODELS[key](**FAST[key], max_epochs=3).fit(tr, va, 0)
    full = m.predict_proba(te)
    np.testing.assert_allclose(m.predict_proba(te.subset(np.arange(20))), full[:20], rtol=0, atol=1e-6)  # float32 batch-size kernel noise only
    np.testing.assert_allclose(m.predict_proba(te.subset(np.arange(7, 30))), full[7:30], rtol=0, atol=1e-6)  # float32 batch-size kernel noise only

    k = 229                                        # perturb raw rows after global index k
    X = s.X_tab.copy()
    X[k + 1:] = 10.0 * np.random.default_rng(9).standard_normal(X[k + 1:].shape)
    s2 = Split(X_tab=X, X_seq=make_sequences(X, s.window), y=s.y, ret_bp=s.ret_bp, price_hist=s.price_hist,
               ptb=s.ptb, mkt_p_up=s.mkt_p_up, feature_names=s.feature_names, ids=s.ids)
    _, _, te2 = chrono(s2, 180, 30)
    p2 = m.predict_proba(te2)
    n_keep = k + 1 - 210
    np.testing.assert_allclose(p2[:n_keep], full[:n_keep], rtol=0, atol=1e-6)  # float32 batch-size kernel noise only
    assert not np.allclose(p2[n_keep:], full[n_keep:])


@pytest.mark.parametrize("key", sorted(EXPECTED - {"lstm", "mlp", "bnn"}))
def test_window_one_all_models(key: str) -> None:
    tr, va, te = chrono(make_split(160, window=1), 100, 30)
    p = MODELS[key](**FAST[key], max_epochs=1).fit(tr, va, 0).predict_proba(te)
    assert p.shape == (len(te),) and np.isfinite(p).all()


def test_single_class_train() -> None:
    tr, va, te = chrono(make_split(200), 140, 30)
    tr.y[:] = 1
    for key in ("lstm", "mlp", "bnn", "stack_lstm_gru", "blend_lstm_gru"):
        p = MODELS[key](**FAST[key], max_epochs=2).fit(tr, va, 0).predict_proba(te)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), key


def test_blend_one_class_holdout_refits_on_full_train(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_fits(monkeypatch)
    tr, va, te = chrono(make_split(260), 200, 30)
    tr.y[160:] = 1                                     # holdout (last 20%) has one class
    m = MODELS["blend_lstm_gru"](**FAST["blend_lstm_gru"], max_epochs=1).fit(tr, va, 0)
    assert m.meta_ is None and m.train_info()["n_holdout"] == 0
    assert len(calls) == 4
    for _, train_ids, _ in calls[2:]:
        np.testing.assert_array_equal(train_ids, tr.ids)
    P = np.column_stack([b.predict_proba(te) for b in m.bases_])
    np.testing.assert_allclose(m.predict_proba(te), P.mean(axis=1))


# ------------------------------------------------------------------- hand-computed pieces


def test_bayes_linear_kl_closed_form() -> None:
    import torch

    layer = dl_lit._BayesLinear(1, 1, prior_sigma=2.0, rho_init=0.0)
    sigma = 0.5
    rho = math.log(math.expm1(sigma))                  # softplus^-1(0.5)
    with torch.no_grad():
        layer.w_mu.fill_(1.0)
        layer.w_rho.fill_(rho)
        layer.b_mu.fill_(0.0)
        layer.b_rho.fill_(math.log(math.expm1(2.0)))   # bias posterior == prior -> KL 0
    # KL(N(1, .5^2) || N(0, 2^2)) = log(2/.5) + (.25 + 1)/(2*4) - .5
    expected = math.log(4.0) + 1.25 / 8.0 - 0.5
    assert float(layer.kl().detach()) == pytest.approx(expected, rel=1e-5)


def test_bnn_predictive_matches_manual_weight_sampling() -> None:
    import torch

    tr, va, te = chrono(make_split(200), 140, 30)
    m = MODELS["bnn"](**FAST["bnn"], max_epochs=2).fit(tr, va, 3)
    p = m.predict_proba(te)
    gen = torch.Generator().manual_seed(m.seed_ + 10_000)
    x = torch.from_numpy(te.X_tab)
    acc = np.zeros(len(te))
    with torch.no_grad():
        for _ in range(m.params["mc_samples"]):
            h = x
            draws = [layer.sample_params(gen) for layer in m.net_.layers]
            for i, (w, b) in enumerate(draws):
                h = h @ w.T + b
                if i < len(draws) - 1:
                    h = torch.relu(h)
            acc += torch.sigmoid(h[:, 0].double()).numpy()
    np.testing.assert_allclose(p, acc / m.params["mc_samples"], atol=1e-6)


def test_same_conv_padding_matches_keras() -> None:
    import torch

    for k, w in ((8, 7), (5, 3), (3, 1), (2, 4)):
        conv = dl_lit._SameConv1d(1, 1, k)
        assert conv._pad == ((k - 1) // 2, k // 2)       # TF 'SAME': extra pad on the right
        assert conv(torch.zeros(2, 1, w)).shape == (2, 1, w)
    conv = dl_lit._SameConv1d(1, 1, 2)
    with torch.no_grad():
        conv.weight[:] = torch.tensor([[[1.0, 10.0]]])
        conv.bias.zero_()
        out = conv(torch.tensor([[[1.0, 2.0, 3.0]]]))
    # k=2 'same': pad (0, 1) -> [1*1+10*2, 1*2+10*3, 1*3+10*0]
    np.testing.assert_allclose(out.numpy().ravel(), [21.0, 32.0, 3.0])
