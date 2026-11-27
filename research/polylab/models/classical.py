"""Classical methods: the paper's ARIMA benchmark, the classical ML the paper cites, baselines.

SPEC.md section 5. Three families live here:

* ``"paper"``    — :class:`Arima` (ARIMA / ARIMAX benchmark of Omole & Enke 2024).
* ``"lit_ml"``   — classical classifiers (logreg, LDA, QDA, RF, SVM, XGBoost, decision tree,
  kNN, extra trees, GP classifier, BART tree, LightGBM) and regressors of ``ret_bp`` whose
  sign gives the direction (linear regression, SVR, LS-SVR, twin SVR, GP regression).
* ``"baseline"`` — MACD, market price, majority class, previous outcome, coin, spot vs TWAP.

Every model follows :class:`polylab.models.base.Model`. All sklearn/xgboost/lightgbm models
are single-threaded (the experiment runner parallelises across processes) and seeded, so a
(model, params, data, seed) tuple always yields the same probabilities.

``Split.extra`` keys read here (all optional; the runner may supply them so that baselines
work whatever feature subset a dataset has). All are aligned with the split's rows and use
only information available at the decision time tau:

* ``extra["prev1_up"]``       (n,) float in {0, 1, nan}: outcome of the previous market
  (1 = Up). Read by ``prev_outcome``.
* ``extra["prev_ret_bp"]``    (n,) or (n, K) float: ``ret_bp`` of the previous 1..K markets
  (column 0 = most recent; nan if unknown). Read by ``bart_tree`` (autoregressive lags of the
  outcome) and by ``prev_outcome`` as a fallback (``prev_ret_bp[:, 0] >= 0``).
* ``extra["spot_minus_twap"]`` (n,) float, raw USD: BTC spot minus Chainlink TWAP at tau.
  Read by ``spot_vs_twap`` when ``offset_s == 0``.
* ``extra["spot_minus_ptb"]``  (n,) float, raw USD: BTC spot at tau minus the price to beat.
  Read by ``spot_vs_twap`` when ``offset_s > 0``.

When a key is missing the baselines fall back to (in order) a feature column found by name
(see :data:`PREV_UP_PATTERNS`) and then to ``Split.price_hist`` / ``Split.ptb``. For
``spot_vs_twap`` the price fallback is exact in meaning: ``ptb`` is the TWAP at t0, so at
offset 0 "spot > TWAP(tau)" *is* "spot > ptb", and ``price_hist[:, -1]`` is the last 1-min
close at tau.
"""
from __future__ import annotations

import re
import warnings
from contextlib import contextmanager
from typing import Any, Callable, ClassVar, Iterator

import numpy as np
from scipy import linalg, optimize, special

from .base import Model, Split

__all__ = ["MODELS", "PREV_UP_PATTERNS", "fit_sign_slope", "macd_histogram", "arma_css_fit"]

# --------------------------------------------------------------------------------------
# small shared helpers
# --------------------------------------------------------------------------------------

_P_EPS = 1e-6                    # probabilities are clipped to [eps, 1 - eps]
_MIN_SLOPE_Z = 1e-4              # floor of fit_sign_slope's slope (per sd of the signal)

#: Regexes (tried in order, case-insensitive) that locate the "previous market's outcome"
#: feature column when ``extra["prev1_up"]`` is absent. ``*_isna`` flags are skipped.
#: ``polylab.features`` names it ``f_hist_prev1`` (+1 Up, -1 Down, 0 = unknown/imputed).
PREV_UP_PATTERNS: tuple[str, ...] = (
    r"^f_hist_prev_?1$",
    r"^f_(hist_)?prev_?1_up$",
    r"^f_(hist_)?prev_?up_?1$",
    r"^f_(hist_)?prev_?1_(outcome|y|win|winner)$",
    r"^f_.*prev_?1.*_up$",
)


def _finish(p: np.ndarray) -> np.ndarray:
    """Make a probability vector safe: float64, finite (nan -> 0.5), clipped to (0, 1)."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    p = np.where(np.isfinite(p), p, 0.5)
    return np.clip(p, _P_EPS, 1.0 - _P_EPS)


@contextmanager
def _quiet() -> Iterator[None]:
    """Heavy-work context: one BLAS/OpenMP thread (the runner parallelises across processes)
    and no convergence/collinearity chatter from sklearn & friends."""
    from threadpoolctl import threadpool_limits

    with warnings.catch_warnings(), threadpool_limits(limits=1), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yield


def _as_f64(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(X), X, 0.0)


def fit_sign_slope(s: np.ndarray, y: np.ndarray) -> float:
    """Fit ``P(Up) = sigmoid(b * s)`` with ``b >= 0`` by maximum likelihood.

    No intercept and a non-negative slope keep the decision rule "Up iff s >= 0" intact while
    making the probabilities as well calibrated as that rule allows. Returns ``b`` in units of
    ``1 / s``. The slope is floored at ``_MIN_SLOPE_Z / sd(s)`` (strictly positive): with
    ``b = 0`` every probability would be exactly 0.5 and the downstream rule "Up iff
    P >= 0.5" would turn the model into "always Up" instead of "Up iff s >= 0" (this happens
    whenever the signal is uninformative or anti-correlated on train). ``0`` only when ``s``
    carries no information at all (empty / all zero / non-finite).
    """
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if not len(s):
        return 0.0
    scale = float(np.std(s))
    if len(s) < 2 or scale <= 0:
        mag = float(np.max(np.abs(s)))
        return _MIN_SLOPE_Z / mag if mag > 0 else 0.0
    z = s / scale
    sign = 2.0 * y - 1.0

    def nll(b: float) -> float:
        return float(np.mean(np.logaddexp(0.0, -sign * b * z)))

    res = optimize.minimize_scalar(nll, bounds=(0.0, 50.0), method="bounded", options={"xatol": 1e-6})
    return max(float(res.x), _MIN_SLOPE_Z) / scale


def _blocked_folds(n: int, k: int) -> list[np.ndarray]:
    """``k`` contiguous (time-ordered) index blocks covering ``range(n)``."""
    return [b for b in np.array_split(np.arange(n), k) if len(b)]


def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Ridge with an unpenalised intercept. Returns (coef, intercept)."""
    if X.shape[1] == 0:
        return np.zeros(0), float(np.mean(y))
    xm, ym = X.mean(axis=0), y.mean()
    Xc = X - xm
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    coef = linalg.solve(A, Xc.T @ (y - ym), assume_a="pos")
    return coef, float(ym - xm @ coef)


def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """exp(-gamma * ||a - b||^2), vectorised."""
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def _gamma_scale(X: np.ndarray, gamma: float | str) -> float:
    """sklearn's ``gamma='scale'`` rule: 1 / (n_features * Var(X))."""
    if gamma == "scale":
        v = float(X.var()) * X.shape[1]
        return 1.0 / v if v > 0 else 1.0
    return float(gamma)


def _find_feature(names: list[str], patterns: tuple[str, ...]) -> int | None:
    """Index of the first column matching any regex in ``patterns`` (``_isna`` flags skipped)."""
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for i, n in enumerate(names):
            if not n.endswith("_isna") and rx.search(n):
                return i
    return None


def _extra_vec(split: Split, key: str) -> np.ndarray | None:
    """``split.extra[key]`` as a float vector aligned with the rows, or None if absent/misaligned."""
    v = split.extra.get(key)
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 2:
        v = v[:, 0]
    return v if v.shape == (len(split),) else None


def _clean_prices(price_hist: np.ndarray) -> np.ndarray:
    """Forward/back-fill non-finite or non-positive prices along time (rows all bad -> nan)."""
    P = np.asarray(price_hist, dtype=np.float64).copy()
    P[~np.isfinite(P) | (P <= 0)] = np.nan
    n, L = P.shape
    idx = np.where(np.isfinite(P), np.arange(L)[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    P = P[np.arange(n)[:, None], idx]                       # forward fill
    first = np.argmax(np.isfinite(P), axis=1)               # back fill the leading gap
    lead = np.arange(L)[None, :] < first[:, None]
    P = np.where(lead, P[np.arange(n), first][:, None], P)
    return P


# --------------------------------------------------------------------------------------
# ARIMA (paper benchmark)
# --------------------------------------------------------------------------------------

def _arma_residuals(r: np.ndarray, c: float, phi: np.ndarray, theta: np.ndarray, start: int) -> np.ndarray:
    """Conditional (CSS) ARMA residuals for many series at once.

    ``r`` is (n, T). ``e[:, t] = r_t - c - sum_i phi_i r_{t-i} - sum_j theta_j e_{t-j}`` for
    ``t >= start``; earlier residuals are 0 (conditioning). The loop is over time (T ~ 120),
    vectorised over the series.
    """
    n, T = r.shape
    p, q = len(phi), len(theta)
    e = np.zeros((n, T))
    ar = np.full((n, T), c)
    for i in range(p):                                      # AR part is not recursive: vectorise
        ar[:, i + 1:] += phi[i] * r[:, : T - i - 1]
    if q == 0:
        e[:, start:] = r[:, start:] - ar[:, start:]
        return e
    for t in range(start, T):
        acc = r[:, t] - ar[:, t]
        for j in range(min(q, t)):
            acc = acc - theta[j] * e[:, t - j - 1]
        e[:, t] = acc
    return e


def arma_css_fit(r: np.ndarray, p: int, q: int, start: int) -> dict[str, Any]:
    """Fit ARMA(p, q) + constant by conditional sum of squares on a panel of segments.

    ``r`` is (n_segments, T): independent stretches of the same process (here 1-min BTC log
    returns in bp). Residuals are counted from ``start`` in every segment, so AIC values of
    different orders fitted with the same ``start`` are comparable. Coefficients are boxed in
    (-0.99, 0.99) which keeps forecasts well behaved. Gaussian CSS AIC:
    ``N log(sigma^2) + 2 (p + q + 2)``.
    """
    k = p + q
    x0 = np.r_[np.nanmean(r[:, start:]), np.zeros(k)]

    def resid(x: np.ndarray) -> np.ndarray:
        return _arma_residuals(r, x[0], x[1:1 + p], x[1 + p:], start)[:, start:].ravel()

    if k == 0:
        x = x0
    else:
        lo = np.r_[-np.inf, np.full(k, -0.99)]
        hi = np.r_[np.inf, np.full(k, 0.99)]
        x = optimize.least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac").x
    e = resid(x)
    N = e.size
    sigma2 = float(np.mean(e * e))
    return {
        "p": p, "q": q, "c": float(x[0]), "phi": x[1:1 + p].copy(), "theta": x[1 + p:].copy(),
        "sigma2": sigma2, "aic": float(N * np.log(max(sigma2, 1e-300)) + 2 * (k + 2)), "n_obs": int(N),
    }


def _arma_forecast_sum(r: np.ndarray, fit: dict[str, Any], h: int) -> tuple[np.ndarray, float]:
    """Forecast of the sum of the next ``h`` values of each series, plus its variance.

    Mean: the usual recursive ARMA forecast (future shocks 0). Variance (same for all series):
    ``sigma^2 * sum_{k=1..h} (sum_{j=0..h-k} psi_j)^2`` with psi the MA(inf) weights.
    """
    c, phi, theta = fit["c"], fit["phi"], fit["theta"]
    p, q = len(phi), len(theta)
    n, T = r.shape
    e = _arma_residuals(r, c, phi, theta, min(max(p, q), T))
    hist_r = np.concatenate([r, np.zeros((n, h))], axis=1)
    hist_e = np.concatenate([e, np.zeros((n, h))], axis=1)
    for k in range(h):
        t = T + k
        f = np.full(n, c)
        for i in range(p):
            f += phi[i] * hist_r[:, t - i - 1]
        for j in range(q):
            if j >= k:                                       # e_{t-j-1} is an observed residual
                f += theta[j] * hist_e[:, t - j - 1]
        hist_r[:, t] = f
    mean = hist_r[:, T:].sum(axis=1)
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = (theta[j - 1] if j - 1 < q else 0.0) + sum(phi[i] * psi[j - i - 1] for i in range(min(p, j)))
    cum = np.cumsum(psi)                                     # cum[m] = sum_{j<=m} psi_j
    var = fit["sigma2"] * float(np.sum(cum[: h][::-1] ** 2))
    return mean, var


class Arima(Model):
    """ARIMA(p, 1, q) on BTC 1-min log prices; ARIMAX with the selected features as exogenous.

    Mapping of the paper's daily ARIMA onto 5-minute markets (``kind = "series"``):

    * **Series.** Each sample carries its own BTC price path ``price_hist`` (L = 120 1-min
      closes ending at tau). The model is ARIMA(p, 1, q) on log price, i.e. ARMA(p, q) +
      constant on 1-min log returns (bp). d = 1 is fixed (BTC prices are I(1); AIC is not
      comparable across d).
    * **One model fitted on training data** (the paper's single daily-series fit), not one
      per sample: the training split's price paths are thinned to non-overlapping segments
      (ids at least L minutes apart) so no minute is counted twice; ARMA coefficients are
      shared across segments and estimated by conditional sum of squares (vectorised panel
      CSS, :func:`arma_css_fit`). **Order by AIC**: all (p, q) with p, q <= ``max_order``,
      every order conditioned on the same first ``max_order`` returns.
    * **Forecast.** For every sample the fitted ARMA filter runs over its own 119 returns
      (vectorised over samples) and forecasts the log price at the period end,
      h = ceil((300 - offset) / 60) minutes ahead.
    * **ARIMAX.** The selected features enter the h-step forecast linearly ("regression with
      ARIMA errors" in direct-forecast form): ``z = m + x beta + u`` where ``z`` is the realised
      log(TWAP close / spot at tau) of a training market, ``m`` the ARIMA forecast and
      ``beta`` a ridge fit on the training residuals ``z - m``. Used for multivariate datasets
      (``exog="auto"``: when there is more than one feature; the univariate dataset is the
      price itself, which the ARIMA part already models).
    * **Direction and P(Up).** Up iff forecast >= ptb. The forecast distribution is Gaussian
      with mean ``m + x beta``; its sd is (``sigma="train"``, default) the sd of the training
      forecast errors of the *resolution price* (TWAP close, which is what decides the market),
      or (``sigma="model"``) the ARMA-implied h-step sd of spot. ``P(Up) = Phi((mean - log ptb)/sd)``.

    Deterministic (no seed dependence). Fit is ~0.1-1 s on 2k samples.
    """

    name: ClassVar[str] = "arima"
    label: ClassVar[str] = "ARIMA"
    family: ClassVar[str] = "paper"
    kind: ClassVar[str] = "series"
    stochastic: ClassVar[bool] = False
    citation: ClassVar[str] = "Omole & Enke 2024 (benchmark model, Table 2)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"max_order": 2, "exog": "auto", "exog_alpha": 10.0, "sigma": "train"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"max_order": [1, 2, 3], "exog_alpha": [1.0, 10.0, 100.0]}

    # -- helpers ------------------------------------------------------------------------
    @staticmethod
    def _horizon(offset_s: int) -> int:
        return max(1, int(np.ceil((300 - offset_s) / 60.0)))

    @staticmethod
    def _returns(split: Split) -> tuple[np.ndarray, np.ndarray]:
        """(log returns in bp (n, L-1), log of the last price (n,)). Bad rows -> zeros/nan."""
        P = _clean_prices(split.price_hist)
        logp = np.log(P)
        r = np.diff(logp, axis=1) * 1e4
        r = np.where(np.isfinite(r), r, 0.0)
        return r, logp[:, -1]

    def _use_exog(self, split: Split) -> bool:
        ex = self.params["exog"]
        return bool(split.n_features > 1) if ex == "auto" else bool(ex)

    def _mean_bp(self, split: Split, r: np.ndarray) -> np.ndarray:
        m, _ = _arma_forecast_sum(r, self.fit_, self.h_)
        if self.beta_ is not None:
            m = m + _as_f64(split.X_tab) @ self.beta_ + self.intercept_
        return m

    # -- Model API ----------------------------------------------------------------------
    def fit(self, train: Split, valid: Split | None, seed: int) -> "Arima":
        r, last = self._returns(train)
        L = train.price_hist.shape[1]
        # non-overlapping segments: decision times at least L minutes apart
        tau = train.ids.astype(np.int64) + int(train.offset_s)
        keep, nxt = [], -np.inf
        for i, t in enumerate(tau):
            if t >= nxt:
                keep.append(i)
                nxt = t + L * 60
        if len(keep) < 3:
            keep = list(range(len(train)))
        seg = r[keep]
        mo = int(self.params["max_order"])
        start = min(mo, seg.shape[1] - 2)
        table: list[dict[str, Any]] = []
        with _quiet():
            for p in range(mo + 1):
                for q in range(mo + 1):
                    table.append(arma_css_fit(seg, p, q, start))
        self.fit_ = min(table, key=lambda f: f["aic"])
        self.aic_table_ = {f"({f['p']},1,{f['q']})": round(f["aic"], 2) for f in table}
        self.h_ = self._horizon(train.offset_s)
        self.beta_: np.ndarray | None = None
        self.intercept_ = 0.0
        # realised target: log(TWAP close) - log(spot at tau), bp
        twap_close = train.ptb * (1.0 + train.ret_bp / 1e4)
        z = (np.log(twap_close) - last) * 1e4
        m, var = _arma_forecast_sum(r, self.fit_, self.h_)
        ok = np.isfinite(z) & np.isfinite(m)
        if self._use_exog(train) and ok.sum() > train.n_features + 2:
            X = _as_f64(train.X_tab)
            self.beta_, self.intercept_ = _ridge_fit(X[ok], (z - m)[ok], float(self.params["exog_alpha"]))
            m = m + X @ self.beta_ + self.intercept_
        resid = (z - m)[ok]
        sd_train = float(np.std(resid, ddof=1)) if resid.size > 2 else np.sqrt(var)
        self.sd_ = sd_train if self.params["sigma"] == "train" else float(np.sqrt(var))
        self.sd_ = max(self.sd_, 1e-6)
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        r, last = self._returns(split)
        if self._horizon(split.offset_s) != self.h_:
            raise ValueError("ARIMA was fitted for a different decision offset")
        mean = last * 1e4 + self._mean_bp(split, r)
        with np.errstate(all="ignore"):
            g = np.log(np.asarray(split.ptb, dtype=np.float64)) * 1e4
        return _finish(special.ndtr((mean - g) / self.sd_))

    def train_info(self) -> dict[str, Any]:
        f = self.fit_
        return {
            "order": [f["p"], 1, f["q"]], "const_bp": f["c"], "phi": f["phi"].tolist(),
            "theta": f["theta"].tolist(), "sigma_1min_bp": float(np.sqrt(f["sigma2"])),
            "aic": f["aic"], "aic_table": self.aic_table_, "horizon_min": self.h_,
            "exog": self.beta_ is not None, "forecast_sd_bp": self.sd_,
        }


# --------------------------------------------------------------------------------------
# lit_ml: classifiers
# --------------------------------------------------------------------------------------

class _TabClassifier(Model):
    """Shared plumbing for classifiers on ``X_tab``: guards, quiet fitting, P(class 1)."""

    family: ClassVar[str] = "lit_ml"
    kind: ClassVar[str] = "tab"

    def _estimator(self, seed: int) -> Any:
        raise NotImplementedError

    def _design(self, split: Split) -> np.ndarray:
        return _as_f64(split.X_tab)

    def _fit_estimator(self, est: Any, X: np.ndarray, y: np.ndarray, valid: Split | None) -> Any:
        return est.fit(X, y)

    def fit(self, train: Split, valid: Split | None, seed: int) -> "_TabClassifier":
        X, y = self._design(train), np.asarray(train.y, dtype=int)
        self.prior_ = float(np.mean(y)) if len(y) else 0.5
        self.est_ = None
        self.fallback_: str | None = None
        counts = np.bincount(y, minlength=2) if len(y) else np.zeros(2, int)
        if X.shape[1] == 0 or counts.min() < 2:
            self.fallback_ = "no features" if X.shape[1] == 0 else "fewer than 2 samples in a class"
            return self                                # degenerate: predict the prior
        self.min_class_ = int(counts.min())
        with _quiet():
            self.est_ = self._fit_estimator(self._estimator(seed), X, y, valid)
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        if self.est_ is None:
            return _finish(np.full(len(split), self.prior_))
        with _quiet():
            P = self.est_.predict_proba(self._design(split))
        cls = list(getattr(self.est_, "classes_", [0, 1]))
        return _finish(P[:, cls.index(1)])

    def train_info(self) -> dict[str, Any]:
        return {"fallback": self.fallback_} if getattr(self, "fallback_", None) else {}


class LogReg(_TabClassifier):
    name, label, stochastic = "logreg", "Logistic regression", False
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"C": 0.1}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"C": [0.001, 0.01, 0.1, 1.0, 10.0]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.params["C"], max_iter=5000, random_state=seed)


class LDA(_TabClassifier):
    """Linear discriminant analysis with Ledoit-Wolf shrinkage (stable with collinear features)."""

    name, label, stochastic = "lda", "LDA", False
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"shrinkage": "auto"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"shrinkage": ["auto", 0.1, 0.5, 0.9]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.params["shrinkage"])


class QDA(_TabClassifier):
    """Quadratic discriminant analysis; ``reg_param`` shrinks class covariances toward identity."""

    name, label, stochastic = "qda", "QDA", False
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"reg_param": 0.5}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"reg_param": [0.1, 0.3, 0.5, 0.7, 0.9]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

        return QuadraticDiscriminantAnalysis(reg_param=self.params["reg_param"])

    def _fit_estimator(self, est: Any, X: np.ndarray, y: np.ndarray, valid: Split | None) -> Any:
        # sklearn refuses QDA when a class has no more samples than features (covariance not
        # full rank, even with reg_param): predict the prior instead of crashing.
        try:
            return est.fit(X, y)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.fallback_ = f"QDA not estimable: {exc}"[:200]
            return None


class RandomForest(_TabClassifier):
    name, label, stochastic = "rf", "Random forest", True
    citation = "cited in Omole & Enke 2024 literature review (e.g. Derbentsev et al. 2020)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 10, "max_features": "sqrt"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"n_estimators": [200, 400], "max_depth": [3, 6, 10, None],
                "min_samples_leaf": [5, 20, 50], "max_features": ["sqrt", 0.3]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**self.params, n_jobs=1, random_state=seed)


class ExtraTrees(_TabClassifier):
    name, label, stochastic = "extra_trees", "Extra trees", True
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 10, "max_features": "sqrt"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"n_estimators": [200, 400], "max_depth": [4, 8, None],
                "min_samples_leaf": [5, 20, 50], "max_features": ["sqrt", 0.3]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(**self.params, n_jobs=1, random_state=seed)


class DecisionTree(_TabClassifier):
    name, label, stochastic = "dtree", "Decision tree", False
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"max_depth": 4, "min_samples_leaf": 30}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [10, 30, 100]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(**self.params, random_state=seed)


class KNN(_TabClassifier):
    name, label, stochastic = "knn", "k-nearest neighbours", False
    citation = "cited in Omole & Enke 2024 literature review (classical ML)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_neighbors": 50, "weights": "uniform"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"n_neighbors": [15, 50, 100, 200], "weights": ["uniform", "distance"]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=self.k_, weights=self.params["weights"], n_jobs=1)

    def fit(self, train: Split, valid: Split | None, seed: int) -> "KNN":
        self.k_ = min(int(self.params["n_neighbors"]), max(1, len(train) - 1))   # small splits
        return super().fit(train, valid, seed)  # type: ignore[return-value]


class SVM(_TabClassifier):
    """RBF support vector classifier; probabilities by Platt scaling (5-fold, not shuffled).

    ``CalibratedClassifierCV(SVC(), ensemble=False)`` is sklearn's replacement for the
    deprecated ``SVC(probability=True)``; the folds are unshuffled so the fit is deterministic.
    """

    name, label, stochastic = "svm", "SVM (RBF)", False
    citation = "cited in Omole & Enke 2024 literature review (SVM)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"C": 1.0, "gamma": "scale"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.001]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import SVC

        svc = SVC(C=self.params["C"], gamma=self.params["gamma"], kernel="rbf", random_state=seed)
        # stratified unshuffled folds; at most as many as the minority class has samples
        return CalibratedClassifierCV(svc, method="sigmoid", cv=min(5, self.min_class_), ensemble=False)


class XGBoost(_TabClassifier):
    """XGBoost; early stopping on ``valid`` when given (30 rounds), else all ``n_estimators``."""

    name, label, stochastic = "xgboost", "XGBoost", True
    citation = "cited in Omole & Enke 2024 literature review (gradient boosting)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_estimators": 400, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 1.0}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"max_depth": [2, 3, 5], "learning_rate": [0.01, 0.03, 0.1],
                "subsample": [0.7, 1.0], "colsample_bytree": [0.5, 0.8], "min_child_weight": [1, 5, 20]}

    def _estimator(self, seed: int) -> Any:
        from xgboost import XGBClassifier

        return XGBClassifier(**self.params, n_jobs=1, random_state=seed, tree_method="hist",
                             eval_metric="logloss", verbosity=0)

    def _fit_estimator(self, est: Any, X: np.ndarray, y: np.ndarray, valid: Split | None) -> Any:
        if valid is not None and len(valid) > 10 and len(np.unique(valid.y)) == 2:
            est.set_params(early_stopping_rounds=30)
            return est.fit(X, y, eval_set=[(self._design(valid), np.asarray(valid.y, int))], verbose=False)
        return est.fit(X, y)


class LightGBM(_TabClassifier):
    """LightGBM; early stopping on ``valid`` when given (30 rounds)."""

    name, label, stochastic = "lightgbm", "LightGBM", True
    citation = "Omole & Enke 2024 (LightGBM used for feature selection); cited as a classifier in the literature"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"num_leaves": [7, 15, 31], "learning_rate": [0.01, 0.03, 0.1],
                "min_child_samples": [10, 20, 50], "colsample_bytree": [0.5, 0.8]}

    def _estimator(self, seed: int) -> Any:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**self.params, subsample_freq=1, n_jobs=1, random_state=seed,
                              deterministic=True, force_row_wise=True, verbose=-1)

    def _fit_estimator(self, est: Any, X: np.ndarray, y: np.ndarray, valid: Split | None) -> Any:
        if valid is not None and len(valid) > 10 and len(np.unique(valid.y)) == 2:
            import lightgbm as lgb

            return est.fit(X, y, eval_set=[(self._design(valid), np.asarray(valid.y, int))],
                           callbacks=[lgb.early_stopping(30, verbose=False)])
        return est.fit(X, y)


class GPClassifier(_TabClassifier):
    """Gaussian process classifier (Laplace approximation, RBF kernel, ML-II hyperparameters).

    Exact GPC is O(n^3) per Newton step, so it is trained on the **most recent**
    ``max_train`` samples of the training split (default 600; deterministic, and the
    recent regime is the most relevant one). Isotropic RBF on the standardised features.
    """

    name, label, stochastic = "gp", "Gaussian process classifier", False
    citation = "cited in Omole & Enke 2024 literature review (GP)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"max_train": 600, "length_scale": "sqrt_f"}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"max_train": [400, 600, 900]}

    def _estimator(self, seed: int) -> Any:
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel

        ls = np.sqrt(self.n_feat_) if self.params["length_scale"] == "sqrt_f" else float(self.params["length_scale"])
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=ls, length_scale_bounds=(1e-1, 1e3))
        return GaussianProcessClassifier(kernel=kernel, n_restarts_optimizer=0, random_state=seed)

    def fit(self, train: Split, valid: Split | None, seed: int) -> "GPClassifier":
        m = int(self.params["max_train"])
        sub = train.subset(np.arange(max(0, len(train) - m), len(train)))
        self.n_feat_ = max(1, train.n_features)
        self.n_used_ = len(sub)
        return super().fit(sub, valid, seed)  # type: ignore[return-value]

    def train_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"n_train_used": self.n_used_}
        if self.est_ is not None:
            info["kernel"] = str(self.est_.kernel_)
        return info


class BARTTree(_TabClassifier):
    """Binary auto-regressive tree (Derbentsev et al. 2020).

    BART adapts CART to time series: a binary-split regression tree whose predictors are
    lagged values of the series. Here the "series" is the market sequence (5-min steps):

    * target: ``ret_bp`` of the market (the magnitude; Derbentsev et al. forecast magnitude),
      converted to P(Up) like the other regressors: Up iff predicted ret_bp >= 0, probability
      ``sigmoid(b * prediction)`` with ``b >= 0`` fitted on out-of-fold training predictions;
    * predictors: autoregressive lags of the outcome — ``extra["prev_ret_bp"]`` (n, K) when
      supplied (nan -> 0 with a missing flag) — plus the features at tau and the feature rows
      of the previous ``n_lags`` markets (``X_seq[:, -1-k]``, k = 1..n_lags, capped by W - 1).
      Feature rows of previous markets are known at tau, so there is no look-ahead.

    ``kind = "seq"`` because it reads ``X_seq`` (window W bounds the AR order).
    """

    name, label, stochastic = "bart_tree", "BART (binary auto-regressive tree)", False
    kind = "seq"
    citation = "Derbentsev et al. 2020, cited in Omole & Enke 2024"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_lags": 3, "max_depth": 4, "min_samples_leaf": 40, "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"n_lags": [1, 3, 6], "max_depth": [2, 3, 4, 6], "min_samples_leaf": [20, 40, 100]}

    def _design(self, split: Split) -> np.ndarray:
        X = _as_f64(split.X_tab)
        W = split.X_seq.shape[1] if split.X_seq.ndim == 3 else 1
        cols = [X]
        for k in range(1, min(int(self.params["n_lags"]), W - 1) + 1):
            cols.append(_as_f64(split.X_seq[:, -1 - k, :]))
        prev = split.extra.get("prev_ret_bp")
        if prev is not None:
            prev = np.asarray(prev, dtype=np.float64)
            prev = prev[:, None] if prev.ndim == 1 else prev
            if prev.shape[0] == len(split):
                cols += [np.where(np.isfinite(prev), prev, 0.0), (~np.isfinite(prev)).astype(np.float64)]
        return np.concatenate(cols, axis=1)

    def _tree(self, seed: int) -> Any:
        from sklearn.tree import DecisionTreeRegressor

        return DecisionTreeRegressor(max_depth=self.params["max_depth"],
                                     min_samples_leaf=self.params["min_samples_leaf"], random_state=seed)

    def fit(self, train: Split, valid: Split | None, seed: int) -> "BARTTree":
        X = self._design(train)
        t = np.asarray(train.ret_bp, dtype=np.float64)
        t = np.where(np.isfinite(t), t, 0.0)
        self.n_cols_ = X.shape[1]
        self.prior_ = float(np.mean(train.y)) if len(train) else 0.5
        self.est_, self.b_ = None, 0.0
        if X.shape[1] == 0 or len(t) < 2:
            return self                                # nothing to split on: predict the prior
        self.est_, self.b_ = _fit_regressor_with_calibration(
            lambda: self._tree(seed), lambda e, A, b: e.fit(A, b), lambda e, A: e.predict(A),
            X, t, np.asarray(train.y), int(self.params["cal_folds"]))
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        X = self._design(split)
        if X.shape[1] != self.n_cols_:
            raise ValueError("bart_tree: design width differs from training (extra['prev_ret_bp'] / window)")
        if self.est_ is None:
            return _finish(np.full(len(split), self.prior_))
        return _finish(special.expit(self.b_ * self.est_.predict(X)))


# --------------------------------------------------------------------------------------
# lit_ml: regressors of ret_bp -> direction
# --------------------------------------------------------------------------------------

def _fit_regressor_with_calibration(
    make: Callable[[], Any], fit: Callable[[Any, np.ndarray, np.ndarray], Any],
    pred: Callable[[Any, np.ndarray], np.ndarray], X: np.ndarray, t: np.ndarray, y: np.ndarray, folds: int,
) -> tuple[Any, float]:
    """Fit a regressor on target ``t`` and the sign-preserving calibration ``sigmoid(b * f(x))``.

    ``b`` is fitted on out-of-fold predictions over ``folds`` contiguous training blocks
    (in-sample predictions of flexible regressors are over-confident); ``folds < 2`` uses
    in-sample predictions. Returns (estimator fitted on all of train, b).
    """
    with _quiet():
        est = fit(make(), X, t)
        if folds >= 2 and len(t) >= 4 * folds:
            oof = np.empty(len(t))
            for blk in _blocked_folds(len(t), folds):
                mask = np.ones(len(t), bool)
                mask[blk] = False
                oof[blk] = pred(fit(make(), X[mask], t[mask]), X[blk])
        else:
            oof = pred(est, X)
    return est, fit_sign_slope(oof, y)


class _Regressor(Model):
    """Regress ``ret_bp`` (scaled by its training sd, sign kept) on ``X_tab``; Up iff pred >= 0.

    ``P(Up) = sigmoid(b * pred)`` with ``b >= 0`` fitted on out-of-fold training predictions
    (:func:`_fit_regressor_with_calibration`, ``cal_folds`` contiguous blocks).
    """

    family: ClassVar[str] = "lit_ml"
    kind: ClassVar[str] = "tab"
    stochastic: ClassVar[bool] = False

    def _make(self, n_features: int) -> Any:
        raise NotImplementedError

    def _fit_one(self, est: Any, X: np.ndarray, t: np.ndarray) -> Any:
        return est.fit(X, t)

    def _predict_one(self, est: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(est.predict(X), dtype=np.float64)

    def _rows(self, train: Split) -> np.ndarray:
        """Training rows used (all by default; GP regression keeps only the most recent)."""
        return np.arange(len(train))

    def fit(self, train: Split, valid: Split | None, seed: int) -> "_Regressor":
        self.seed_ = seed
        rows = self._rows(train)
        X = _as_f64(train.X_tab)[rows]
        t = np.asarray(train.ret_bp, dtype=np.float64)[rows]
        t = np.where(np.isfinite(t), t, 0.0)
        self.t_scale_ = float(np.std(t)) or 1.0
        self.est_ = None
        self.prior_ = float(np.mean(train.y)) if len(train) else 0.5
        if X.shape[1] == 0 or len(rows) < 8:
            return self
        self.est_, self.b_ = _fit_regressor_with_calibration(
            lambda: self._make(X.shape[1]), self._fit_one, self._predict_one,
            X, t / self.t_scale_, np.asarray(train.y)[rows], int(self.params.get("cal_folds", 3)))
        return self

    def predict_ret_bp(self, split: Split) -> np.ndarray:
        """Predicted ``ret_bp`` (bp) for each sample (0 when the model fell back to the prior)."""
        if self.est_ is None:
            return np.zeros(len(split))
        with _quiet():
            return self._predict_one(self.est_, _as_f64(split.X_tab)) * self.t_scale_

    def predict_proba(self, split: Split) -> np.ndarray:
        if self.est_ is None:
            return _finish(np.full(len(split), self.prior_))
        with _quiet():
            f = self._predict_one(self.est_, _as_f64(split.X_tab))
        return _finish(special.expit(self.b_ * f))

    def train_info(self) -> dict[str, Any]:
        return {"calibration_slope": getattr(self, "b_", None), "ret_bp_scale": getattr(self, "t_scale_", None)}


class LinReg(_Regressor):
    """Linear regression of ret_bp (ridge-stabilised: ``alpha`` small, features collinear)."""

    name, label = "linreg", "Linear regression"
    citation = "cited in Omole & Enke 2024 literature review (regression)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"alpha": 1.0, "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"alpha": [0.01, 1.0, 10.0, 100.0, 1000.0]}

    def _make(self, n_features: int) -> Any:
        from sklearn.linear_model import Ridge

        return Ridge(alpha=self.params["alpha"])


class SVRModel(_Regressor):
    name, label = "svr", "SVR"
    citation = "cited in Omole & Enke 2024 literature review (SVR vs LSSVR vs TWSVR)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"C": 1.0, "epsilon": 0.1, "gamma": "scale", "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"C": [0.1, 1.0, 10.0], "epsilon": [0.05, 0.1, 0.5], "gamma": ["scale", 0.01, 0.001]}

    def _make(self, n_features: int) -> Any:
        from sklearn.svm import SVR

        return SVR(C=self.params["C"], epsilon=self.params["epsilon"], gamma=self.params["gamma"])


class _LSSVREstimator:
    """Least-squares SVR (Suykens): solve ``[[0, 1'], [1, K + I/gamma_reg]] [b; a] = [0; y]``.

    Exactly the LS-SVM regression dual (kernel ridge with an unpenalised bias). RBF kernel.
    """

    def __init__(self, reg: float, gamma: float | str) -> None:
        self.reg, self.gamma = reg, gamma

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_LSSVREstimator":
        n = len(y)
        self.g_ = _gamma_scale(X, self.gamma)
        K = _rbf_kernel(X, X, self.g_)
        A = np.empty((n + 1, n + 1))
        A[0, 0] = 0.0
        A[0, 1:] = A[1:, 0] = 1.0
        A[1:, 1:] = K + np.eye(n) / self.reg
        sol = linalg.solve(A, np.r_[0.0, y], assume_a="sym")
        self.b_, self.alpha_, self.X_ = sol[0], sol[1:], X
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _rbf_kernel(X, self.X_, self.g_) @ self.alpha_ + self.b_


class LSSVR(_Regressor):
    name, label = "lssvr", "LS-SVR"
    citation = "cited in Omole & Enke 2024 literature review (SVR vs LSSVR vs TWSVR)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"reg": 1.0, "gamma": "scale", "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"reg": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.001]}

    def _make(self, n_features: int) -> Any:
        return _LSSVREstimator(float(self.params["reg"]), self.params["gamma"])


class _TwinSVREstimator:
    """Twin support vector regression (Peng 2010, Neural Networks 23:365-372), kernel version.

    Two non-parallel functions bound the data from below (f1) and above (f2):

    * ``G = [K(A, B) 1]`` with a **reduced kernel**: ``B`` = ``n_landmarks`` training rows
      evenly spaced in time (standard for twin SVMs, Mangasarian & Wild; keeps G n x (m+1)).
    * Dual QP 1 (down-bound, f = y - eps1):
      ``min_a 1/2 a' H a - f' H a + f' a,  0 <= a <= C1``,  ``H = G (G'G + delta I)^-1 G'``;
      ``[w1; b1] = (G'G + delta I)^-1 G' (f - a)``.
    * Dual QP 2 (up-bound, h = y + eps2):
      ``min_g 1/2 g' H g + h' H g - h' g,  0 <= g <= C2``;  ``[w2; b2] = (G'G + delta I)^-1 G' (h + g)``.
    * Prediction: ``(f1(x) + f2(x)) / 2``.

    ``delta`` is the small ridge Peng adds to keep G'G invertible. The box-constrained QPs are
    solved to tolerance with L-BFGS-B (exact for this convex problem); ``H`` is never formed —
    products use ``G (M^-1 (G' v))`` at O(n m).
    """

    def __init__(self, C: float, eps: float, gamma: float | str, n_landmarks: int, delta: float) -> None:
        self.C, self.eps, self.gamma, self.m, self.delta = C, eps, gamma, n_landmarks, delta

    def _G(self, X: np.ndarray) -> np.ndarray:
        return np.c_[_rbf_kernel(X, self.B_, self.g_), np.ones(len(X))]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_TwinSVREstimator":
        n = len(y)
        self.g_ = _gamma_scale(X, self.gamma)
        self.B_ = X[np.unique(np.linspace(0, n - 1, min(self.m, n)).round().astype(int))]
        G = self._G(X)
        M = G.T @ G
        M[np.diag_indices_from(M)] += self.delta * max(1.0, float(np.trace(M)) / len(M))
        cho = linalg.cho_factor(M)

        def Hv(v: np.ndarray) -> np.ndarray:
            return G @ linalg.cho_solve(cho, G.T @ v)

        def solve_box(lin: np.ndarray, sgn: float) -> np.ndarray:
            # min 1/2 a'Ha + sgn * (u'H a) - sgn * u'a  over 0 <= a <= C, u = lin
            Hu = Hv(lin)

            def fg(a: np.ndarray) -> tuple[float, np.ndarray]:
                Ha = Hv(a)
                grad = Ha + sgn * (Hu - lin)
                return float(0.5 * a @ Ha + sgn * (Hu - lin) @ a), grad

            res = optimize.minimize(fg, np.zeros(n), jac=True, method="L-BFGS-B",
                                    bounds=[(0.0, self.C)] * n, options={"maxiter": 500})
            return res.x

        f = y - self.eps
        h = y + self.eps
        a = solve_box(f, -1.0)                # 1/2 a'Ha - f'Ha + f'a
        g = solve_box(h, +1.0)                # 1/2 g'Hg + h'Hg - h'g
        u1 = linalg.cho_solve(cho, G.T @ (f - a))
        u2 = linalg.cho_solve(cho, G.T @ (h + g))
        self.u_ = 0.5 * (u1 + u2)
        self.n_bound_ = (int(np.sum(a > 1e-8)), int(np.sum(g > 1e-8)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._G(X) @ self.u_


class TwinSVR(_Regressor):
    name, label = "twsvr", "Twin SVR"
    citation = "Peng 2010; cited in Omole & Enke 2024 literature review (SVR vs LSSVR vs TWSVR)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"C": 1.0, "eps": 0.1, "gamma": "scale", "n_landmarks": 300, "delta": 1e-3, "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"C": [0.1, 1.0, 10.0], "eps": [0.05, 0.1, 0.5], "gamma": ["scale", 0.01],
                "delta": [1e-4, 1e-3, 1e-2]}

    def _make(self, n_features: int) -> Any:
        p = self.params
        return _TwinSVREstimator(float(p["C"]), float(p["eps"]), p["gamma"], int(p["n_landmarks"]), float(p["delta"]))


class GPRegressor(_Regressor):
    """GP regression of ret_bp (RBF + white noise, ML-II), on the most recent ``max_train`` rows."""

    name, label = "gp_reg", "GP regression"
    citation = "cited in Omole & Enke 2024 literature review (GP regression with GA features)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"max_train": 800, "cal_folds": 3}

    @classmethod
    def search_space(cls) -> dict[str, list[Any]]:
        return {"max_train": [400, 800, 1200]}

    def _rows(self, train: Split) -> np.ndarray:
        return np.arange(max(0, len(train) - int(self.params["max_train"])), len(train))

    def _make(self, n_features: int) -> Any:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        kernel = (ConstantKernel(0.1, (1e-4, 1e1)) * RBF(np.sqrt(n_features), (1e-1, 1e3))
                  + WhiteKernel(1.0, (1e-3, 1e1)))
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                                        random_state=self.seed_)


# --------------------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------------------

class _Baseline(Model):
    family: ClassVar[str] = "baseline"
    kind: ClassVar[str] = "tab"
    stochastic: ClassVar[bool] = False


def _ema(X: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average along axis 1 (pandas ``adjust=False``), vectorised over rows."""
    a = 2.0 / (span + 1.0)
    out = np.empty_like(X)
    out[:, 0] = X[:, 0]
    for t in range(1, X.shape[1]):
        out[:, t] = a * X[:, t] + (1.0 - a) * out[:, t - 1]
    return out


def macd_histogram(price_hist: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    """MACD histogram (MACD line - signal line) at the last bar, in bp of the last price.

    MACD line = EMA_fast - EMA_slow of the 1-min closes; signal = EMA_signal(MACD line)
    (Omole & Enke 2024 eqs. 6-7, with 1-minute bars instead of days).
    """
    P = _clean_prices(price_hist)
    macd = _ema(P, fast) - _ema(P, slow)
    sig = _ema(macd, signal)
    with np.errstate(all="ignore"):
        return (macd[:, -1] - sig[:, -1]) / P[:, -1] * 1e4


class MACD(_Baseline):
    """Paper's baseline: Up iff MACD(12, 26) line > signal(9) on 1-min BTC closes at tau.

    ``P(Up) = sigmoid(hist / scale)`` with the histogram in bp of price and ``1/scale >= 0``
    fitted by maximum likelihood on the training split (sign rule unchanged).
    """

    name, label, kind = "macd", "MACD 12/26/9", "series"
    citation = "Omole & Enke 2024 eqs. 6-7 (baseline strategy)"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"fast": 12, "slow": 26, "signal": 9}

    def _hist(self, split: Split) -> np.ndarray:
        p = self.params
        return macd_histogram(split.price_hist, p["fast"], p["slow"], p["signal"])

    def fit(self, train: Split, valid: Split | None, seed: int) -> "MACD":
        self.b_ = fit_sign_slope(self._hist(train), train.y)
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        h = self._hist(split)
        return _finish(np.where(np.isfinite(h), special.expit(self.b_ * h), 0.5))

    def train_info(self) -> dict[str, Any]:
        return {"scale_bp": (1.0 / self.b_) if self.b_ > 0 else None}


class Market(_Baseline):
    """P(Up) = the Up mid at tau (the market's own forecast); 0.5 where there is no book."""

    name, label = "market", "Market price"
    citation = "polylab baseline (the price the user would pay)"

    def fit(self, train: Split, valid: Split | None, seed: int) -> "Market":
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        return _finish(split.mkt_p_up)


class Majority(_Baseline):
    """Training majority class; P(Up) = training share of Up."""

    name, label = "majority", "Majority class"
    citation = "polylab baseline"

    def fit(self, train: Split, valid: Split | None, seed: int) -> "Majority":
        self.p_ = float(np.mean(train.y)) if len(train) else 0.5
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        return _finish(np.full(len(split), self.p_))

    def train_info(self) -> dict[str, Any]:
        return {"p_up": self.p_}


class Coin(_Baseline):
    name, label = "coin", "Coin flip (0.5)"
    citation = "polylab baseline"

    def fit(self, train: Split, valid: Split | None, seed: int) -> "Coin":
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        return np.full(len(split), 0.5)


class PrevOutcome(_Baseline):
    """Repeat the previous market's result.

    Source of the previous outcome, in order: ``extra["prev1_up"]``; ``extra["prev_ret_bp"][:, 0]
    >= 0``; the feature column matched by :data:`PREV_UP_PATTERNS` (e.g. ``f_prev1_up``) —
    standardised, so it is binarised at the midpoint of its training min and max (works for
    0/1 and -1/+1 codings); values within 0.1% of the range of that midpoint (the "0 =
    unknown" imputation of a -1/0/+1 coding) count as unknown. P(Up) = q if the previous was
    Up else 1 - q, where q is the
    rule's training accuracy (floored at 0.501 so the rule stays "repeat"); 0.5 if unknown.
    """

    name, label = "prev_outcome", "Previous outcome"
    citation = "polylab baseline (persistence)"

    def _prev(self, split: Split) -> np.ndarray | None:
        v = _extra_vec(split, "prev1_up")
        if v is not None:
            return np.where(np.isfinite(v), (v > 0.5).astype(float), np.nan)
        v = _extra_vec(split, "prev_ret_bp")
        if v is not None:
            return np.where(np.isfinite(v), (v >= 0).astype(float), np.nan)
        j = _find_feature(list(split.feature_names), PREV_UP_PATTERNS)
        if j is None or self.mid_ is None:
            return None
        z = np.asarray(split.X_tab[:, j], dtype=np.float64) - self.mid_
        return np.where(z > self.tol_, 1.0, np.where(z < -self.tol_, 0.0, np.nan))

    def fit(self, train: Split, valid: Split | None, seed: int) -> "PrevOutcome":
        self.mid_: float | None = None
        j = _find_feature(list(train.feature_names), PREV_UP_PATTERNS)
        self.source_ = ("extra" if ("prev1_up" in train.extra or "prev_ret_bp" in train.extra)
                        else (train.feature_names[j] if j is not None else None))
        if j is not None:
            col = np.asarray(train.X_tab[:, j], dtype=np.float64)
            col = col[np.isfinite(col)]
            if col.size:
                self.mid_ = 0.5 * (float(col.min()) + float(col.max()))
                self.tol_ = 1e-3 * (float(col.max()) - float(col.min()))
        prev = self._prev(train)
        self.q_ = 0.5
        if prev is not None:
            ok = np.isfinite(prev)
            if ok.any():
                self.q_ = max(float(np.mean(prev[ok] == train.y[ok])), 0.501)
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        prev = self._prev(split)
        if prev is None:
            return np.full(len(split), 0.5)
        return _finish(np.where(prev == 1.0, self.q_, np.where(prev == 0.0, 1.0 - self.q_, 0.5)))

    def train_info(self) -> dict[str, Any]:
        return {"source": self.source_, "q": self.q_}


class SpotVsTwap(_Baseline):
    """Up iff BTC spot > TWAP at tau (offset 0) / spot > price to beat (offset > 0).

    Signal ``s`` (USD) from ``extra["spot_minus_twap"]`` (offset 0) or
    ``extra["spot_minus_ptb"]`` (offset > 0) when supplied, else ``price_hist[:, -1] - ptb``
    (identical in meaning: ptb = TWAP(t0) and at offset 0 tau = t0). ``s`` is expressed in bp
    of ptb; ``P(Up) = sigmoid(b * s)``, ``b >= 0`` fitted on train (sign rule unchanged).
    """

    name, label, kind = "spot_vs_twap", "Spot vs TWAP", "series"
    citation = "polylab baseline (TWAP lags spot ~30 s)"

    @staticmethod
    def _signal(split: Split) -> np.ndarray:
        key = "spot_minus_twap" if split.offset_s == 0 else "spot_minus_ptb"
        s = _extra_vec(split, key)
        ptb = np.asarray(split.ptb, dtype=np.float64)
        if s is None:
            s = _clean_prices(split.price_hist)[:, -1] - ptb
        with np.errstate(all="ignore"):
            return s / ptb * 1e4

    def fit(self, train: Split, valid: Split | None, seed: int) -> "SpotVsTwap":
        self.b_ = fit_sign_slope(self._signal(train), train.y)
        return self

    def predict_proba(self, split: Split) -> np.ndarray:
        s = self._signal(split)
        return _finish(np.where(np.isfinite(s), special.expit(self.b_ * s), 0.5))

    def train_info(self) -> dict[str, Any]:
        return {"slope_per_bp": self.b_}


# --------------------------------------------------------------------------------------

MODELS: dict[str, type[Model]] = {
    c.name: c
    for c in (
        Arima,
        LogReg, LDA, QDA, RandomForest, SVM, XGBoost, DecisionTree, KNN, ExtraTrees, GPClassifier,
        BARTTree, LightGBM,
        LinReg, SVRModel, LSSVR, TwinSVR, GPRegressor,
        MACD, Market, Majority, PrevOutcome, Coin, SpotVsTwap,
    )
}
