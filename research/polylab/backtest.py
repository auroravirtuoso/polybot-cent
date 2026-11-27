"""Trading simulation on Polymarket BTC 5-minute Up/Down markets (SPEC.md section 10).

The paper's strategies (Omole & Enke 2024, "Backtesting approach" and Table 6) adapted to
binary outcome shares:

* A position is ``shares`` of the Up token (``long``) or the Down token (``short``),
  bought at the decision time tau = t0 + offset at the **ask** (taker). The Down book is
  the mirror of the Up book: ``down_ask = 1 - up_bid``, ``down_bid = 1 - up_ask``.
* A share pays $1 if its side wins, else $0 (settlement / redemption costs nothing).
* Markets are consecutive, non-overlapping 5-minute periods, and a position always closes
  by its period's end, before the next market's tau. So there is at most one position
  per period, and compounding is a cumulative product over markets (no event loop).

Strategies (``BacktestConfig.strategy``)
---------------------------------------
``buy_and_sell``      signal from this run's ``p_up``, hold to settlement.
``price_protection``  same signal; the paper's "never sell below the entry price" becomes a
                      take-profit: sell at the bid at the first second strictly after tau
                      where the held token's bid >= entry + delta, else hold to settlement.
                      (Holding a binary share to settlement cannot be "protected" from a
                      loss, so the only sale that respects the rule is one above entry.)
``macd``              the paper's baseline: signals from another run (the ``macd`` model's
                      predictions, passed as ``signal_preds``), held to settlement.
``oracle``            the paper's "ground truth" simulation: signal = the real outcome.
``market``            follow the market favourite (signal = ``mkt_p_up``); an extra
                      reference, not in the paper.

Positions: ``long`` (only Up bets), ``short`` (only Down bets), ``long_short`` (both).

Costs
-----
``fee_model="polymarket"`` - Polymarket's taker fee as documented at
https://docs.polymarket.com/trading/fees (checked 2026-11-27):
``fee = C * feeRate * p * (1 - p)`` USDC, C = shares traded, p = share price, with
``feeRate = 0.05`` for BTC 5- and 15-minute Up/Down markets (0.01 other crypto), makers
pay nothing. We charge it on every taker fill (the entry buy and a take-profit sell),
not on settlement. The docs' 5-decimal rounding (min fee 0.00001 USDC) is ignored.
``fee_model="none"`` disables it. Independently, ``cost_pct`` is a flat proportional cost
on the notional of every executed order (entry and early exit), and ``tax_pct`` is taken
from each trade's realised profit after fees (the paper: 30% tax, 0.5% cost, see
:data:`PAPER_PRESET`).

Sizing: ``fixed`` = ``stake`` dollars of notional (shares * entry price) per trade;
``fraction`` = ``fraction`` of current equity per trade (compounding, like the paper's
reinvestment). Fees and costs are paid on top of the notional, and a position is capped
so that notional + entry fee + entry cost never exceeds the current equity (equity can
reach 0 but never go negative). Once nothing is left, no further trades are made
(``n_skipped_bankrupt``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from .config import PERIOD_S

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "PathArrays",
    "PAPER_PRESET",
    "POLYMARKET_CRYPTO_5M_FEE_RATE",
    "STRATEGIES",
    "POSITIONS",
    "taker_fee",
    "run_backtest",
    "strategy_table",
    "config_dict",
]

Strategy = Literal["buy_and_sell", "price_protection", "macd", "oracle", "market"]
Position = Literal["long", "short", "long_short"]

STRATEGIES: tuple[str, ...] = ("buy_and_sell", "price_protection", "macd", "oracle", "market")
POSITIONS: tuple[str, ...] = ("long", "short", "long_short")

#: Polymarket taker fee rate for BTC 5-minute Up/Down markets (docs.polymarket.com/trading/fees).
POLYMARKET_CRYPTO_5M_FEE_RATE = 0.05

#: Paper's simulation settings: 0.5% transaction cost, 30% tax on each realised profit,
#: reinvestment of capital (fraction sizing). No exchange fee model (they used a flat cost).
PAPER_PRESET: dict[str, Any] = {"fee_model": "none", "cost_pct": 0.005, "tax_pct": 0.30,
                                "sizing": "fraction"}

_TOL = 1e-9  # price comparisons (0.45 + 0.10 must reach a 0.55 bid)
_MIN_NOTIONAL = 1e-9  # $; below this the account is treated as bankrupt (no trade)


@dataclass(frozen=True)
class BacktestConfig:
    """All knobs of one simulation (defaults: Polymarket fees, $10 fixed bets, long+short)."""

    strategy: Strategy = "buy_and_sell"
    position: Position = "long_short"
    sizing: Literal["fixed", "fraction"] = "fixed"
    stake: float = 10.0                 # fixed: $ notional per trade
    fraction: float = 0.02              # fraction: share of current equity per trade
    start_capital: float = 1000.0
    threshold: float = 0.5              # Up iff P(Up) >= threshold
    min_confidence: float = 0.0         # trade only if |P(Up) - threshold| >= this
    edge_min: float | None = None       # trade only if P(side) - ask >= edge_min
    delta: float = 0.10                 # take-profit distance for price_protection
    exit_rule: Literal["auto", "hold", "take_profit"] = "auto"  # auto: take_profit iff price_protection
    fee_model: Literal["polymarket", "none"] = "polymarket"
    fee_rate: float = POLYMARKET_CRYPTO_5M_FEE_RATE
    cost_pct: float = 0.0               # flat cost per executed order, fraction of notional
    tax_pct: float = 0.0                # tax on each trade's realised profit
    periods_per_year: int = 288 * 365   # Sharpe annualisation (5-minute periods)

    @classmethod
    def paper(cls, **overrides: Any) -> "BacktestConfig":
        """Config with the paper's settings (:data:`PAPER_PRESET`) plus ``overrides``."""
        return cls(**{**PAPER_PRESET, **overrides})

    def with_(self, **changes: Any) -> "BacktestConfig":
        return replace(self, **changes)

    @property
    def take_profit(self) -> bool:
        if self.exit_rule == "auto":
            return self.strategy == "price_protection"
        return self.exit_rule == "take_profit"

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; one of {STRATEGIES}")
        if self.position not in POSITIONS:
            raise ValueError(f"unknown position {self.position!r}; one of {POSITIONS}")
        if self.sizing not in ("fixed", "fraction"):
            raise ValueError(f"unknown sizing {self.sizing!r}")
        if self.fee_model not in ("polymarket", "none"):
            raise ValueError(f"unknown fee_model {self.fee_model!r}")
        if self.exit_rule not in ("auto", "hold", "take_profit"):
            raise ValueError(f"unknown exit_rule {self.exit_rule!r}")
        if not 0 < self.fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        if self.stake <= 0 or self.start_capital <= 0:
            raise ValueError("stake and start_capital must be positive")


def taker_fee(shares: np.ndarray | float, price: np.ndarray | float,
              rate: float = POLYMARKET_CRYPTO_5M_FEE_RATE) -> np.ndarray:
    """Polymarket taker fee in USDC: ``shares * rate * price * (1 - price)``."""
    p = np.asarray(price, dtype=float)
    return np.asarray(shares, dtype=float) * rate * p * (1.0 - p)


@dataclass(frozen=True)
class PathArrays:
    """Per-market 1 s book paths as dense arrays (build once, reuse across backtests).

    ``up_bid[i, s]`` / ``up_ask[i, s]`` = Up token best bid/ask at t0 + s for market
    ``ids[i]`` (s = 0..PERIOD_S); NaN where unknown.
    """

    ids: np.ndarray        # (m,) int64, ascending, unique
    up_bid: np.ndarray     # (m, PERIOD_S + 1) float64
    up_ask: np.ndarray     # (m, PERIOD_S + 1) float64

    @classmethod
    def from_frame(cls, paths: pd.DataFrame) -> "PathArrays":
        """From ``build_paths()`` output: columns ``market_id, sec, up_bid, up_ask``."""
        mid = paths["market_id"].to_numpy(dtype=np.int64)
        sec = paths["sec"].to_numpy(dtype=np.int64)
        keep = (sec >= 0) & (sec <= PERIOD_S)
        mid, sec = mid[keep], sec[keep]
        ids = np.unique(mid)
        row = np.searchsorted(ids, mid)
        shape = (len(ids), PERIOD_S + 1)
        bid = np.full(shape, np.nan)
        ask = np.full(shape, np.nan)
        bid[row, sec] = paths["up_bid"].to_numpy(dtype=float)[keep]
        ask[row, sec] = paths["up_ask"].to_numpy(dtype=float)[keep]
        return cls(ids=ids, up_bid=bid, up_ask=ask)

    def rows(self, market_ids: np.ndarray) -> np.ndarray:
        """Row index of each market id, -1 if the market has no path."""
        market_ids = np.asarray(market_ids, dtype=np.int64)
        if len(self.ids) == 0:
            return np.full(len(market_ids), -1)
        pos = np.clip(np.searchsorted(self.ids, market_ids), 0, len(self.ids) - 1)
        return np.where(self.ids[pos] == market_ids, pos, -1)


@dataclass
class BacktestResult:
    """Output of :func:`run_backtest`.

    ``equity``: one row per market (period) in time order - ``market_id, t0_ms, ts_ms``
    (period end, when the trade's P&L is realised), ``position`` (+1 Up / -1 Down / 0),
    ``pnl``, ``equity`` (after the period), ``ret`` (pnl / equity before), ``drawdown``.
    ``trades``: one row per trade (see :func:`run_backtest`). ``metrics``: summary dict.
    """

    equity: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float]
    config: BacktestConfig = field(default_factory=BacktestConfig)


def _signal(preds: pd.DataFrame, cfg: BacktestConfig,
            signal_preds: pd.DataFrame | pd.Series | None) -> np.ndarray:
    """P(Up) used for the trade decision, aligned to ``preds`` rows."""
    if cfg.strategy in ("buy_and_sell", "price_protection"):
        return preds["p_up"].to_numpy(dtype=float)
    if cfg.strategy == "oracle":
        return preds["y"].to_numpy(dtype=float)
    if cfg.strategy == "market":
        return preds["mkt_p_up"].to_numpy(dtype=float)
    # macd: another run's predictions, matched on market_id
    if signal_preds is None:
        raise ValueError("strategy 'macd' needs signal_preds (the macd run's predictions)")
    if isinstance(signal_preds, pd.DataFrame):
        sig = pd.Series(signal_preds["p_up"].to_numpy(dtype=float),
                        index=signal_preds["market_id"].to_numpy(dtype=np.int64))
    else:
        sig = signal_preds.astype(float)
    sig = sig[~sig.index.duplicated(keep="last")]
    return sig.reindex(preds["market_id"].to_numpy(dtype=np.int64)).to_numpy(dtype=float)


def _equity_path(r: np.ndarray, traded: np.ndarray, outlay: np.ndarray,
                 cfg: BacktestConfig) -> tuple[np.ndarray, np.ndarray]:
    """Notional per period and equity after each period, given per-$ returns ``r``.

    ``r[k]`` is the trade's P&L per dollar of notional (0 where nothing is traded) and
    ``outlay[k]`` the cash needed at entry per dollar of notional (1 + entry fee + entry
    cost). A position is never larger than the bankroll can pay for, so equity cannot go
    negative (a losing binary share costs exactly the outlay).
    """
    start = cfg.start_capital
    if cfg.sizing == "fraction":
        f_eff = np.minimum(cfg.fraction, 1.0 / outlay)       # fraction=1: all-in incl. fees
        factor = np.maximum(1.0 + np.where(traded, f_eff * r, 0.0), 0.0)
        equity = start * np.cumprod(factor)
        before = np.r_[start, equity[:-1]]
        return np.where(traded, f_eff * before, 0.0), equity
    notional = np.where(traded, cfg.stake, 0.0)
    equity = start + np.cumsum(notional * r)
    before = np.r_[start, equity[:-1]]
    if np.all(before[traded] >= cfg.stake * outlay[traded]):   # fast path: always affordable
        return notional, equity
    # rare: the bankroll falls below one stake (+ fees) -> bet what is left (sequential pass)
    eq = start
    for k in np.flatnonzero(traded):
        notional[k] = min(cfg.stake, max(eq, 0.0) / outlay[k])
        eq += notional[k] * r[k]
    equity = start + np.cumsum(notional * r)
    return notional, equity


def run_backtest(preds: pd.DataFrame, cfg: BacktestConfig | None = None,
                 paths: pd.DataFrame | PathArrays | None = None,
                 signal_preds: pd.DataFrame | pd.Series | None = None) -> BacktestResult:
    """Simulate one strategy on one run's predictions.

    Parameters
    ----------
    preds : predictions of one run (``predictions.parquet`` rows for a ``run_key``):
        ``market_id, t0_ms, y, p_up, up_bid, up_ask`` (+ ``offset_s``, default 0;
        ``mkt_p_up`` for the ``market`` strategy). Prices are the Up book at tau.
    cfg : :class:`BacktestConfig` (default config if None).
    paths : 1 s Up book paths (DataFrame ``market_id, sec, up_bid, up_ask`` or a prebuilt
        :class:`PathArrays` - prebuild it when running many backtests). Needed for
        take-profit exits; markets without a path are held to settlement.
    signal_preds : for ``strategy="macd"``: the macd run's predictions (``market_id,
        p_up``) or a Series P(Up) indexed by market id.

    Returns a :class:`BacktestResult`. ``trades`` columns: ``market_id, t0_ms, side``
    (+1 Up / -1 Down), ``token`` ("Up"/"Down"), ``p_side`` (signal's P(side)),
    ``entry_price, edge, shares, notional, exit`` ("settle"/"take_profit"), ``exit_sec``
    (seconds after t0), ``exit_price`` (1/0 at settlement or the bid sold at), ``won``
    (side won the market), ``fee`` (taker fees), ``cost`` (flat costs), ``tax, pnl, ret``
    (pnl / notional), ``equity`` (after the trade).
    """
    cfg = cfg or BacktestConfig()
    cfg.validate()
    if "run_key" in preds.columns and preds["run_key"].nunique() > 1:
        raise ValueError("preds holds several runs; pass one run_key's rows")
    df = preds.sort_values("t0_ms", kind="mergesort")
    n = len(df)
    ids = df["market_id"].to_numpy(dtype=np.int64)
    t0 = df["t0_ms"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=float)
    up_bid = df["up_bid"].to_numpy(dtype=float)
    up_ask = df["up_ask"].to_numpy(dtype=float)
    offset = (df["offset_s"].to_numpy(dtype=np.int64) if "offset_s" in df.columns
              else np.zeros(n, dtype=np.int64))
    p = _signal(df, cfg, signal_preds)

    # --- decide: side, entry price, filters -------------------------------------------------
    finite_p = np.isfinite(p)
    side = np.where(finite_p, np.where(p >= cfg.threshold, 1, -1), 0).astype(np.int8)
    if cfg.position == "long":
        side[side < 0] = 0
    elif cfg.position == "short":
        side[side > 0] = 0
    if cfg.min_confidence > 0:
        side[~(np.abs(p - cfg.threshold) >= cfg.min_confidence - _TOL)] = 0
    entry = np.where(side > 0, up_ask, 1.0 - up_bid)
    priced = np.isfinite(entry) & (entry > 0) & (entry < 1)
    n_no_price = int(np.sum((side != 0) & ~priced))
    p_side = np.where(side > 0, p, 1.0 - p)
    edge = p_side - entry
    traded = (side != 0) & priced
    if cfg.edge_min is not None:
        traded &= edge >= cfg.edge_min - _TOL
    side = np.where(traded, side, 0).astype(np.int8)
    won = ((side > 0) & (y == 1)) | ((side < 0) & (y == 0))

    # --- exit: settlement or take-profit --------------------------------------------------
    exit_price = won.astype(float)
    exit_sec = np.full(n, PERIOD_S, dtype=np.int64)
    tp = np.zeros(n, dtype=bool)
    n_no_path = 0
    if cfg.take_profit and traded.any():
        if paths is None:
            raise ValueError("take-profit exits need paths")
        pa = paths if isinstance(paths, PathArrays) else PathArrays.from_frame(paths)
        k = np.flatnonzero(traded)
        rows = pa.rows(ids[k])
        has = rows >= 0
        n_no_path = int((~has).sum())
        k, rows = k[has], rows[has]
        if len(k):
            held_bid = np.where(side[k, None] > 0, pa.up_bid[rows], 1.0 - pa.up_ask[rows])
            secs = np.arange(PERIOD_S + 1)
            window = (secs[None, :] > offset[k, None]) & (secs[None, :] < PERIOD_S)
            with np.errstate(invalid="ignore"):
                hit = window & (held_bid >= entry[k, None] + cfg.delta - _TOL) & (held_bid <= 1.0)
            any_hit = hit.any(axis=1)
            first = hit.argmax(axis=1)
            kk = k[any_hit]
            tp[kk] = True
            exit_sec[kk] = first[any_hit]
            exit_price[kk] = held_bid[any_hit, first[any_hit]]

    # --- per-share economics -> P&L per $ of notional -------------------------------------
    a = np.where(traded, entry, 1.0)                      # dummy 1.0 avoids /0 where idle
    rate = cfg.fee_rate if cfg.fee_model == "polymarket" else 0.0
    fee_ps = rate * a * (1 - a) + np.where(tp, rate * exit_price * (1 - exit_price), 0.0)
    cost_ps = cfg.cost_pct * (a + np.where(tp, exit_price, 0.0))
    net_ps = exit_price - a - fee_ps - cost_ps
    tax_ps = cfg.tax_pct * np.maximum(net_ps, 0.0)
    r = np.where(traded, (net_ps - tax_ps) / a, 0.0)
    outlay = 1.0 + (rate * a * (1 - a) + cfg.cost_pct * a) / a   # cash per $ notional at entry

    notional, equity = _equity_path(r, traded, outlay, cfg)
    # a bankrupt account (nothing left to stake) does not trade
    broke = traded & (notional <= _MIN_NOTIONAL)
    n_broke = int(broke.sum())
    if n_broke:
        traded &= ~broke
        side = np.where(traded, side, 0).astype(np.int8)
        tp &= traded
        r = np.where(traded, r, 0.0)
        notional = np.where(traded, notional, 0.0)
    shares = notional / a
    pnl = notional * r
    before = np.r_[cfg.start_capital, equity[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.where(before > 0, pnl / before, 0.0)
    peak = np.maximum.accumulate(np.r_[cfg.start_capital, equity])[1:]
    drawdown = equity / peak - 1.0

    equity_df = pd.DataFrame({
        "market_id": ids, "t0_ms": t0, "ts_ms": t0 + PERIOD_S * 1000, "position": side,
        "pnl": pnl, "equity": equity, "ret": ret, "drawdown": drawdown,
    })
    k = np.flatnonzero(traded)
    trades = pd.DataFrame({
        "market_id": ids[k], "t0_ms": t0[k], "side": side[k],
        "token": np.where(side[k] > 0, "Up", "Down"), "p_side": p_side[k],
        "entry_price": entry[k], "edge": edge[k], "shares": shares[k], "notional": notional[k],
        "exit": np.where(tp[k], "take_profit", "settle"), "exit_sec": exit_sec[k],
        "exit_price": exit_price[k], "won": won[k], "fee": shares[k] * fee_ps[k],
        "cost": shares[k] * cost_ps[k], "tax": shares[k] * tax_ps[k], "pnl": pnl[k],
        "ret": r[k], "equity": equity[k],
    })
    metrics = _metrics(equity_df, trades, cfg, offset, n_no_price, n_no_path, n_broke)
    return BacktestResult(equity=equity_df, trades=trades, metrics=metrics, config=cfg)


def _metrics(eq: pd.DataFrame, tr: pd.DataFrame, cfg: BacktestConfig, offset: np.ndarray,
             n_no_price: int, n_no_path: int, n_broke: int = 0) -> dict[str, float]:
    """Paper eqs. 8-12 (ROR, MDD, Sharpe, exposure, volatility) plus trade statistics."""
    nan = float("nan")
    n = len(eq)
    start = cfg.start_capital
    end = float(eq["equity"].iloc[-1]) if n else start
    t0 = eq["t0_ms"].to_numpy()
    days = ((t0[-1] - t0[0]) / 1000 + PERIOD_S) / 86400 if n else nan
    ror = (end - start) / start * 100
    ret = eq["ret"].to_numpy()
    sd = ret.std(ddof=1) if n > 1 else nan
    sharpe = ret.mean() / sd * np.sqrt(cfg.periods_per_year) if n > 1 and sd > 0 else nan
    tret = tr["ret"].to_numpy()
    tsd = tret.std(ddof=1) if len(tret) > 1 else nan
    growth = end / start
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        daily_c = (growth ** (1 / days) - 1) * 100 if n and growth > 0 else (-100.0 if n else nan)
        annual = (np.exp(np.log(growth) * 365 / days) - 1) * 100 if n and growth > 0 else (-100.0 if n else nan)
    hold_s = np.where(tr["exit"].to_numpy() == "take_profit", tr["exit_sec"].to_numpy(), PERIOD_S)
    if len(tr):
        off_t = offset[np.searchsorted(t0, tr["t0_ms"].to_numpy())]
        hold_s = hold_s - off_t
    nt = len(tr)
    return {
        "start_capital": start,
        "end_capital": end,
        "pnl": end - start,
        "ror_pct": ror,
        "days": float(days),
        "ror_per_day_pct": ror / days if n else nan,
        "daily_compound_pct": float(daily_c),
        "annual_return_pct": float(annual),
        "sharpe": float(sharpe),
        "sharpe_trade": float(tret.mean() / tsd) if nt > 1 and tsd > 0 else nan,
        "mdd": float(eq["drawdown"].min()) if n else nan,
        "exposure": nt / n if n else nan,
        "exposure_time": float(hold_s.sum() / (n * PERIOD_S)) if n else nan,
        "volatility_pct": float(np.std(ret * 100, ddof=1)) if n > 1 else nan,
        "n_periods": n,
        "n_trades": nt,
        "n_long": int((tr["side"] > 0).sum()),
        "n_short": int((tr["side"] < 0).sum()),
        "n_take_profit": int((tr["exit"] == "take_profit").sum()),
        "win_rate": float((tr["pnl"] > 0).mean()) if nt else nan,
        "hit_rate": float(tr["won"].mean()) if nt else nan,
        "avg_entry": float(tr["entry_price"].mean()) if nt else nan,
        "avg_edge": float(tr["edge"].mean()) if nt else nan,
        "avg_pnl": float(tr["pnl"].mean()) if nt else nan,
        "fees": float(tr["fee"].sum()),
        "costs": float(tr["cost"].sum()),
        "taxes": float(tr["tax"].sum()),
        "total_fees": float(tr["fee"].sum() + tr["cost"].sum()),
        "n_skipped_no_price": n_no_price,
        "n_no_path": n_no_path,
        "n_skipped_bankrupt": n_broke,
    }


def strategy_table(preds: pd.DataFrame, cfg: BacktestConfig | None = None,
                   paths: pd.DataFrame | PathArrays | None = None,
                   signal_preds: pd.DataFrame | pd.Series | None = None,
                   strategies: tuple[str, ...] = ("buy_and_sell", "price_protection", "macd", "oracle"),
                   positions: tuple[str, ...] = POSITIONS) -> pd.DataFrame:
    """Paper Table 6 analogue: metrics for every strategy x position.

    Strategies that cannot run (``macd`` without ``signal_preds``, take-profit without
    ``paths``) are skipped. Returns one row per (strategy, position) with the metrics.
    """
    cfg = cfg or BacktestConfig()
    pa = PathArrays.from_frame(paths) if isinstance(paths, pd.DataFrame) else paths
    rows = []
    for s in strategies:
        if s == "macd" and signal_preds is None:
            continue
        for pos in positions:
            c = cfg.with_(strategy=s, position=pos)
            if c.take_profit and pa is None:
                continue
            res = run_backtest(preds, c, pa, signal_preds)
            rows.append({"strategy": s, "position": pos, **res.metrics})
    return pd.DataFrame(rows)


def config_dict(cfg: BacktestConfig) -> dict[str, Any]:
    """Plain dict of a config (for logging / caching keys)."""
    return asdict(cfg)
