"""Tests for polylab.backtest: hand-computed trades, fees, exits, sizing, metrics, speed."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from polylab.backtest import (PAPER_PRESET, BacktestConfig, PathArrays, run_backtest,
                              strategy_table, taker_fee)

NOFEE = BacktestConfig(fee_model="none")
T0 = 1_764_000_000  # an arbitrary period start (seconds)


def make_preds(p_up, y, up_ask, up_bid, mkt=None, offset=0) -> pd.DataFrame:
    n = len(p_up)
    ids = T0 + 300 * np.arange(n)
    return pd.DataFrame({
        "run_key": "r", "market_id": ids, "t0_ms": ids * 1000, "offset_s": offset,
        "y": np.asarray(y, dtype=int), "p_up": np.asarray(p_up, dtype=float),
        "mkt_p_up": np.asarray(mkt if mkt is not None else np.full(n, 0.5), dtype=float),
        "up_bid": np.asarray(up_bid, dtype=float), "up_ask": np.asarray(up_ask, dtype=float),
    })


def make_paths(market_ids, bids, asks) -> pd.DataFrame:
    """bids/asks: per market a (301,) array of Up bid/ask by second."""
    rows = []
    for mid, b, a in zip(market_ids, bids, asks):
        rows.append(pd.DataFrame({"market_id": mid, "sec": np.arange(301), "up_bid": b, "up_ask": a}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------ basic trades
def test_winning_and_losing_long() -> None:
    preds = make_preds([0.7, 0.7], [1, 0], up_ask=[0.40, 0.40], up_bid=[0.38, 0.38])
    res = run_backtest(preds, NOFEE.with_(position="long"))
    tr = res.trades
    assert len(tr) == 2 and (tr["token"] == "Up").all()
    assert tr["shares"].tolist() == pytest.approx([25.0, 25.0])
    assert tr["pnl"].tolist() == pytest.approx([15.0, -10.0])   # 25*$1 - $10 ; -$10
    assert res.equity["equity"].tolist() == pytest.approx([1015.0, 1005.0])
    m = res.metrics
    assert m["ror_pct"] == pytest.approx(0.5)
    assert m["n_trades"] == 2 and m["win_rate"] == 0.5 and m["hit_rate"] == 0.5
    assert m["avg_entry"] == pytest.approx(0.40)
    assert m["avg_edge"] == pytest.approx(0.30)
    assert m["mdd"] == pytest.approx(1005 / 1015 - 1)
    assert m["exposure"] == 1.0 and m["fees"] == 0.0


def test_short_buys_down_at_one_minus_up_bid() -> None:
    preds = make_preds([0.3], [0], up_ask=[0.57], up_bid=[0.55])
    res = run_backtest(preds, NOFEE)
    t = res.trades.iloc[0]
    assert t["token"] == "Down" and t["side"] == -1
    assert t["entry_price"] == pytest.approx(0.45)
    assert t["p_side"] == pytest.approx(0.7) and t["edge"] == pytest.approx(0.25)
    assert t["pnl"] == pytest.approx(10 / 0.45 - 10)
    # same signal under long-only: no trade
    assert run_backtest(preds, NOFEE.with_(position="long")).metrics["n_trades"] == 0


def test_position_filters_and_threshold() -> None:
    preds = make_preds([0.8, 0.2, 0.55, 0.45], [1, 0, 1, 0], up_ask=[0.5] * 4, up_bid=[0.48] * 4)
    assert run_backtest(preds, NOFEE.with_(position="long")).trades["side"].tolist() == [1, 1]
    assert run_backtest(preds, NOFEE.with_(position="short")).trades["side"].tolist() == [-1, -1]
    assert run_backtest(preds, NOFEE).metrics["n_trades"] == 4
    # min-confidence band 0.1 keeps only the 0.8 / 0.2 calls
    assert run_backtest(preds, NOFEE.with_(min_confidence=0.1)).metrics["n_trades"] == 2
    # threshold 0.6: 0.55 becomes a Down call
    assert run_backtest(preds, NOFEE.with_(threshold=0.6)).trades["side"].tolist() == [1, -1, -1, -1]


def test_skip_missing_or_invalid_prices() -> None:
    preds = make_preds([0.7, 0.7, 0.7, 0.3, 0.7], [1] * 5,
                       up_ask=[np.nan, 1.0, 0.0, 0.5, 0.6], up_bid=[0.4, 0.4, 0.0, 1.0, 0.58])
    res = run_backtest(preds, NOFEE)
    # row 0: ask NaN, row 1: ask 1, row 2: ask 0, row 3: Down ask = 1 - 1.0 = 0 -> all skipped
    assert res.trades["market_id"].tolist() == [preds["market_id"].iloc[4]]
    assert res.metrics["n_skipped_no_price"] == 4
    assert res.metrics["exposure"] == pytest.approx(0.2)


def test_edge_filter() -> None:
    preds = make_preds([0.7, 0.55], [1, 1], up_ask=[0.50, 0.50], up_bid=[0.48, 0.48])
    res = run_backtest(preds, NOFEE.with_(edge_min=0.1))
    assert len(res.trades) == 1 and res.trades["edge"].iloc[0] == pytest.approx(0.2)
    # boundary: edge exactly equal to edge_min trades despite float rounding
    assert run_backtest(preds, NOFEE.with_(edge_min=0.05)).metrics["n_trades"] == 2


# ------------------------------------------------------------------------------- fees
def test_polymarket_fee_formula_matches_docs_table() -> None:
    # docs.polymarket.com/trading/fees, 100 shares at rate 0.05: $0.45 / $1.25 / $0.45
    assert taker_fee(100, [0.1, 0.5, 0.9], 0.05) == pytest.approx([0.45, 1.25, 0.45])
    assert taker_fee(100, 0.5, 0.01) == pytest.approx(0.25)


def test_polymarket_fee_on_entry_hold_to_settlement() -> None:
    preds = make_preds([0.7], [1], up_ask=[0.40], up_bid=[0.38])
    res = run_backtest(preds, BacktestConfig())            # default: Polymarket fee 0.05
    t = res.trades.iloc[0]
    assert t["fee"] == pytest.approx(25 * 0.05 * 0.4 * 0.6)   # 0.30
    assert t["pnl"] == pytest.approx(15 - 0.30)
    assert res.metrics["fees"] == pytest.approx(0.30)


def test_cost_and_tax_paper_preset() -> None:
    preds = make_preds([0.7, 0.7], [1, 0], up_ask=[0.40, 0.40], up_bid=[0.38, 0.38])
    cfg = BacktestConfig.paper(sizing="fixed")
    assert cfg.cost_pct == 0.005 and cfg.tax_pct == 0.30 and cfg.fee_model == "none"
    res = run_backtest(preds, cfg)
    win, loss = res.trades.iloc[0], res.trades.iloc[1]
    assert win["cost"] == pytest.approx(0.05)                 # 0.5% of $10 notional
    assert win["tax"] == pytest.approx(0.3 * (15 - 0.05))     # 30% of realised profit
    assert win["pnl"] == pytest.approx((15 - 0.05) * 0.7)
    assert loss["tax"] == 0.0 and loss["pnl"] == pytest.approx(-10.05)
    assert res.metrics["total_fees"] == pytest.approx(0.10)
    assert res.metrics["taxes"] == pytest.approx(0.3 * 14.95)
    assert BacktestConfig.paper().sizing == PAPER_PRESET["sizing"] == "fraction"


# ------------------------------------------------------------------- price protection
def _path(n_sec_values: dict[int, float], default: float) -> np.ndarray:
    a = np.full(301, default)
    for s, v in n_sec_values.items():
        a[s:] = v
    return a


def test_take_profit_long_exit() -> None:
    preds = make_preds([0.7], [0], up_ask=[0.40], up_bid=[0.38])
    # bid 0.60 at sec 0 (= tau, not strictly after) must be ignored; 0.45 from sec 1; 0.50 at sec 10
    bid = _path({1: 0.45, 10: 0.50, 11: 0.52}, 0.38)
    bid[0] = 0.60
    paths = make_paths(preds["market_id"], [bid], [bid + 0.02])
    res = run_backtest(preds, NOFEE.with_(strategy="price_protection", delta=0.10), paths)
    t = res.trades.iloc[0]
    assert t["exit"] == "take_profit" and t["exit_sec"] == 10
    assert t["exit_price"] == pytest.approx(0.50)
    assert t["pnl"] == pytest.approx(25 * 0.50 - 10)          # +2.5 although the market lost
    assert res.metrics["n_take_profit"] == 1
    assert res.metrics["exposure_time"] == pytest.approx(10 / 300)
    # with Polymarket fees, the sell is charged too
    res_f = run_backtest(preds, BacktestConfig(strategy="price_protection"), PathArrays.from_frame(paths))
    fee = 25 * 0.05 * (0.4 * 0.6 + 0.5 * 0.5)
    assert res_f.trades["fee"].iloc[0] == pytest.approx(fee)
    assert res_f.trades["pnl"].iloc[0] == pytest.approx(2.5 - fee)


def test_take_profit_short_and_hold_when_not_reached() -> None:
    preds = make_preds([0.3, 0.7], [1, 1], up_ask=[0.52, 0.40], up_bid=[0.50, 0.38], offset=60)
    # market 0: Down bought at 1 - 0.50 = 0.50; Down bid = 1 - up_ask reaches 0.60 at sec 70
    ask0 = _path({70: 0.40}, 0.52)
    ask0[30:40] = 0.30                               # before tau = t0 + 60 -> ignored
    bid0 = ask0 - 0.02
    # market 1: Up bid never reaches 0.50 -> hold to settlement (won)
    bid1 = _path({100: 0.49}, 0.38)
    paths = make_paths(preds["market_id"], [bid0, bid1], [ask0, bid1 + 0.02])
    res = run_backtest(preds, NOFEE.with_(strategy="price_protection"), paths)
    t0, t1 = res.trades.iloc[0], res.trades.iloc[1]
    assert t0["token"] == "Down" and t0["exit"] == "take_profit" and t0["exit_sec"] == 70
    assert t0["exit_price"] == pytest.approx(0.60)
    assert t0["pnl"] == pytest.approx(20 * 0.60 - 10)          # sold before the Down token lost
    assert t1["exit"] == "settle" and t1["pnl"] == pytest.approx(15.0)
    # no path for a market -> held to settlement and counted
    res2 = run_backtest(preds, NOFEE.with_(strategy="price_protection"), paths.iloc[:301])
    assert res2.metrics["n_no_path"] == 1 and res2.trades["exit"].tolist() == ["take_profit", "settle"]
    with pytest.raises(ValueError):
        run_backtest(preds, NOFEE.with_(strategy="price_protection"))


# ---------------------------------------------------------------------------- sizing
def test_fraction_sizing_compounds() -> None:
    preds = make_preds([0.7, 0.7, 0.7], [1, 1, 0], up_ask=[0.5] * 3, up_bid=[0.48] * 3)
    res = run_backtest(preds, NOFEE.with_(sizing="fraction", fraction=0.1))
    # +100% on 10% of equity, twice, then lose 10%
    assert res.equity["equity"].tolist() == pytest.approx([1100.0, 1210.0, 1089.0])
    assert res.trades["notional"].tolist() == pytest.approx([100.0, 110.0, 121.0])
    assert res.equity["ret"].tolist() == pytest.approx([0.1, 0.1, -0.1])
    assert res.metrics["mdd"] == pytest.approx(-0.1)


def test_fixed_sizing_capped_by_bankroll() -> None:
    preds = make_preds([0.7] * 3, [0, 0, 1], up_ask=[0.5] * 3, up_bid=[0.48] * 3)
    res = run_backtest(preds, NOFEE.with_(start_capital=15.0, stake=10.0))
    # third market: nothing left -> no trade (not a zero-size "trade" that counts in metrics)
    assert res.trades["notional"].tolist() == pytest.approx([10.0, 5.0])
    assert res.equity["equity"].tolist() == pytest.approx([5.0, 0.0, 0.0])
    assert res.equity["position"].tolist() == [1, 1, 0]
    m = res.metrics
    assert m["n_trades"] == 2 and m["n_skipped_bankrupt"] == 1 and m["exposure"] == pytest.approx(2 / 3)
    assert m["mdd"] == pytest.approx(-1.0)


def test_bankroll_cap_includes_fees_equity_never_negative() -> None:
    # $15 bankroll, $10 stake, Polymarket fee + 0.5% cost: the 2nd bet must leave room for fees
    preds = make_preds([0.7] * 3, [0, 0, 1], up_ask=[0.5] * 3, up_bid=[0.48] * 3)
    cfg = BacktestConfig(start_capital=15.0, stake=10.0, cost_pct=0.005)
    res = run_backtest(preds, cfg)
    outlay = 1 + 0.05 * 0.5 + 0.005                  # cash per $ notional at entry
    assert res.trades["notional"].tolist() == pytest.approx([10.0, (15 - 10 * outlay) / outlay])
    assert (res.equity["equity"] >= -1e-12).all() and res.equity["equity"].iloc[-1] == pytest.approx(0.0)
    assert res.metrics["mdd"] >= -1.0 - 1e-12
    # pnl columns agree with the equity curve
    eq = np.r_[15.0, res.equity["equity"].to_numpy()]
    assert np.diff(eq) == pytest.approx(res.equity["pnl"].to_numpy())


def test_fraction_one_all_in_with_fees_is_consistent() -> None:
    preds = make_preds([0.7, 0.7], [1, 0], up_ask=[0.5, 0.5], up_bid=[0.48, 0.48])
    res = run_backtest(preds, BacktestConfig(sizing="fraction", fraction=1.0))
    outlay = 1 + 0.05 * 0.5
    t = res.trades
    assert t["notional"].iloc[0] + t["fee"].iloc[0] == pytest.approx(1000.0)   # all-in incl. fee
    assert res.equity["equity"].iloc[0] == pytest.approx(1000 / outlay * 2)
    assert res.equity["equity"].iloc[1] == pytest.approx(0.0)                 # loses everything
    assert t["pnl"].iloc[1] == pytest.approx(-res.equity["equity"].iloc[0])   # not more than it had
    assert res.metrics["mdd"] == pytest.approx(-1.0)


# ------------------------------------------------------------------- no look-ahead
def test_decisions_do_not_depend_on_outcomes_or_future_book() -> None:
    preds, paths = _synthetic(300, seed=5)
    pa = PathArrays.from_frame(paths)
    cfg = BacktestConfig(strategy="price_protection", edge_min=0.0, min_confidence=0.05)
    base = run_backtest(preds, cfg, pa)
    # flipping every outcome changes P&L but not which markets are traded, the side or entry
    flipped = run_backtest(preds.assign(y=1 - preds["y"]), cfg, pa)
    cols = ["market_id", "side", "entry_price", "edge"]
    pd.testing.assert_frame_equal(base.trades[cols], flipped.trades[cols])
    # a take-profit exit at second s depends only on the book up to s: overwrite every
    # path value after each exit second (and the closed book at sec 300) -> same exits
    tp = base.trades[base.trades["exit"] == "take_profit"]
    assert len(tp) > 10
    bid, ask = pa.up_bid.copy(), pa.up_ask.copy()
    rows = pa.rows(tp["market_id"].to_numpy())
    for r, s in zip(rows, tp["exit_sec"].to_numpy()):
        bid[r, s + 1:] = 0.5
        ask[r, s + 1:] = 0.52
    bid[:, 300], ask[:, 300] = 0.99, 1.0          # second 300: trading over, never used
    pa2 = PathArrays(ids=pa.ids, up_bid=bid, up_ask=ask)
    res2 = run_backtest(preds, cfg, pa2)
    tp2 = res2.trades.set_index("market_id").loc[tp["market_id"]]
    assert (tp2["exit"] == "take_profit").all()
    assert tp2["exit_sec"].tolist() == tp["exit_sec"].tolist()
    assert tp2["exit_price"].to_numpy() == pytest.approx(tp["exit_price"].to_numpy())
    # book values at or before tau (sec <= offset) are never used for exits
    pa3 = PathArrays(ids=pa.ids, up_bid=np.where(np.arange(301) == 0, 0.99, pa.up_bid),
                     up_ask=np.where(np.arange(301) == 0, 1.0, pa.up_ask))
    pd.testing.assert_frame_equal(run_backtest(preds, cfg, pa3).trades, base.trades)


# --------------------------------------------------------------- strategies / metrics
def _synthetic(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    q = np.clip(rng.normal(0.5, 0.15, n), 0.05, 0.95)       # market's P(Up)
    y = (rng.random(n) < q).astype(int)
    spread = 0.02
    up_ask, up_bid = np.round(q + spread / 2, 2), np.round(q - spread / 2, 2)
    preds = make_preds(rng.random(n), y, up_ask, up_bid, mkt=q)
    # paths: random walk of the mid towards the outcome
    steps = rng.normal(0, 0.01, (n, 301)).cumsum(axis=1)
    mid = np.clip(q[:, None] + steps, 0.01, 0.99)
    ids = preds["market_id"].to_numpy()
    paths = pd.DataFrame({"market_id": np.repeat(ids, 301), "sec": np.tile(np.arange(301), n),
                          "up_bid": (mid - 0.01).ravel(), "up_ask": (mid + 0.01).ravel()})
    return preds, paths


def test_oracle_beats_random_and_market() -> None:
    preds, paths = _synthetic(500)
    rnd = run_backtest(preds, BacktestConfig())
    orc = run_backtest(preds, BacktestConfig(strategy="oracle"))
    mkt = run_backtest(preds, BacktestConfig(strategy="market"))
    assert orc.metrics["hit_rate"] == 1.0 and orc.metrics["win_rate"] == 1.0
    assert orc.metrics["mdd"] == 0.0
    assert orc.metrics["ror_pct"] > rnd.metrics["ror_pct"] + 50
    assert orc.metrics["ror_pct"] > mkt.metrics["ror_pct"]
    assert orc.metrics["sharpe"] > 10 and np.isfinite(rnd.metrics["sharpe"])


def test_macd_strategy_uses_signal_preds() -> None:
    preds = make_preds([0.9, 0.9], [1, 0], up_ask=[0.5, 0.5], up_bid=[0.48, 0.48])
    macd = pd.DataFrame({"market_id": preds["market_id"][::-1].to_numpy(), "p_up": [0.2, 0.8]})
    res = run_backtest(preds, NOFEE.with_(strategy="macd"), signal_preds=macd)
    # macd says Up for market 0 and Down for market 1 -> both win
    assert res.trades["side"].tolist() == [1, -1] and (res.trades["won"]).all()
    # a market absent from the macd run is not traded
    res2 = run_backtest(preds, NOFEE.with_(strategy="macd"), signal_preds=macd.iloc[:1])
    assert res2.trades["side"].tolist() == [-1]
    with pytest.raises(ValueError):
        run_backtest(preds, NOFEE.with_(strategy="macd"))


def test_metrics_definitions() -> None:
    preds = make_preds([0.7, 0.7, 0.3, 0.7], [1, 0, 1, 1], up_ask=[0.5] * 4, up_bid=[0.48] * 4)
    preds.loc[2, "up_ask"] = np.nan          # Down entry needs up_bid only -> still traded
    res = run_backtest(preds, NOFEE)
    pnl = np.array([10.0, -10.0, -10.0, 10.0])
    eq = 1000 + pnl.cumsum()
    before = np.r_[1000, eq[:-1]]
    ret = pnl / before
    m = res.metrics
    assert m["end_capital"] == pytest.approx(1000.0) and m["ror_pct"] == pytest.approx(0.0)
    assert m["sharpe"] == pytest.approx(ret.mean() / ret.std(ddof=1) * np.sqrt(288 * 365))
    assert m["volatility_pct"] == pytest.approx(np.std(ret * 100, ddof=1))
    assert m["mdd"] == pytest.approx(990 / 1010 - 1)
    assert m["days"] == pytest.approx(4 * 300 / 86400)
    assert m["ror_per_day_pct"] == pytest.approx(0.0)
    assert m["sharpe_trade"] == pytest.approx(0.0)
    assert m["n_long"] == 3 and m["n_short"] == 1
    assert list(res.equity["ts_ms"] - res.equity["t0_ms"]) == [300_000] * 4


def test_strategy_table() -> None:
    preds, paths = _synthetic(200, seed=3)
    macd = preds[["market_id"]].assign(p_up=np.random.default_rng(9).random(len(preds)))
    tab = strategy_table(preds, BacktestConfig(), paths, macd)
    assert len(tab) == 12
    assert set(tab["strategy"]) == {"buy_and_sell", "price_protection", "macd", "oracle"}
    # without paths / macd those strategies are skipped
    assert set(strategy_table(preds)["strategy"]) == {"buy_and_sell", "oracle"}


def test_input_validation() -> None:
    preds = make_preds([0.7], [1], up_ask=[0.4], up_bid=[0.38])
    with pytest.raises(ValueError):
        run_backtest(preds, BacktestConfig(strategy="nope"))  # type: ignore[arg-type]
    two = pd.concat([preds, preds.assign(run_key="other")])
    with pytest.raises(ValueError):
        run_backtest(two)


def test_speed_2200_markets() -> None:
    preds, paths = _synthetic(2200, seed=1)
    pa = PathArrays.from_frame(paths)
    cfgs = [BacktestConfig(strategy="price_protection", sizing="fraction"),
            BacktestConfig(strategy="buy_and_sell"), BacktestConfig.paper()]
    for cfg in cfgs:
        run_backtest(preds, cfg, pa)  # warm-up
        times = []
        for _ in range(5):
            t = time.perf_counter()
            run_backtest(preds, cfg, pa)
            times.append(time.perf_counter() - t)
        assert min(times) < 0.05, (cfg.strategy, times)
