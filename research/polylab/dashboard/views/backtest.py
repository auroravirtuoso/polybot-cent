"""Backtest: live trading simulation of one run's predictions (polylab.backtest)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab import backtest as B
from polylab import metrics as M
from polylab.dashboard import common as C
from polylab.dashboard import paper_ref as P

st.title("Backtest")
st.caption("Trade a run's predictions on the recorded order book: buy Up (long) or Down (short) shares at the "
           "ask at the decision time, hold to settlement (a share pays $1 if its side wins) or take profit "
           "early. Recomputed live on every change.")

d = C.current_dir()
runs_all = C.ok_runs(d)
if not C.require_runs(runs_all, "the backtest"):
    st.stop()

prots = sorted(runs_all["protocol"].unique())
c0, _ = st.columns([1, 3])
with c0:
    prot = st.selectbox("Protocol", prots, index=prots.index("paper") if "paper" in prots else 0, key="bt_prot")
r = C.with_predictions(runs_all[runs_all["protocol"] == prot], d)   # search candidates / pooled rows have none
bp = C.best_primary(r)
prefer = {"model": bp["model"], "fs": bp["fs"], "offset_s": bp["offset_s"], "sw": "seed 0, W 7"} if bp is not None else {}
run = C.run_picker(r, "bt", prefer)
if run is None:
    st.stop()
preds = C.run_predictions(d, run["run_key"])
if not len(preds):
    st.warning("This run has no predictions yet.")
    st.stop()

# ---- settings -------------------------------------------------------------------------------------
DEFAULTS = {"bt_fee": "polymarket", "bt_cost": 0.0, "bt_tax": 0.0, "bt_sizing": "fixed", "bt_stake": 10.0,
            "bt_frac": 2.0, "bt_capital": 1000.0}
PAPER = {"bt_fee": "none", "bt_cost": 0.5, "bt_tax": 30.0, "bt_sizing": "fraction", "bt_frac": 2.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def _apply_preset() -> None:
    choice = st.session_state.get("bt_preset")
    src = PAPER if choice == "paper" else DEFAULTS if choice == "polymarket" else {}
    for k, v in src.items():
        st.session_state[k] = v


st.segmented_control("Cost preset", ["polymarket", "paper"], key="bt_preset", on_change=_apply_preset,
                     format_func={"polymarket": "Polymarket taker fee (default)",
                                  "paper": "Paper settings: 0.5% cost, 30% tax, reinvest"}.get,
                     help="Polymarket: fee = shares x 5% x p x (1 - p) per taker fill, no tax. Paper (Omole & Enke): "
                          "flat 0.5% transaction cost, 30% tax on each realised profit, compounding.")
with st.container(border=True):
    a = st.columns(5)
    strategy = a[0].selectbox("Strategy", ["buy_and_sell", "price_protection"], key="bt_strat",
                              format_func={"buy_and_sell": "Buy and hold to settlement",
                                           "price_protection": "Price protection (take profit)"}.get)
    position = a[1].selectbox("Position", ["long_short", "long", "short"], key="bt_pos",
                              format_func={"long": "Long only (buy Up)", "short": "Short only (buy Down)",
                                           "long_short": "Long and short"}.get)
    sizing = a[2].selectbox("Sizing", ["fixed", "fraction"], key="bt_sizing",
                            format_func={"fixed": "Fixed $ per trade", "fraction": "Fraction of equity"}.get)
    if sizing == "fixed":
        stake = a[3].number_input("Stake ($ per trade)", 1.0, 1000.0, step=5.0, key="bt_stake")
        frac = st.session_state["bt_frac"]
    else:
        frac = a[3].number_input("Fraction of equity (%)", 0.1, 100.0, step=0.5, key="bt_frac")
        stake = st.session_state["bt_stake"]
    capital = a[4].number_input("Start capital ($)", 100.0, 1e6, step=100.0, key="bt_capital")
    b = st.columns(5)
    fee_model = b[0].selectbox("Fee model", ["polymarket", "none"], key="bt_fee",
                               format_func={"polymarket": "Polymarket taker fee", "none": "No exchange fee"}.get)
    fee_rate = b[1].number_input("Fee rate", 0.0, 0.2, value=B.POLYMARKET_CRYPTO_5M_FEE_RATE, step=0.01,
                                 format="%.3f", key="bt_feerate", disabled=fee_model == "none",
                                 help="fee = shares x rate x p x (1 - p); 0.05 for BTC 5-minute markets")
    cost = b[2].number_input("Flat cost (% of notional)", 0.0, 5.0, step=0.1, key="bt_cost")
    tax = b[3].number_input("Tax on profit (%)", 0.0, 60.0, step=5.0, key="bt_tax")
    theta = b[4].slider("Threshold θ on P(Up)", 0.30, 0.70, 0.50, 0.01, key="bt_theta",
                        help="Signal Up iff P(Up) >= θ, else Down")
    e = st.columns(4)
    min_conf = e[0].slider("Min confidence |P − θ|", 0.0, 0.30, 0.0, 0.01, key="bt_conf",
                           help="Skip markets where the model is close to undecided")
    delta = e[1].slider("Take-profit Δ (price protection)", 0.01, 0.50, 0.10, 0.01, key="bt_delta",
                        disabled=strategy != "price_protection",
                        help="Sell at the bid the first second it reaches entry + Δ")
    use_edge = e[2].toggle("Edge filter", key="bt_edge_on",
                           help="Only trade when the model's P(side) exceeds the ask by at least e")
    edge = e[3].slider("Minimum edge e", -0.20, 0.30, 0.02, 0.01, key="bt_edge", disabled=not use_edge)

cfg = B.BacktestConfig(strategy=strategy, position=position, sizing=sizing, stake=float(stake),
                       fraction=float(frac) / 100, start_capital=float(capital), threshold=float(theta),
                       min_confidence=float(min_conf), edge_min=float(edge) if use_edge else None,
                       delta=float(delta), fee_model=fee_model, fee_rate=float(fee_rate),
                       cost_pct=float(cost) / 100, tax_pct=float(tax) / 100)
paths = C.load_path_arrays()
if strategy == "price_protection" and paths is None:
    st.error("Take-profit needs cache/paths.parquet (build it with `python -m polylab.features --all`).")
    st.stop()

# macd baseline run on the same test set
macd_runs = runs_all[(runs_all["model"] == "macd") & (runs_all["offset_s"] == run["offset_s"])
                     & (runs_all["fold"] == run["fold"])]
if (macd_runs["protocol"] == run["protocol"]).any():
    macd_runs = macd_runs[macd_runs["protocol"] == run["protocol"]]
macd_preds = C.run_predictions(d, macd_runs.iloc[0]["run_key"]) if len(macd_runs) else None

results: dict[str, B.BacktestResult] = {}
try:
    results[f"{run['model']} ({run['fs']})"] = B.run_backtest(preds, cfg, paths)
    if macd_preds is not None and len(macd_preds):
        results["MACD baseline"] = B.run_backtest(preds, cfg.with_(strategy="macd"), paths, signal_preds=macd_preds)
    results["Market favourite"] = B.run_backtest(preds, cfg.with_(strategy="market"), paths)
    results["Oracle (100% accurate)"] = B.run_backtest(preds, cfg.with_(strategy="oracle"), paths)
except ValueError as ex:
    st.error(f"Backtest could not run: {ex}")
    st.stop()

s = C.slots()
colors = dict(zip(results, [s[0], s[1], s[2], s[3]]))
main_key = next(iter(results))
res = results[main_key]
m = res.metrics

c = st.columns(5)
c[0].metric("Return on capital", f"{m['ror_pct']:+.2f}%", help="(end - start) / start over the test period")
pnl = res.equity["pnl"].to_numpy(dtype=float)
if len(pnl) > 24 and np.any(pnl != 0):
    if cfg.sizing == "fraction":
        # compounding: bootstrap per-period log growth so the CI respects the -100% floor
        growth = np.log(np.clip(1 + res.equity["ret"].to_numpy(dtype=float), 1e-12, None))
        reps = np.expm1(M.block_bootstrap(growth, block=12, n=1000, seed=0) * len(pnl)) * 100
    else:
        reps = M.block_bootstrap(pnl, block=12, n=1000, seed=0) * len(pnl) / cfg.start_capital * 100
    ror_lo, ror_hi = np.percentile(reps, [2.5, 97.5])
    ror_ci = f"; 95% CI {ror_lo:+.1f}% to {ror_hi:+.1f}%"
else:
    ror_lo = ror_hi = np.nan
    ror_ci = ""
c[0].caption(f"${m['start_capital']:,.0f} -> ${m['end_capital']:,.2f} over {m['days']:.1f} days{ror_ci}")
c[1].metric("Trades", f"{m['n_trades']}", help="One market = one 5-minute period")
c[1].caption(f"{m['n_long']} long, {m['n_short']} short; exposure {C.pct(m['exposure'])}")
c[2].metric("Hit rate", C.pct(m["hit_rate"]), help="Share of trades whose side won the market")
c[2].caption(f"avg entry {m['avg_entry']:.3f}" if np.isfinite(m["avg_entry"]) else "")
c[3].metric("Max drawdown", f"{100 * m['mdd']:.2f}%" if np.isfinite(m["mdd"]) else "n/a")
c[3].caption(f"Sharpe per trade {m['sharpe_trade']:.3f}" if np.isfinite(m["sharpe_trade"]) else "")
c[4].metric("Fees + costs + tax", f"${m['total_fees'] + m['taxes']:,.2f}")
c[4].caption(f"avg edge {m['avg_edge']:+.3f}" if np.isfinite(m["avg_edge"]) else "")
if m["n_trades"]:
    be = m["avg_entry"]
    st.caption(f"Break-even: a share bought at {be:.3f} needs its side to win more than {be:.1%} of the time "
               f"(plus fees) just to break even, so accuracy above 50% is not enough; it must beat the price paid."
               + (f" The return's CI (block bootstrap over 12-market blocks of per-period P&L"
                  f"{'; under compounding: of per-period log growth' if cfg.sizing == 'fraction' else ''}) "
                  + ("includes 0: this result is consistent with no edge." if ror_lo <= 0 <= ror_hi
                     else "lies entirely below 0: with these settings the strategy loses money beyond what noise "
                          "explains." if ror_hi < 0
                     else "lies entirely above 0 on this test period; check it on the walk-forward folds before "
                          "trusting it.")
                  if np.isfinite(ror_lo) else ""))

# ---- equity curves ------------------------------------------------------------------------------
c1, c2 = st.columns([3, 1])
with c2:
    show_oracle = st.toggle("Show oracle", value=False, key="bt_show_oracle",
                            help="The oracle's curve dwarfs the others; it marks the upper bound.")
    log_y = st.toggle("Log scale", value=False, key="bt_log")
with c1:
    fig = go.Figure()
    for name, rr in results.items():
        if name.startswith("Oracle") and not show_oracle:
            continue
        eq = rr.equity
        t = pd.to_datetime(eq["ts_ms"], unit="ms", utc=True)
        dash = "dash" if name == "Market favourite" else None
        fig.add_trace(go.Scatter(x=t, y=eq["equity"], mode="lines", name=name,
                                 line=dict(color=colors[name], width=2, dash=dash),
                                 hovertemplate="%{x|%b %d %H:%M} UTC<br>$%{y:,.2f}<extra>" + name + "</extra>"))
        if len(eq):
            fig.add_annotation(x=t.iloc[-1], y=eq["equity"].iloc[-1], text=f"{rr.metrics['ror_pct']:+.1f}%",
                               showarrow=False, xanchor="left", xshift=4, font=dict(size=11))
    fig.add_hline(cfg.start_capital, line=dict(color=C.ink("faint"), width=1))
    fig.update_yaxes(title="Equity ($)", type="log" if log_y else "linear", tickprefix="$")
    if log_y:
        ys = np.concatenate([tr.y for tr in fig.data if tr.y is not None]).astype(float)
        ys = ys[np.isfinite(ys) & (ys > 0)]
        if len(ys) and ys.max() / ys.min() > 20:
            # label powers of ten only: plotly's 2 / 5 minor labels lose the $ prefix and read as $2 / $5
            fig.update_yaxes(dtick=1, tickformat="$,.0f", tickprefix="")
    fig.update_layout(hovermode="x unified")
    C.style(fig, height=380)
    fig.update_layout(margin=dict(r=50))
    C.show(fig, "bt_equity")
st.caption("Same costs, sizing and filters for every curve. MACD = the paper's baseline (Up iff the MACD line is "
           "above its signal at the decision time). Market favourite = buy whichever side the price says is "
           "more likely. Oracle = the paper's 'ground truth' run: knows the outcome, still pays the ask.")

cmp = pd.DataFrame([{"strategy": k, **{x: v.metrics[x] for x in ("ror_pct", "ror_per_day_pct", "n_trades", "hit_rate",
                                                                    "win_rate", "avg_entry", "avg_edge", "mdd",
                                                                    "sharpe_trade", "total_fees", "taxes")}}
                    for k, v in results.items()])
st.dataframe(cmp, hide_index=True, column_config={
    "ror_pct": st.column_config.NumberColumn("ROR %", format="%.2f"),
    "ror_per_day_pct": st.column_config.NumberColumn("ROR % per day", format="%.2f"),
    "hit_rate": st.column_config.NumberColumn(format="percent"),
    "win_rate": st.column_config.NumberColumn(format="percent"),
    "avg_entry": st.column_config.NumberColumn(format="%.3f"),
    "avg_edge": st.column_config.NumberColumn(format="%+.3f"),
    "mdd": st.column_config.NumberColumn("MDD", format="percent"),
    "sharpe_trade": st.column_config.NumberColumn("Sharpe / trade", format="%.3f"),
    "total_fees": st.column_config.NumberColumn("fees + costs $", format="%.2f"),
    "taxes": st.column_config.NumberColumn("tax $", format="%.2f")})

# ---- Table 6 analogue ---------------------------------------------------------------------------
st.subheader("Table 6 analogue: every strategy × position")
strats = ("buy_and_sell", "price_protection") + (("macd",) if macd_preds is not None else ()) + ("market", "oracle")
t6 = B.strategy_table(preds, cfg, paths, signal_preds=macd_preds, strategies=strats)
pt6 = P.TABLE6.rename(columns={c: f"paper_{c}" for c in P.TABLE6.columns if c not in ("strategy", "position")})
t6 = t6.merge(pt6, on=["strategy", "position"], how="left")
for pos, v in P.ORACLE_ANNUAL.items():
    t6.loc[(t6["strategy"] == "oracle") & (t6["position"] == pos), "paper_annual_return_pct"] = v
show_ann = st.toggle("Show annualised return and annualised Sharpe (the paper's format)", value=False,
                     key="bt_t6_ann",
                     help=f"Annualising {m['days']:.1f} days of results compounds noise into numbers like 1e+15% or "
                          "-100%; they are hidden by default so they are not read as findings.")
cols = (["strategy", "position", "ror_pct", "ror_per_day_pct"]
        + (["annual_return_pct", "sharpe"] if show_ann else [])
        + ["sharpe_trade", "hit_rate", "n_trades", "exposure", "volatility_pct", "mdd", "paper_annual_return_pct",
           "paper_sharpe", "paper_exposure", "paper_volatility_pct", "paper_mdd", "paper_trades"])
for _c in [c for c in t6.columns if c.startswith("paper_")]:
    t6[_c] = pd.to_numeric(t6[_c], errors="coerce")   # object dtype would print "None" for the rows the paper lacks


def _big(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:,.1f}" if abs(v) < 1e6 else f"{v:.2e}"


t6["annual_return_pct"] = t6["annual_return_pct"].map(_big)
st.dataframe(t6[[c for c in cols if c in t6.columns]], hide_index=True, height=38 + 35 * len(t6), column_config={
    "strategy": st.column_config.TextColumn(pinned=True),
    "position": st.column_config.TextColumn(pinned=True),
    "ror_pct": st.column_config.NumberColumn("ROR %", format="%.2f"),
    "ror_per_day_pct": st.column_config.NumberColumn("ROR %/day", format="%.3f"),
    "annual_return_pct": st.column_config.TextColumn("annualised %"),
    "sharpe": st.column_config.NumberColumn("Sharpe (ann.)", format="%.2f"),
    "sharpe_trade": st.column_config.NumberColumn("Sharpe/trade", format="%.3f"),
    "exposure": st.column_config.NumberColumn(format="%.3f"),
    "volatility_pct": st.column_config.NumberColumn("volatility %", format="%.3f"),
    "mdd": st.column_config.NumberColumn("MDD", format="percent"),
    "hit_rate": st.column_config.NumberColumn(format="percent"),
    "paper_annual_return_pct": st.column_config.NumberColumn("paper annual %", format="%.1f"),
    "paper_sharpe": st.column_config.NumberColumn("paper Sharpe", format="%.4f"),
    "paper_exposure": st.column_config.NumberColumn("paper exposure", format="%.4f"),
    "paper_volatility_pct": st.column_config.NumberColumn("paper volatility", format="%.4f"),
    "paper_mdd": st.column_config.NumberColumn("paper MDD", format="percent"),
    "paper_trades": st.column_config.NumberColumn("paper trades")})
st.caption(f"Paper: Boruta + CNN–LSTM on 729 test days, $1000 start, reinvested, 30% tax, 0.5% cost "
           f"({P.CITATION_SHORT}, Table 6; oracle returns from the text). Annualising a test period of "
           f"{m['days']:.1f} days multiplies noise by ~{365 / max(m['days'], 1e-9):.0f}x, so compare ROR per day "
           "and hit rate, not annualised returns. Exposure = share of periods with a position.")

# ---- trades -------------------------------------------------------------------------------------
with st.expander(f"Trades of {main_key} ({len(res.trades)})"):
    tr = res.trades.copy()
    if len(tr):
        tr.insert(0, "t0_utc", pd.to_datetime(tr["t0_ms"], unit="ms", utc=True))
        st.dataframe(tr.drop(columns=["t0_ms"]), hide_index=True, height=360, column_config={
            c: st.column_config.NumberColumn(format="%.4f") for c in ("p_side", "entry_price", "edge", "exit_price",
                                                                      "ret")})
        st.download_button("Download trades (CSV)", tr.to_csv(index=False).encode(), "trades.csv", "text/csv")
    else:
        st.write("No trades with these settings.")
skipped = {k: m[k] for k in ("n_skipped_no_price", "n_no_path", "n_skipped_bankrupt") if m.get(k)}
if skipped:
    st.caption("Skipped: " + ", ".join(f"{k.removeprefix('n_').replace('_', ' ')} {v}" for k, v in skipped.items()))
