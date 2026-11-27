"""Decision time: does deciding later (t0 + 60..240 s) help, and does the market price absorb it?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab import backtest as B
from polylab import config
from polylab import metrics as M
from polylab.dashboard import common as C

st.title("Decision time")
st.caption("The primary experiment decides at the period start (t0, price to beat just fixed). Deciding "
           "later sees part of the 5-minute move, so every method gets more accurate, but the market price "
           "moves too, and the shares get more expensive. The question is whether models gain faster than the price.")

d = C.current_dir()
runs_all = C.ok_runs(d)

# ---- market alone, from the datasets (independent of the results) --------------------------------
@st.cache_data(show_spinner=False)
def market_by_offset(mtimes: tuple[float, ...]) -> pd.DataFrame:
    from polylab import pipeline
    rows = []
    for off in config.OFFSETS:
        df = C.load_dataset(off)
        if not len(df):
            continue
        sp = pipeline.chronological_split(df)
        te = df.iloc[sp.test]
        m = te["mkt_p_up"].to_numpy(dtype=float)
        y = te["y"].to_numpy(dtype=float)
        ok = np.isfinite(m)
        k = int(((m[ok] >= 0.5) == (y[ok] == 1)).sum())
        lo, hi = M.wilson_ci(k, int(ok.sum()))
        fav = np.where(m >= 0.5, te["up_ask"], 1 - te["up_bid"])
        rows.append({"offset_s": off, "accuracy": k / max(1, ok.sum()), "lo": float(lo), "hi": float(hi),
                     "n": int(ok.sum()), "conviction": float(np.nanmean(np.abs(m - 0.5))),
                     "fav_price": float(np.nanmean(fav)), "brier": float(np.nanmean((m[ok] - y[ok]) ** 2))})
    return pd.DataFrame(rows)


mt = tuple(C._mtime(config.CACHE_DIR / f"dataset_off{o}.parquet") for o in config.OFFSETS)
mkt_off = market_by_offset(mt)

if len(mkt_off):
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(
            x=mkt_off["offset_s"], y=mkt_off["accuracy"], mode="lines+markers", name="market favourite",
            line=dict(color=C.ink("muted"), width=2, dash="dash"), marker=dict(size=8),
            error_y=dict(type="data", symmetric=False, array=mkt_off["hi"] - mkt_off["accuracy"],
                         arrayminus=mkt_off["accuracy"] - mkt_off["lo"], thickness=1, width=0),
            customdata=mkt_off[["lo", "hi", "n"]].to_numpy(),
            hovertemplate="t0 + %{x}s: %{y:.1%} (95% CI %{customdata[0]:.1%}-%{customdata[1]:.1%}, n=%{customdata[2]})<extra></extra>"))
        fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1), annotation_text="coin 50%",
                      annotation_font=dict(size=11, color=C.ink("muted")))
        fig.update_xaxes(title="Decision time (seconds after t0)", tickvals=config.OFFSETS)
        fig.update_yaxes(tickformat=".0%", title="Accuracy of the market favourite")
        C.style(fig, height=320, legend=False, title="The market gets it right more often later...")
        C.show(fig, "dt_mkt_acc")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mkt_off["offset_s"], y=mkt_off["fav_price"], mode="lines+markers", name="avg ask paid ($ per share)",
            line=dict(color=C.ink("muted"), width=2), marker=dict(size=8),
            hovertemplate="t0 + %{x}s: favourite costs %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=mkt_off["offset_s"], y=mkt_off["accuracy"], mode="lines+markers", name="hit rate (share of $1 payouts)",
            line=dict(color=C.ink("faint"), width=2, dash="dash"), marker=dict(size=6),
            hovertemplate="t0 + %{x}s: favourite wins %{y:.1%}<extra></extra>"))
        fig.update_xaxes(title="Decision time (seconds after t0)", tickvals=config.OFFSETS)
        fig.update_yaxes(title="$ per share / hit rate", range=[0.5, 1.0])
        C.style(fig, height=320, legend=True, title="...but the favourite also costs more")
        C.show(fig, "dt_mkt_price")
    st.caption("Market favourite on each offset's chronological test split (Wilson 95% CI). Right: a share "
               "pays $1 when it wins, so the ask is the hit rate needed to break even (before fees). When the "
               "price paid rises as fast as the hit rate, waiting does not create an edge.")
    with st.expander("Table view"):
        st.dataframe(mkt_off, hide_index=True, column_config=C.pct_columns(["accuracy", "lo", "hi"]))

st.subheader("Models across decision times")
if not C.require_runs(runs_all, "the model-by-offset comparison"):
    st.stop()
off_runs = runs_all[runs_all["protocol"] == "offsets"]
if not len(off_runs) or off_runs["offset_s"].nunique() < 2:
    off_runs = runs_all
if off_runs["offset_s"].nunique() < 2:
    st.info("The results only cover one decision offset; run `--protocol offsets` to fill this view.")
    st.stop()
# borrow offset-0 primary runs from the paper protocol when the offsets protocol lacks them
if "offsets" in set(off_runs["protocol"]) and 0 not in set(off_runs["offset_s"]):
    p0 = C.primary_runs(runs_all[(runs_all["protocol"] == "paper") & (runs_all["offset_s"] == 0)])
    off_runs = pd.concat([off_runs, p0[p0.set_index(["model", "fs"]).index.isin(
        off_runs.set_index(["model", "fs"]).index)]])
prim = C.primary_runs(off_runs[off_runs["fold"] == off_runs["fold"].min()])
prim = prim.drop_duplicates(["model", "fs", "offset_s"])
prim["cfg"] = [C.config_label(x) for _, x in prim.iterrows()]
cover = prim.groupby("cfg")["offset_s"].nunique()
cfgs = cover[cover >= 2].index.tolist()
if not cfgs:
    st.info("No configuration has runs at two or more offsets yet.")
    st.stop()
fam_of = prim.drop_duplicates("cfg").set_index("cfg")["family"]
pref = ["market (all)", "macd (all)", "spot_vs_twap (all)", "cnn_lstm (boruta)", "cnn_lstm (all)", "logreg (all)",
        "lightgbm (all)"]
default = [c for c in pref if c in cfgs] or [c for c in cfgs if not c.startswith(("coin", "majority"))][:6]
sel = st.multiselect("Configurations", cfgs, default=default, key="dt_cfgs")
view = st.segmented_control("Show", ["accuracy", "gap"], default="accuracy", key="dt_view",
                            format_func={"accuracy": "Accuracy", "gap": "Gap to the market (pp)"}.get) or "accuracy"
mk_map = prim[prim["model"] == "market"].drop_duplicates("offset_s").set_index("offset_s")["accuracy"]
if not len(mk_map) and len(mkt_off):
    mk_map = mkt_off.set_index("offset_s")["accuracy"]
fig = go.Figure()
SYM = {"paper": "circle", "lit_dl": "square", "lit_ml": "diamond", "baseline": "triangle-up"}
non_mkt = [c_ for c_ in sel if not c_.startswith("market")]
for cfg_ in sel:
    sub = prim[prim["cfg"] == cfg_].sort_values("offset_s")
    is_mkt = sub["model"].iloc[0] == "market"
    k = non_mkt.index(cfg_) if cfg_ in non_mkt else -1
    col = C.ink("muted") if is_mkt else (C.slots()[k] if 0 <= k < 8 else C.ink("neutral"))
    yv = sub["accuracy"] if view == "accuracy" else 100 * (sub["accuracy"] - sub["offset_s"].map(mk_map))
    err = dict(type="data", symmetric=False, array=sub["acc_ci_hi"] - sub["accuracy"],
               arrayminus=sub["accuracy"] - sub["acc_ci_lo"], thickness=1, width=0, color=col) if view == "accuracy" else None
    fig.add_trace(go.Scatter(x=sub["offset_s"], y=yv, mode="lines+markers", name=cfg_,
                             line=dict(color=col, width=2, dash="dash" if is_mkt else None),
                             marker=dict(size=8, color=col, symbol=SYM.get(fam_of[cfg_], "circle")), error_y=err,
                             hovertemplate=cfg_ + "<br>t0 + %{x}s: %{y:.3f}<extra></extra>"))
    if len(sel) <= 4:
        fig.add_annotation(x=sub["offset_s"].iloc[-1], y=yv.iloc[-1], text=cfg_, showarrow=False, xanchor="left",
                           xshift=6, font=dict(size=10, color=C.ink("muted")))
if view == "accuracy":
    fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1))
    fig.update_yaxes(tickformat=".0%", title="Test accuracy (95% CI)")
else:
    fig.add_hline(0, line=dict(color=C.ink("muted"), width=1.5, dash="dash"), annotation_text="market",
                  annotation_font=dict(size=11, color=C.ink("muted")))
    fig.update_yaxes(title="Accuracy minus market accuracy (pp)")
fig.update_xaxes(title="Decision time (seconds after t0)", tickvals=config.OFFSETS)
C.style(fig, height=420)
if len(sel) <= 4:
    fig.update_layout(margin=dict(r=140))
C.show(fig, "dt_models")
st.caption("One colour per configuration (in the order picked; pick at most 8), marker = family (circle paper, "
           "square literature DL, diamond literature ML, triangle baseline); the dashed grey line is the market favourite. A gap that hovers around 0 pp (well within ±5 pp) means "
           "the price absorbs whatever the features know at that moment.")
tab = prim[prim["cfg"].isin(sel)].pivot_table(index="cfg", columns="offset_s", values="accuracy")
with st.expander("Table view"):
    st.dataframe(tab, column_config={c: st.column_config.NumberColumn(f"t0+{c}s", format="percent") for c in tab.columns})

# ---- backtest vs offset ----------------------------------------------------------------------------
st.subheader("Trading across decision times")
bt_opts = [c_ for c_ in (sel or cfgs) if not c_.startswith("market")] or (sel or cfgs)
# default: the non-baseline configuration with the best mean accuracy across offsets (not a baseline)
_nb = [c_ for c_ in bt_opts if fam_of.get(c_) != "baseline"]
_mean_acc = prim[prim["cfg"].isin(_nb)].groupby("cfg")["accuracy"].mean()
_def = _mean_acc.idxmax() if len(_mean_acc) else bt_opts[0]
bt_cfg = st.selectbox("Configuration to trade", bt_opts, index=bt_opts.index(_def), key="dt_bt_cfg",
                      help="Compared with buying the market favourite at the same decision time. Default: the "
                           "picked non-baseline configuration with the highest mean accuracy across offsets.")
paths = C.load_path_arrays()
rows = []
for _, rr in prim[prim["cfg"] == bt_cfg].sort_values("offset_s").iterrows():
    p = C.run_predictions(d, rr["run_key"])
    if not len(p):
        continue
    base = B.BacktestConfig()
    for name, c_ in (("model", base), ("market favourite", base.with_(strategy="market"))):
        res = B.run_backtest(p, c_, paths)
        pnl = res.equity["pnl"].to_numpy(dtype=float)
        if len(pnl) > 24 and np.any(pnl != 0):
            reps = M.block_bootstrap(pnl, block=12, n=500, seed=0) * len(pnl) / c_.start_capital * 100
            r_lo, r_hi = (float(v) for v in np.percentile(reps, [2.5, 97.5]))
        else:
            r_lo = r_hi = float("nan")
        rows.append({"offset_s": int(rr["offset_s"]), "strategy": name,
                     **{k: res.metrics[k] for k in ("ror_pct", "ror_per_day_pct", "hit_rate", "avg_entry",
                                                    "n_trades", "total_fees")},
                     "ror_lo": r_lo, "ror_hi": r_hi,
                     "skipped": int(sum(res.metrics.get(k, 0) or 0 for k in ("n_skipped_no_price", "n_no_path")))})
bt = pd.DataFrame(rows)
if len(bt):
    fig = go.Figure()
    s = C.slots()
    for name, col, dash in (("model", s[0], None), ("market favourite", C.ink("muted"), "dash")):
        sub = bt[bt["strategy"] == name]
        xoff = sub["offset_s"] + (-3 if name == "model" else 3)    # nudge so the two CIs do not overlap
        fig.add_trace(go.Scatter(x=xoff, y=sub["ror_pct"], mode="lines+markers",
                                 name=bt_cfg if name == "model" else name, line=dict(color=col, width=2, dash=dash),
                                 marker=dict(size=8, color=col),
                                 error_y=dict(type="data", symmetric=False, array=sub["ror_hi"] - sub["ror_pct"],
                                              arrayminus=sub["ror_pct"] - sub["ror_lo"], thickness=1, width=0,
                                              color=col),
                                 customdata=sub[["hit_rate", "avg_entry", "n_trades", "ror_lo", "ror_hi",
                                                 "offset_s"]].to_numpy(),
                                 hovertemplate="t0 + %{customdata[5]:.0f}s: ROR %{y:+.2f}% (95% CI "
                                               "%{customdata[3]:+.0f}% to %{customdata[4]:+.0f}%)<br>hit rate "
                                               "%{customdata[0]:.1%}, avg entry %{customdata[1]:.3f}, "
                                               "%{customdata[2]:.0f} trades<extra></extra>"))
    fig.add_hline(0, line=dict(color=C.ink("faint"), width=1))
    fig.update_xaxes(title="Decision time (seconds after t0)", tickvals=config.OFFSETS)
    fig.update_yaxes(title="Return on capital over the test period", ticksuffix="%")
    C.style(fig, height=340)
    C.show(fig, "dt_bt")
    st.caption("Bars: 95% block-bootstrap CI of the return (12-market blocks). Default backtest settings (buy "
               "and hold, long and short, $10 per trade, Polymarket taker fee); tune them on the Backtest page. "
               "'skipped' = markets where the chosen side had no ask "
               "strictly between $0 and $1 at that decision time (late in the period the likely winner's ask "
               "often reaches $1), so later offsets trade fewer markets.")
    bt = bt.assign(strategy=bt["strategy"].replace({"model": bt_cfg}))
    bt = bt[["offset_s", "strategy", "ror_pct", "ror_lo", "ror_hi", "ror_per_day_pct", "hit_rate", "avg_entry",
             "n_trades", "skipped", "total_fees"]]
    st.dataframe(bt, hide_index=True, column_config={
        "offset_s": st.column_config.NumberColumn("offset (s)"),
        "hit_rate": st.column_config.NumberColumn(format="percent"),
        "ror_pct": st.column_config.NumberColumn("ROR %", format="%.2f"),
        "ror_lo": st.column_config.NumberColumn("ROR CI lo", format="%.1f"),
        "ror_hi": st.column_config.NumberColumn("ROR CI hi", format="%.1f"),
        "ror_per_day_pct": st.column_config.NumberColumn("ROR % per day", format="%.2f"),
        "avg_entry": st.column_config.NumberColumn(format="%.3f"),
        "total_fees": st.column_config.NumberColumn("fees $", format="%.2f")})
