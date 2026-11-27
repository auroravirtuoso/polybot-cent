"""Model explorer: one run in detail (confusion, ROC, calibration vs market, P(Up) over time, hours)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab import metrics as M
from polylab.dashboard import common as C

st.title("Model explorer")
st.caption("Pick one fitted run and look inside: where it is right, how its probabilities compare with "
           "the market's, and whether it actually learned anything or just outputs a constant.")

d = C.current_dir()
runs_all = C.ok_runs(d)
if not C.require_runs(runs_all, "the model explorer"):
    st.stop()
runs_all = C.add_pred_up_rate(runs_all, d)

prots = sorted(runs_all["protocol"].unique())
c0, _ = st.columns([1, 3])
with c0:
    prot = st.selectbox("Protocol", prots, index=prots.index("paper") if "paper" in prots else 0, key="mx_prot")
r = C.with_predictions(runs_all[runs_all["protocol"] == prot], d)   # search candidates / pooled rows have none
bp = C.best_primary(r)
prefer = {"model": bp["model"], "fs": bp["fs"], "offset_s": bp["offset_s"]} if bp is not None else {}
prefer["sw"] = "seed 0, W 7"
run = C.run_picker(r, "mx", prefer)
if run is None:
    st.warning("No run matches.")
    st.stop()
p = C.run_predictions(d, run["run_key"])
if not len(p):
    st.warning("This run has no rows in predictions.parquet (yet).")
    st.stop()

y = p["y"].to_numpy(dtype=float)
pu = p["p_up"].to_numpy(dtype=float)
mk = p["mkt_p_up"].to_numpy(dtype=float)
mm = M.classification_metrics(y, mk)
rate = float(run["pred_up_rate"]) if pd.notna(run["pred_up_rate"]) else float(np.mean(pu >= 0.5))

c = st.columns(6)
c[0].metric("Accuracy", C.pct(run["accuracy"]), delta=f"{100 * (run['accuracy'] - mm['accuracy']):+.1f} pp vs market",
            delta_color="off")
_pm = run.get("p_mcnemar_holm", np.nan)
c[0].caption(C.ci(run["acc_ci_lo"], run["acc_ci_hi"])
             + (f"; vs market p = {_pm:.2g} (Holm)" if pd.notna(_pm) else ""))
c[1].metric("ROC-AUC", f"{run['auc']:.3f}" if pd.notna(run["auc"]) else "n/a")
c[1].caption(f"market {mm['auc']:.3f}")
c[2].metric("MCC", f"{run['mcc']:.3f}" if pd.notna(run["mcc"]) else "n/a")
c[3].metric("Brier", f"{run['brier']:.4f}" if pd.notna(run["brier"]) else "n/a",
            delta=f"{run['brier'] - mm['brier']:+.4f} vs market" if pd.notna(run["brier"]) else None,
            delta_color="inverse")
c[3].caption(f"market {mm['brier']:.4f}; lower is better")
c[4].metric("Predicts Up", C.pct(rate))
c[4].caption(f"actual Up share {C.pct(np.nanmean(y))}")
c[5].metric("Train accuracy", C.pct(run["train_acc"]))
c[5].caption(f"{int(run['n_test'])} test markets" if pd.notna(run["n_test"]) else "")

if C.collapsed(rate):
    st.warning(f"Collapsed model: it predicts Up for {C.pct(rate)} of markets, so its output is close to a "
               f"constant. Its accuracy mostly reflects the class balance, not skill.", icon=":material/warning:")
elif np.nanstd(pu) < 0.01:
    st.warning(f"Near-constant probabilities (sd of P(Up) = {np.nanstd(pu):.4f}): the threshold at 0.5 decides "
               "everything; ranking-based AUC is more telling here.", icon=":material/warning:")
if pd.notna(run["train_acc"]) and run["train_acc"] - run["accuracy"] > 0.15:
    st.warning(f"Overfitting: train accuracy {C.pct(run['train_acc'])} vs test {C.pct(run['accuracy'])}.",
               icon=":material/warning:")

s = C.slots()
COL_M, COL_K = s[0], C.ink("muted")

# ---- confusion + ROC ------------------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    ok = np.isfinite(pu) & np.isfinite(y)
    cm = M.confusion(y[ok], pu[ok] >= 0.5)
    z = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])
    tot = z.sum()
    txt = [[f"{v}<br>{v / tot:.0%}" for v in row] for row in z]
    seq = C.ink("seq")
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted Up", "Predicted Down"], y=["Actual Up", "Actual Down"],
                               text=txt, texttemplate="%{text}", textfont=dict(size=15),
                               colorscale=[[0, seq[1]], [1, seq[5]]], showscale=False, xgap=3, ygap=3,
                               hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    C.style(fig, height=300, legend=False, title="Confusion matrix (threshold 0.5)")
    C.show(fig, "mx_cm")
    prec = cm["tp"] / max(1, cm["tp"] + cm["fp"])
    rec = cm["tp"] / max(1, cm["tp"] + cm["fn"])
    st.caption(f"Precision {prec:.3f}, recall {rec:.3f}, F1 {run['f1']:.3f}. "
               "Stronger colour = more markets.")
with c2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=C.ink("faint"), width=1),
                             name="chance", hoverinfo="skip"))
    rk = M.roc_curve(y, mk)
    fig.add_trace(go.Scatter(x=rk["fpr"], y=rk["tpr"], mode="lines", name=f"market (AUC {mm['auc']:.3f})",
                             line=dict(color=COL_K, width=2, dash="dash"),
                             hovertemplate="FPR %{x:.2f}, TPR %{y:.2f}<extra>market</extra>"))
    rm = M.roc_curve(y, pu)
    fig.add_trace(go.Scatter(x=rm["fpr"], y=rm["tpr"], mode="lines", name=f"{run['model']} (AUC {run['auc']:.3f})",
                             line=dict(color=COL_M, width=2),
                             hovertemplate="FPR %{x:.2f}, TPR %{y:.2f}<extra>model</extra>"))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.01])
    fig.update_xaxes(range=[0, 1.01])
    C.style(fig, height=300, title="ROC curve")
    C.show(fig, "mx_roc")
    st.caption("The closer to the top-left, the better the model ranks Up markets above Down ones. The "
               "dashed curve is the market price used as a probability.")

# ---- calibration + distribution --------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    nb = st.slider("Calibration bins", 5, 15, 10, key="mx_bins")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=C.ink("faint"), width=1),
                             name="perfect", hoverinfo="skip"))
    for name, prob, col, dash, sym in (("market", mk, COL_K, "dash", "square"), (run["model"], pu, COL_M, None, "circle")):
        cc = M.calibration_curve(y, prob, n_bins=nb, strategy="quantile")
        if not len(cc):
            continue
        fig.add_trace(go.Scatter(
            x=cc["p_mean"], y=cc["y_rate"], mode="lines+markers", name=name,
            line=dict(color=col, width=2, dash=dash), marker=dict(size=8, symbol=sym, color=col),
            error_y=dict(type="data", symmetric=False, array=cc["y_hi"] - cc["y_rate"],
                         arrayminus=cc["y_rate"] - cc["y_lo"], thickness=1, width=0, color=col),
            customdata=cc["n"],
            hovertemplate="predicted %{x:.2f}<br>observed Up %{y:.1%} (n=%{customdata})<extra>" + name + "</extra>"))
    fig.update_xaxes(title="Predicted P(Up)", range=[0, 1])
    fig.update_yaxes(title="Observed Up share", range=[0, 1], tickformat=".0%")
    C.style(fig, height=340, title="Calibration vs market")
    C.show(fig, "mx_cal")
    st.caption("Points on the diagonal = honest probabilities (Wilson 95% CI bars). Equal-count bins "
               "(each point = the same number of markets). The "
               "market price is itself a forecast; a model is only useful if it is better calibrated or "
               "sharper than the price.")
with c2:
    fig = go.Figure()
    bins = dict(start=0, end=1, size=0.025)
    fig.add_trace(go.Histogram(x=mk, xbins=bins, name="market", marker=dict(color=COL_K), opacity=0.55,
                               hovertemplate="P(Up) %{x}: %{y} markets<extra>market</extra>"))
    fig.add_trace(go.Histogram(x=pu, xbins=bins, name=run["model"], marker=dict(color=COL_M), opacity=0.75,
                               hovertemplate="P(Up) %{x}: %{y} markets<extra>model</extra>"))
    fig.add_vline(0.5, line=dict(color=C.ink("faint"), width=1))
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title="P(Up)", range=[0, 1])
    fig.update_yaxes(title="Markets")
    C.style(fig, height=340, title="Distribution of P(Up)")
    C.show(fig, "mx_hist")
    st.caption("A spike at one value means a collapsed, near-constant model.")

# ---- P(Up) over time ---------------------------------------------------------------------------
st.subheader("P(Up) over time")
t = pd.to_datetime(p["t0_ms"].to_numpy(), unit="ms", utc=True)
fig = go.Figure()
fig.add_trace(go.Scatter(x=t, y=mk, mode="lines", name="market P(Up)", line=dict(color=COL_K, width=1, dash="dot"),
                         hovertemplate="%{x|%b %d %H:%M} UTC<br>market %{y:.3f}<extra></extra>"))
fig.add_trace(go.Scatter(x=t, y=pu, mode="lines+markers", name=f"{run['model']} P(Up)",
                         line=dict(color=COL_M, width=1.5), marker=dict(size=4, color=COL_M),
                         hovertemplate="%{x|%b %d %H:%M} UTC<br>model %{y:.3f}<extra></extra>"))
up = y == 1
correct = (pu >= 0.5) == up
fig.add_trace(go.Scatter(x=t[up], y=np.full(up.sum(), 1.03), mode="markers", name="outcome Up",
                         marker=dict(symbol="triangle-up", size=7, color=C.ink("muted")),
                         hovertemplate="%{x|%b %d %H:%M}: resolved Up<extra></extra>"))
fig.add_trace(go.Scatter(x=t[~up], y=np.full((~up).sum(), -0.03), mode="markers", name="outcome Down",
                         marker=dict(symbol="triangle-down", size=7, color=C.ink("muted")),
                         hovertemplate="%{x|%b %d %H:%M}: resolved Down<extra></extra>"))
fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1))
fig.update_yaxes(range=[-0.08, 1.08], title="P(Up)")
fig.update_layout(hovermode="x unified")
C.style(fig, height=340)
C.show(fig, "mx_time")

win = st.slider("Rolling window (markets)", 12, 144, 48, step=12, key="mx_roll",
                help="48 markets = 4 hours")
roll_m = pd.Series(correct.astype(float)).rolling(win, min_periods=win // 2).mean()
mcorr = np.where(np.isfinite(mk), (mk >= 0.5) == up, np.nan)
roll_k = pd.Series(mcorr).rolling(win, min_periods=win // 2).mean()
fig = go.Figure()
fig.add_trace(go.Scatter(x=t, y=roll_k, mode="lines", name="market", line=dict(color=COL_K, width=2, dash="dash"),
                         hovertemplate="%{x|%b %d %H:%M}: %{y:.1%}<extra>market</extra>"))
fig.add_trace(go.Scatter(x=t, y=roll_m, mode="lines", name=run["model"], line=dict(color=COL_M, width=2),
                         hovertemplate="%{x|%b %d %H:%M}: %{y:.1%}<extra>model</extra>"))
fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1), annotation_text="coin 50%",
              annotation_font=dict(size=11, color=C.ink("muted")), annotation_position="bottom left")
fig.update_yaxes(tickformat=".0%", title=f"Rolling accuracy ({win} markets)")
fig.update_layout(hovermode="x unified")
C.style(fig, height=280)
C.show(fig, "mx_roll_fig")
st.caption("Triangles mark each market's real outcome. A rolling accuracy that swings around 50% with the "
           "market's line is what no edge looks like; a model with skill stays above the market line.")

# ---- per-hour accuracy ---------------------------------------------------------------------------
st.subheader("Accuracy by hour of day (UTC)")
hours = t.hour
dfh = pd.DataFrame({"h": hours, "m": correct.astype(float), "k": mcorr})
g = dfh.groupby("h").agg(n=("m", "size"), km=("m", "sum"), kk=("k", "sum"), nk=("k", "count"))
g = g.reindex(range(24), fill_value=0)
lo, hi = M.wilson_ci(g["km"].to_numpy(), g["n"].to_numpy())
acc_h = np.where(g["n"] > 0, g["km"] / g["n"].replace(0, np.nan), np.nan)
acc_k = np.where(g["nk"] > 0, g["kk"] / g["nk"].replace(0, np.nan), np.nan)
fig = go.Figure()
fig.add_trace(go.Bar(x=g.index, y=acc_h, name=run["model"], marker=dict(color=COL_M, cornerradius=4),
                     error_y=dict(type="data", symmetric=False, array=hi - acc_h, arrayminus=acc_h - lo,
                                  thickness=1, width=0, color=C.ink("muted")),
                     customdata=np.c_[g["n"], lo, hi],
                     hovertemplate="%{x}:00 UTC: %{y:.1%} (95% CI %{customdata[1]:.0%}-%{customdata[2]:.0%}, "
                                   "n=%{customdata[0]})<extra>model</extra>"))
fig.add_trace(go.Scatter(x=g.index, y=acc_k, mode="markers", name="market",
                         marker=dict(symbol="line-ew-open", size=18, color=COL_K, line=dict(width=3)),
                         hovertemplate="%{x}:00 UTC: market %{y:.1%}<extra></extra>"))
fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1))
fig.update_xaxes(dtick=1, title="Hour (UTC)", range=[-0.6, 23.6])
fig.update_layout(bargap=0.35)
fig.update_yaxes(tickformat=".0%", range=[0, 1])
C.style(fig, height=300)
C.show(fig, "mx_hour")
st.caption(f"Each hour has only ~{int(np.nanmedian(g['n'].replace(0, np.nan)))} test markets, so per-hour CIs "
           "are very wide (±15-20 pp); apparent good or bad hours are expected by chance.")

with st.expander("Run details and predictions"):
    st.write(f"run_key `{run['run_key']}`, family {run['family']}, {int(run['n_features']) if pd.notna(run['n_features']) else '?'} "
             f"features, fit {run['fit_seconds']:.1f}s" if pd.notna(run["fit_seconds"]) else f"run_key `{run['run_key']}`")
    try:
        st.json(json.loads(run["params"]) if isinstance(run["params"], str) else {}, expanded=False)
    except (TypeError, ValueError):
        st.code(str(run["params"]))
    out = p.assign(t0_utc=t, pred=np.where(pu >= 0.5, "Up", "Down"), correct=correct)
    st.dataframe(out[["t0_utc", "market_id", "y", "p_up", "pred", "correct", "mkt_p_up", "up_bid", "up_ask"]],
                 hide_index=True, height=300)
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(), file_name=f"predictions_{run['model']}.csv",
                       mime="text/csv")
