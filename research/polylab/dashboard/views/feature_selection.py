"""Feature selection: Table 1 / Table 7 analogues, method x feature heatmap, literature FS study."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab import features as F
from polylab.dashboard import common as C
from polylab.dashboard import paper_ref as P

st.title("Feature selection")
st.caption("Which of our ~90 order-book, BTC, TWAP and history features each selection method keeps "
           "(fitted on the training split only). The paper's analogue is its 87 on-chain metrics "
           "(Table 1 counts, Table 7 lists).")

d = C.current_dir()
feats = C.load_features(d)
runs_all = C.ok_runs(d)
meta = C.load_meta(d)
excl = C.excluded_features(meta)
if d is None or not len(feats):
    if d is not None and len(runs_all):
        st.info("features.parquet has not been written yet (the runner writes it as selections finish).")
    else:
        C.require_runs(runs_all, "the feature-selection view")
    st.stop()

feats = feats.copy()
feats["selected"] = feats["selected"].astype(bool)
c1, c2 = st.columns([1, 3])
offs = sorted(feats["offset_s"].unique())
with c1:
    off = st.selectbox("Decision offset", offs, format_func=lambda o: f"t0 + {int(o)}s", key="fs_off")
f = feats[feats["offset_s"] == off]
folds = sorted(f["fold"].unique())
if len(folds) > 1:
    with c2:
        fold = st.selectbox("Fold", folds, key="fs_fold", format_func=C.fold_label,
                            help="Walk-forward folds re-run the selection on each expanding training window")
else:
    fold = folds[0]
f = f[f["fold"] == fold]
st.caption(f"Excluded from every method: {', '.join(f'`{e}`' for e in excl)} (day-of-week: with about a week "
           "of recordings the test days' weekdays never occur in training, so these features only extrapolate).")

methods = f["fs"].unique().tolist()
order = [m for m in C.PAPER_DATASETS if m in methods] + sorted(set(methods) - set(C.PAPER_DATASETS))
counts = f.groupby("fs")["selected"].sum().reindex(order)
if "is_transform" in f.columns and "n_output" in f.columns:
    tr_ = f[f["is_transform"].fillna(False).astype(bool)].groupby("fs")["n_output"].max()
    for m_, n_ in tr_.items():
        if pd.notna(n_) and m_ in counts.index:
            counts[m_] = n_
transforms = set(tr_.index) if "is_transform" in f.columns and "n_output" in f.columns else {"pca"}
n_total = f.groupby("fs")["feature"].nunique().reindex(order)

# ---- Table 1 analogue ---------------------------------------------------------------------
st.subheader("Table 1 analogue: how many features each method keeps")
fig = go.Figure()
fig.add_trace(go.Bar(y=order, x=counts.values, orientation="h", name="Ours: features kept",
                     marker=dict(color=C.slots()[0], cornerradius=4), text=counts.values.astype(int),
                     textposition="outside", cliponaxis=False,
                     hovertemplate="%{y}: %{x} of %{customdata} features<extra></extra>",
                     customdata=n_total.values))
pv = [P.TABLE1.get(m, np.nan) for m in order]
fig.add_trace(go.Scatter(y=order, x=pv, mode="markers", name=f"Paper (of 87; {P.CITATION_SHORT})",
                         marker=dict(symbol="diamond-open", size=11, color=C.ink("muted"), line=dict(width=2)),
                         hovertemplate="%{y}: paper kept %{x} of 87<extra></extra>"))
fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], showgrid=False)
fig.update_xaxes(title="Number of features (components for transforms)")
fig.update_layout(bargap=0.45)
C.style(fig, height=max(240, 30 * len(order) + 90))
C.show(fig, "fs_counts")
t1 = pd.DataFrame({"method": order, "ours_kept": counts.values.astype(int), "ours_of": n_total.values.astype(int),
                   "paper_kept_of_87": pv})
if len(runs_all):
    nf = runs_all[(runs_all["offset_s"] == off)].groupby("fs")["n_features"].median()
    t1["n_features_in_runs"] = t1["method"].map(nf)
with st.expander("Table view"):
    st.dataframe(t1, hide_index=True)
st.caption("Boruta here is strict (faithful algorithm: shadow features, two-sided binomial test, "
           "Bonferroni): on 5-minute data almost no feature is reliably more important than its shuffled "
           "shadow, so it keeps only a handful, where the paper kept 26 of 87. Transforms ("
           + ", ".join(sorted(transforms)) + ") return components rather than a subset; their bar counts components.")

# ---- heatmap method x feature -------------------------------------------------------------
st.subheader("Table 7 analogue: selected features by method")
groups = F.feature_groups(int(off))
feat_order, feat_group = [], {}
for g, cols in groups.items():
    for c in cols:
        if c in set(f["feature"]):
            feat_order.append(c)
            feat_group[c] = g
feat_order += sorted(set(f["feature"]) - set(feat_order))
mode = st.segmented_control("Cell shows", ["selected", "score rank"], default="selected", key="fs_hm_mode") or "selected"
mat = f.pivot_table(index="fs", columns="feature", values="selected", aggfunc="max").reindex(index=order,
                                                                                               columns=feat_order)
score = f.pivot_table(index="fs", columns="feature", values="score", aggfunc="max").reindex(index=order,
                                                                                               columns=feat_order)
rank = score.rank(axis=1, pct=True)
z = mat.astype(float).to_numpy() if mode == "selected" else rank.to_numpy()
seq = C.seq_scale()
cs = [[0, seq[0][1]], [0.5, seq[0][1]], [0.5, seq[5][1]], [1, seq[5][1]]] if mode == "selected" else seq
# transforms (pca) consume every input and output components: say so on the row label
ylab = [f"{m_} (transform, all inputs)" if m_ in transforms else m_ for m_ in order]
hm = go.Figure(go.Heatmap(
    z=z, x=[c.removeprefix("f_") for c in feat_order], y=ylab, colorscale=cs, zmin=0, zmax=1, xgap=1, ygap=2,
    showscale=mode != "selected",
    colorbar=dict(title="score<br>pct rank", thickness=10, tickformat=".0%"),
    customdata=np.dstack([score.to_numpy(), np.array([[feat_group.get(c, "") for c in feat_order]] * len(order)),
                          mat.astype(float).to_numpy()]),
    hovertemplate="%{y} / %{x}<br>group: %{customdata[1]}<br>selected: %{customdata[2]}<br>score: %{customdata[0]:.4g}<extra></extra>",
))
# group separators
pos = 0
for g, cols in groups.items():
    n = sum(c in set(f["feature"]) for c in cols)
    if n >= 4:
        hm.add_annotation(x=pos + n / 2 - 0.5, y=1.0, yref="paper", yanchor="bottom", text=g, showarrow=False,
                          font=dict(size=10, color=C.ink("muted")))
    if n:
        pos += n
        if pos < len(feat_order):
            hm.add_vline(pos - 0.5, line=dict(color=C.ink("faint"), width=1))
hm.update_xaxes(tickangle=-90, tickfont=dict(size=8), showgrid=False, dtick=1, automargin=True)
hm.update_yaxes(showgrid=False, autorange="reversed", automargin=True)
C.style(hm, height=max(280, 26 * len(order) + 230), legend=False)
hm.update_layout(margin=dict(t=40))
C.show(hm, "fs_heatmap")
st.caption("Filled cells: kept by that method. Features are grouped by source (BTC spot, TWAP, order book, "
           "flow, trades, history, calendar). Switch to 'score rank' to see each method's importance ranking "
           "even for features it dropped (methods without per-feature scores stay empty).")

# ---- consensus + per method detail --------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Most often selected** (share of methods that keep the feature)")
    sel_methods = [m for m in order if m not in ("all", "none", "univariate", "pca")]
    cons = f[f["fs"].isin(sel_methods)].groupby("feature")["selected"].mean().sort_values(ascending=False).head(20)
    cf = go.Figure(go.Bar(x=cons.values, y=[c.removeprefix("f_") for c in cons.index], orientation="h",
                          marker=dict(color=C.slots()[0], cornerradius=4),
                          hovertemplate="%{y}: kept by %{x:.0%} of methods<extra></extra>"))
    cf.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10))
    cf.update_xaxes(tickformat=".0%", range=[0, 1])
    C.style(cf, height=520, legend=False)
    C.show(cf, "fs_consensus")
    st.caption(f"Across {len(sel_methods)} selection methods (excluding all / univariate / pca).")
with c2:
    st.markdown("**One method in detail**")
    m = st.selectbox("Method", order, key="fs_method",
                     index=order.index("boruta") if "boruta" in order else 0)
    det = f[f["fs"] == m][["feature", "selected", "score"]].copy()
    det["group"] = det["feature"].map(feat_group)
    det = det.sort_values(["selected", "score"], ascending=[False, False])
    st.dataframe(det, hide_index=True, height=480,
                 column_config={"score": st.column_config.NumberColumn(format="%.4g")})

# ---- literature FS study --------------------------------------------------------------------
st.subheader("Literature feature-selection methods: does the choice matter?")
lit = runs_all[(runs_all["study"] == "fs_lit") & (runs_all["offset_s"] == off)]
if not len(lit):
    st.info("No literature FS study runs (study = fs_lit) in this results folder yet.")
else:
    lit = C.primary_runs(lit)
    mkt = C.market_baseline(runs_all, int(off), int(fold))
    models = [m for m in ("cnn_lstm", "lightgbm", "logreg") if m in set(lit["model"])] + \
        sorted(set(lit["model"]) - {"cnn_lstm", "lightgbm", "logreg"})
    fsm = sorted(lit["fs"].unique())
    lf = go.Figure()
    s = C.slots()
    for i, mdl in enumerate(models):
        sub = lit[lit["model"] == mdl].set_index("fs").reindex(fsm)
        color = s[i] if i < 3 else C.ink("neutral")
        lf.add_trace(go.Scatter(
            x=sub["accuracy"], y=fsm, mode="markers", name=mdl, offsetgroup=mdl, orientation="h",
            marker=dict(size=9, color=color, symbol=["circle", "square", "diamond"][i % 3]),
            error_x=dict(type="data", symmetric=False, array=sub["acc_ci_hi"] - sub["accuracy"],
                         arrayminus=sub["accuracy"] - sub["acc_ci_lo"], thickness=1.5, width=0, color=color),
            customdata=np.c_[sub["acc_ci_lo"], sub["acc_ci_hi"], sub["n_features"]],
            hovertemplate=f"{mdl} on %{{y}}<br>%{{x:.1%}} (95% CI %{{customdata[0]:.1%}}-%{{customdata[1]:.1%}})"
                          "<br>%{customdata[2]} features<extra></extra>"))
    C.ref_lines(lf, mkt["accuracy"], axis="x")
    lo_x = float(np.nanmin([lit["acc_ci_lo"].min(), 0.5, mkt["accuracy"]])) - 0.01
    hi_x = float(np.nanmax([lit["acc_ci_hi"].max(), mkt["accuracy"]])) + 0.01
    lf.update_xaxes(tickformat=".0%", title="Test accuracy with 95% CI", range=[lo_x, hi_x])
    lf.update_yaxes(showgrid=False)
    lf.update_layout(scattermode="group", scattergap=0.4)
    C.style(lf, height=max(300, 40 * len(fsm) + 100))
    C.show(lf, "fs_lit")
    st.caption("Each literature selection method (correlation filter, XGBoost / RF importance, best-first, "
               "PCA, PSO, VIF, evolution strategy) evaluated with logistic regression, LightGBM and CNN–LSTM. "
               "Overlapping CIs mean the selection method makes no measurable difference.")
    st.dataframe(lit[["fs", "model", "accuracy", "acc_ci_lo", "acc_ci_hi", "auc", "n_features", "pred_up_rate"]]
                 .sort_values("accuracy", ascending=False), hide_index=True,
                 column_config=C.pct_columns(["accuracy", "acc_ci_lo", "acc_ci_hi", "pred_up_rate"]))
