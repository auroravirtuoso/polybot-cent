"""Paper replication: Table 2-5 and Fig. 6/7 analogues next to the published numbers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from polylab import config
from polylab import stats as S
from polylab.dashboard import common as C
from polylab.dashboard import paper_ref as P

st.title("Paper replication")
st.caption(f"The paper's four models (CNN–LSTM, LSTNet, TCN, ARIMA) on the paper's five datasets, "
           f"varied over seeds 0-10 (W = 7) and windows 3/5/7/14/30 (seed 0), compared with the "
           f"published numbers. Source: {P.CITATION}.")

d = C.current_dir()
runs_all = C.ok_runs(d)
if not C.require_runs(runs_all, "the replication"):
    st.stop()

base = runs_all[(runs_all["family"] == "paper") & (runs_all["protocol"] == "paper")
                & runs_all["fs"].isin(C.PAPER_DATASETS) & runs_all["study"].isin(["seed", "window"])]
if not len(base):
    st.info("No paper-protocol runs of the paper's models in this results folder yet.")
    st.stop()
offs = sorted(base["offset_s"].unique())
folds = sorted(base["fold"].unique())
off = offs[0]
if len(offs) > 1:
    off = st.selectbox("Decision offset", offs, format_func=lambda o: f"t0 + {o}s", key="rep_off")
base = base[(base["offset_s"] == off) & (base["fold"] == folds[0])]
mkt = C.market_baseline(runs_all, off, int(folds[0]), "paper")
W0 = config.DEFAULT_WINDOW


def _series(df: pd.DataFrame, study: str, key: str, fixed: str, fixed_val: int) -> pd.DataFrame:
    """Runs of one study; the shared (seed 0, W 7) run is borrowed from other studies if missing."""
    s = df[df["study"] == study]
    extra = df[(df["study"] != study) & (df[fixed] == fixed_val)]
    extra = extra[extra["seed"].fillna(0).eq(0) & extra["window"].fillna(W0).eq(W0)]
    s = pd.concat([s, extra]).drop_duplicates(["model", "fs", key], keep="first")
    return s[s[fixed].fillna(fixed_val if fixed == "window" else 0) == fixed_val] if len(s) else s


seed_df = _series(base, "seed", "seed", "window", W0)
win_df = _series(base, "window", "window", "seed", 0)

# ---- Table 2 analogue --------------------------------------------------------------------
st.subheader("Table 2 analogue: accuracy over seeds and windows")
rows = []
for (m, fs), g in pd.concat([seed_df, win_df]).groupby(["model", "fs"]):
    sd_ = seed_df[(seed_df["model"] == m) & (seed_df["fs"] == fs)]["accuracy"]
    wd_ = win_df[(win_df["model"] == m) & (win_df["fs"] == fs)]["accuracy"]
    rows.append({"model": m, "fs": fs, "seed_mean": sd_.mean(), "seed_sd": sd_.std(ddof=1), "n_seed": len(sd_),
                 "window_mean": wd_.mean(), "window_sd": wd_.std(ddof=1), "n_window": len(wd_),
                 "max": g["accuracy"].max()})
t2 = pd.DataFrame(rows)
if not len(t2):
    st.info("No seed or window study runs yet.")
    st.stop()
pt2 = P.table2().rename(columns={"seed_mean": "paper_seed_mean", "seed_sd": "paper_seed_sd",
                                 "window_mean": "paper_window_mean", "window_sd": "paper_window_sd",
                                 "max": "paper_max"})
t2 = t2.merge(pt2, on=["model", "fs"], how="left")
order_m = {m: i for i, m in enumerate(C.PAPER_MODELS)}
order_f = {f: i for i, f in enumerate(C.PAPER_DATASETS)}
t2 = t2.sort_values(["model", "fs"], key=lambda s: s.map(order_m if s.name == "model" else order_f).fillna(99))
t2["task"] = t2["fs"] + " + " + t2["model"]

# dumbbell: paper max vs our seed mean (+- sd) and our max
fig = go.Figure()
tasks = t2["task"].tolist()[::-1]
tt = t2.iloc[::-1]
fig.add_trace(go.Scatter(x=tt["paper_max"], y=tasks, mode="markers", name=f"Paper, overall max ({P.CITATION_SHORT})",
                         marker=dict(symbol="diamond-open", size=10, color=C.ink("muted"), line=dict(width=2)),
                         hovertemplate="%{y}<br>paper max %{x:.2%}<extra></extra>"))
for m in C.PAPER_MODELS:
    sub = tt[tt["model"] == m]
    if not len(sub):
        continue
    fig.add_trace(go.Scatter(
        x=sub["seed_mean"], y=sub["task"], mode="markers", name=f"Ours: {m} seed mean ± sd",
        marker=dict(size=9, color=C.model_color(m)),
        error_x=dict(type="data", array=sub["seed_sd"].fillna(0), thickness=1.5, width=0, color=C.model_color(m)),
        customdata=np.c_[sub["seed_sd"], sub["max"], sub["n_seed"]],
        hovertemplate="%{y}<br>ours seed mean %{x:.2%} ± %{customdata[0]:.2%} (n=%{customdata[2]})"
                      "<br>ours overall max %{customdata[1]:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=sub["max"], y=sub["task"], mode="markers", name=f"Ours: {m} max", showlegend=False,
                             marker=dict(symbol="line-ns-open", size=12, color=C.model_color(m), line=dict(width=2)),
                             hovertemplate="%{y}<br>ours max %{x:.2%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Ours: best single run (tick)",
                         marker=dict(symbol="line-ns-open", size=12, color=C.ink("muted"), line=dict(width=2)),
                         hoverinfo="skip"))
C.ref_lines(fig, mkt["accuracy"], axis="x")
fig.update_xaxes(tickformat=".0%", title="Test accuracy")
fig.update_yaxes(categoryorder="array", categoryarray=tasks, showgrid=False)
C.style(fig, height=max(360, 24 * len(tasks) + 110))
C.show(fig, "rep_dumbbell")
st.caption("Hollow diamonds: the paper's overall max on daily BTC (test = 729 days). Dots: our mean over seeds "
           "with ± 1 sd; ticks: our best single run (an optimistic, cherry-picked number like the paper's "
           "'overall max'). A single run's 95% CI on ~440 markets is about ± 4.7 pp, wider than most of the "
           "seed-to-seed spread.")

show = t2[["task", "seed_mean", "seed_sd", "window_mean", "window_sd", "max", "paper_seed_mean", "paper_seed_sd",
           "paper_window_mean", "paper_window_sd", "paper_max", "n_seed", "n_window"]].copy()
show["max_minus_paper"] = show["max"] - show["paper_max"]
st.dataframe(show, hide_index=True, column_config={
    "task": st.column_config.TextColumn(pinned=True),
    **C.pct_columns(["seed_mean", "window_mean", "max", "paper_seed_mean", "paper_window_mean", "paper_max",
                     "max_minus_paper"]),
    **{c: st.column_config.NumberColumn(c, format="percent") for c in ("seed_sd", "window_sd", "paper_seed_sd",
                                                                       "paper_window_sd")}})

# ---- Fig. 6 / 7 analogues ----------------------------------------------------------------
st.subheader("Fig. 6 and 7 analogues: accuracy vs seed and vs window")


def facets(df: pd.DataFrame, xcol: str, title: str, key: str) -> None:
    dss = [f for f in C.PAPER_DATASETS if f in set(df["fs"])] + sorted(set(df["fs"]) - set(C.PAPER_DATASETS))
    if not dss:
        st.info(f"No {xcol} study runs yet.")
        return
    fig = make_subplots(rows=1, cols=len(dss), shared_yaxes=True, subplot_titles=dss, horizontal_spacing=0.02)
    for j, fs in enumerate(dss, start=1):
        for m in C.PAPER_MODELS:
            sub = df[(df["fs"] == fs) & (df["model"] == m)].sort_values(xcol)
            if not len(sub):
                continue
            x = sub[xcol].astype(int).astype(str) if xcol == "window" else sub[xcol]
            fig.add_trace(go.Scatter(
                x=x, y=sub["accuracy"], mode="lines+markers", name=m, legendgroup=m, showlegend=j == 1,
                line=dict(color=C.model_color(m), width=2), marker=dict(size=7, color=C.model_color(m)),
                customdata=np.c_[sub["acc_ci_lo"], sub["acc_ci_hi"]],
                hovertemplate=f"{fs} + {m}<br>{xcol} %{{x}}: %{{y:.1%}}<br>95% CI %{{customdata[0]:.1%}}-%{{customdata[1]:.1%}}<extra></extra>"),
                row=1, col=j)
        C.ref_lines(fig, mkt["accuracy"], row=1, col=j, labels=False)
        if xcol == "window":
            fig.update_xaxes(type="category", row=1, col=j)
        else:
            fig.update_xaxes(dtick=1 if df[xcol].nunique() <= 6 else 2, row=1, col=j)
    # reference lines go in the legend: in-panel labels collide with the data lines
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="coin 50%", hoverinfo="skip",
                             line=dict(color=C.ink("faint"), width=1)), row=1, col=1)
    if np.isfinite(mkt["accuracy"]):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"market favourite {mkt['accuracy']:.1%}",
                                 hoverinfo="skip", line=dict(color=C.ink("muted"), width=1.5, dash="dash")),
                      row=1, col=1)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(title_text=xcol)
    C.style(fig, height=360)
    fig.update_layout(legend=dict(y=-0.32, yanchor="top"), margin=dict(t=30, b=70))
    C.show(fig, key)


tab1, tab2 = st.tabs(["Fig. 6: seeds 0-10 (W = 7)", "Fig. 7: window sizes (seed 0)"])
with tab1:
    facets(seed_df, "seed", "seed", "rep_fig6")
    st.caption("Paper (Fig. 6): Boruta + CNN–LSTM stays well above the others for every seed; ARIMA is flat "
               "because it does not depend on the seed. Here: lines that wander inside the 50% to market band "
               "are noise, not signal.")
with tab2:
    facets(win_df, "window", "window", "rep_fig7")
    st.caption("Window = number of past markets (5-minute steps) in each input sequence; the paper used "
               "days. Paper (Fig. 7): LSTNet and TCN peak around W = 5 then decline.")

# ---- Table 3 / 4: Wilcoxon and Friedman --------------------------------------------------
st.subheader("Table 3 and 4 analogues: are the differences significant?")
scores: dict[str, pd.Series] = {}
for (m, fs), g in pd.concat([seed_df.assign(k="seed=" + seed_df["seed"].astype(int).astype(str)),
                             win_df.assign(k="win=" + win_df["window"].astype(int).astype(str))]).groupby(["model", "fs"]):
    g = g.drop_duplicates("k")
    scores[f"{fs} + {m}"] = pd.Series(g["accuracy"].to_numpy(), index=g["k"].to_numpy())
stats_json = C.load_stats(d)
wt = None
for k in ("wilcoxon", "wilcoxon_table", "table3"):
    v = stats_json.get(k)
    if isinstance(v, list) and v:
        wt = pd.DataFrame(v)
        break
    if isinstance(v, dict) and isinstance(v.get("rows"), list):
        wt = pd.DataFrame(v["rows"])
        break
src = "stats.json"
if wt is None or "p_value" not in wt.columns:
    src = "computed from runs.parquet"
    means = {k: v.mean() for k, v in scores.items()}
    best_task = max(means, key=means.get) if means else None
    wt = S.wilcoxon_table(scores, best=best_task) if best_task and len(scores) > 1 else pd.DataFrame()
fr_nc = stats_json.get("table4_no_constant") if isinstance(stats_json.get("table4_no_constant"), dict) else None
fr = None
for k in ("friedman", "table4"):
    v = stats_json.get(k)
    if isinstance(v, dict) and "p_value" in v:
        fr = v
        break
if fr is None and len(scores) > 2:
    fr = S.friedman(scores)

# stacked, not side by side: our table has 7 columns and would hide the Holm columns off-screen
c1, c2 = st.container(), st.container()
with c1:
    st.markdown(f"**Ours** (Wilcoxon signed-rank, best vs each, paired over seeds and windows; {src})")
    if len(wt):
        wt = wt.copy()
        for c_ in ("statistic", "p_value", "p_holm", "mean_diff", "n_pairs"):
            if c_ in wt.columns:
                wt[c_] = pd.to_numeric(wt[c_], errors="coerce")
        if "conclusion" in wt.columns and "p_value" in wt.columns:
            # stats.json: both sides are copies of one deterministic fit (ARIMA) -> one comparison, no test
            degenerate = wt["p_value"].isna()
            wt["conclusion"] = wt["conclusion"].fillna("").astype(str)
            wt.loc[degenerate & (wt["conclusion"] == ""), "conclusion"] = "n/a (constant vs constant)"
        n_pairs = sorted(set(pd.to_numeric(wt["n_pairs"], errors="coerce").dropna().astype(int))) if "n_pairs" in wt else []
        best_name = None
        if "pair" in wt.columns:
            heads = wt["pair"].astype(str).str.split(" vs ", n=1).str[0]
            if heads.nunique() == 1:     # "best vs each": name the best task once, keep the rows short
                best_name = heads.iloc[0]
                wt["pair"] = "vs " + wt["pair"].astype(str).str.split(" vs ", n=1).str[1]
        if best_name or n_pairs:
            st.caption((f"{best_name} vs each other task" if best_name else "")
                       + (f"; {', '.join(map(str, n_pairs))} paired seed/window runs per test" if n_pairs else ""))
        if "p_holm" in wt.columns:
            ph = pd.to_numeric(wt["p_holm"], errors="coerce")
            wt["after Holm"] = np.where(ph.isna(), "n/a", np.where(ph < 0.05, "Reject null", "Accept null"))
        cols = [c for c in ("pair", "mean_diff", "statistic", "p_value", "conclusion", "p_holm", "after Holm")
                if c in wt.columns]
        view = wt[cols].copy()
        for c_, fmt in (("statistic", "{:g}"), ("p_value", "{:.4f}"), ("p_holm", "{:.4f}")):
            if c_ in view.columns:   # text, so an untested pair shows a dash instead of "None"
                view[c_] = view[c_].map(lambda v, f=fmt: f.format(v) if pd.notna(v) else "–")
        st.dataframe(view, hide_index=True, height=min(800, 42 + 35 * len(view)), column_config={
            "mean_diff": st.column_config.NumberColumn("Δ mean acc", format="percent"),
            "statistic": st.column_config.TextColumn("statistic", alignment="right"),
            "p_value": st.column_config.TextColumn("p (raw)", alignment="right"),
            "conclusion": st.column_config.TextColumn("conclusion (raw p)"),
            "p_holm": st.column_config.TextColumn("p (Holm)", alignment="right")})
    else:
        st.info("Needs at least two model × dataset tasks with paired seed/window runs.")
with c2:
    st.markdown(f"**Paper** (Table 3: Boruta + CNN–LSTM vs ...)")
    p3 = P.table3()
    p3["pair"] = "vs " + p3["fs"] + " + " + p3["model"]
    st.dataframe(p3[["pair", "statistic", "p_value", "conclusion"]], hide_index=True,
                 height=min(520, 36 + 35 * len(p3)),
                 column_config={"p_value": st.column_config.NumberColumn(format="%.4f")})
st.caption("'Accept null' is the paper's wording for 'no significant difference'. A Wilcoxon test over "
           "seeds measures whether one model is consistently ahead *across random restarts on the same "
           "test set*; it says nothing about whether either model generalises, so it can 'reject' even "
           "when both are inside the noise band of the test set. The p (Holm) column corrects for the "
           "number of comparisons; the paper did not. 'conclusion (raw p)' follows the paper (p < 0.05 without "
           "correction); 'after Holm' is the corrected verdict. ARIMA is deterministic, so its 15 'pairs' are copies "
           "of one fit: a constant-vs-constant pair is a single comparison and gets no p-value.")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Ours** (Friedman, all tasks)")
    if fr:
        st.write(f"statistic {fr.get('statistic', float('nan')):.1f}, p = {fr.get('p_value', float('nan')):.3g}, "
                 f"{fr.get('n_blocks', '?')} blocks × {fr.get('k_models', '?')} tasks: **{fr.get('conclusion', '')}**")
        mr = fr.get("mean_ranks") or {}
        if mr:
            mrd = pd.Series(mr, name="mean rank (1 = best)").sort_values().reset_index().rename(columns={"index": "task"})
            st.dataframe(mrd, hide_index=True, height=min(800, 42 + 35 * len(mrd)))
        if fr_nc and fr_nc.get("p_value") is not None:
            drop = fr_nc.get("dropped_constant") or []
            st.write(f"Without the {len(drop)} constant (deterministic) tasks: statistic "
                     f"{fr_nc.get('statistic', float('nan')):.1f}, p = {fr_nc.get('p_value', float('nan')):.3g}, "
                     f"{fr_nc.get('k_models', '?')} tasks: **{fr_nc.get('conclusion', '')}**")
            st.caption("Constant tasks keep the same rank in every block, which inflates the statistic; "
                       "dropped: " + ", ".join(drop) + ".")
    else:
        st.info("Not enough paired runs for a Friedman test yet.")
with c2:
    st.markdown("**Paper** (Table 4)")
    st.write(f"statistic {P.TABLE4['statistic']:.0f}, p = {P.TABLE4['p_value']:.3g}: **{P.TABLE4['conclusion']}**")

# ---- Table 5 -----------------------------------------------------------------------------
st.subheader("Table 5 analogue: metrics of the best task")
if len(t2):
    bt = t2.sort_values("seed_mean", ascending=False).iloc[0]
    allr = pd.concat([seed_df, win_df])
    task_runs = allr[(allr["model"] == bt["model"]) & (allr["fs"] == bt["fs"])]
    best_run = task_runs.sort_values("accuracy", ascending=False).iloc[0]
    prim = C.primary_runs(task_runs).iloc[0]
    keys = ["accuracy", "recall", "precision", "f1", "auc", "mcc"]
    mrow = runs_all[(runs_all["model"] == "market") & (runs_all["offset_s"] == off) & (runs_all["fold"] == folds[0])]
    mkt_metrics = ([float(mrow.iloc[0][k]) for k in keys] if len(mrow)
                   else [mkt.get(k, np.nan) if k in ("accuracy", "auc") else np.nan for k in keys])
    t5 = pd.DataFrame({
        "metric": keys,
        f"ours: {bt['task']}, best run": [best_run[k] for k in keys],
        f"ours: {bt['task']}, primary run": [prim[k] for k in keys],
        "ours: market favourite": mkt_metrics,
        "paper: Boruta + CNN–LSTM": [P.TABLE5[k] for k in keys],
    })
    st.dataframe(t5, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f")
                                                     for c in t5.columns if c != "metric"})
    st.caption(f"Best task = highest mean accuracy over seeds ({bt['task']}). The 'best run' column is "
               f"the analogue of the paper's number (its overall max, {C.config_label(best_run, True)}); "
               f"the primary run is seed 0, W 7. Its test accuracy CI: "
               f"{C.ci(prim['acc_ci_lo'], prim['acc_ci_hi'])}.")
