"""Overview: headline numbers, honest verdict, leaderboard with 95% CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab.dashboard import common as C
from polylab.dashboard import paper_ref

st.title("Overview")
st.caption("Does any method from Omole & Enke (2024) predict Polymarket's BTC 5-minute Up/Down "
           "outcome better than a coin flip, and better than the market price itself?")

d = C.current_dir()
runs_all = C.ok_runs(d)
if not C.require_runs(runs_all, "the overview"):
    st.stop()
runs_all = C.add_pred_up_rate(runs_all, d)

r = C.filter_bar(runs_all, "ov")
how = st.segmented_control(
    "Leaderboard rows", ["primary", "mean", "best"], default="primary", key="ov_how",
    format_func={"primary": "Primary run (seed 0, W 7)", "mean": "Mean over seeds/windows",
                 "best": "Best run (optimistic)"}.get,
    help="Primary = the run fixed before looking at test results. 'Best' picks the luckiest "
         "seed/window per model on the test set, so it is biased upward.") or "primary"
if not len(r):
    st.warning("No runs match these filters.")
    st.stop()

off = int(r["offset_s"].iloc[0])
prot = str(r["protocol"].iloc[0])
fold = int(r["fold"].iloc[0])
mkt = C.market_baseline(runs_all, off, fold, prot)
mk_acc = mkt["accuracy"]

# ---- per-configuration tests for the current filter (primary run per model x dataset) -------
prim = C.primary_runs(r)
sig = C.significance(prim[~prim["model"].isin(["market", "coin"])], d, mk_acc)
n_cfg = len(sig)
n_coin = int(sig["beats_coin"].sum())
n_mkt = int(sig["beats_market"].sum())
best = sig[sig["family"] != "baseline"].sort_values("accuracy", ascending=False).head(1)
best = best.iloc[0] if len(best) else (sig.sort_values("accuracy", ascending=False).iloc[0] if n_cfg else None)

# ---- global verdict: every primary non-baseline run of this results folder (stats.json) ------
stats_json = C.load_stats(d)
v = stats_json.get("verdict") if isinstance(stats_json.get("verdict"), dict) else None
gl = C.runner_primary(runs_all)
gl = gl[gl["family"] != "baseline"]
gsig = C.significance(gl, d, mk_acc)
if v:
    n_all = int(v.get("n_non_baseline", len(gl)))
    g_coin, g_mkt = int(v.get("beat_coin_holm", 0)), int(v.get("beat_market_acc_holm", 0))
    g_brier, g_worse = int(v.get("beat_market_brier_holm", 0)), int(v.get("worse_than_market_acc_holm", 0))
    g_worse_brier = int(v.get("worse_than_market_brier_holm", 0))
    raw_mkt, raw_coin = v.get("beat_market_acc_raw_p05"), v.get("beat_coin_raw_p05")
    exp_fp = v.get("expected_false_positives_at_p05")
    share_above = v.get("share_above_market_acc")
    vsrc = "stats.json"
else:
    n_all = len(gsig)
    g_coin, g_mkt = int(gsig["beats_coin"].sum()), int(gsig["beats_market"].sum())
    g_brier, g_worse = int(gsig["beats_market_brier"].sum()), int(gsig["worse_than_market"].sum())
    g_worse_brier = int(((gsig["p_brier_dm_holm"] < 0.05) & (gsig["brier_minus_mkt"] > 0)).sum())
    gap = gsig["acc_minus_mkt"]
    raw_mkt = int(((gsig["p_mcnemar"] < 0.05) & (gap > 0)).sum())
    raw_coin = int(((gsig["p_binom"] < 0.05) & (gsig["accuracy"] > 0.5)).sum())
    exp_fp = 0.05 * n_all
    share_above = float((gap > 0).mean()) if n_all else None
    vsrc = "provisional: " + (gsig["source"].iloc[0] if n_all else "no tests")

c1, c2, c3, c4 = st.columns(4)
if best is not None:
    c1.metric("Best non-baseline method", C.pct(best["accuracy"]),
              delta=f"{100 * (best['accuracy'] - mk_acc):+.1f} pp vs market" if np.isfinite(mk_acc) else None,
              delta_color="off", help="Highest accuracy among the primary runs matching the filters. Picking "
                                      "the maximum of many noisy scores is itself optimistic.")
    pm = best.get("p_mcnemar_holm", np.nan)
    sig_txt = ("" if not pd.notna(pm) else
               f"  \nvs market: p = {pm:.2g} (Holm), " + ("significant" if best.get("beats_market") else "not significant"))
    c1.caption(f"{C.config_label(best)}  \n{C.ci(best['acc_ci_lo'], best['acc_ci_hi'])}{sig_txt}")
c2.metric("Market price (follow the favourite)", C.pct(mk_acc), help="Predict Up iff the Up mid at the "
          "decision time is >= 0.5. This is what the price already knows.")
c2.caption(C.ci(mkt["lo"], mkt["hi"]))
c3.metric("Coin flip", "50.0%")
c3.caption(f"n = {int(best['n_test']) if best is not None and pd.notna(best['n_test']) else 'n/a'} test markets")
c4.metric("Runs that beat the market", f"{g_mkt} of {n_all}",
          help="Exact McNemar test of accuracy vs the market favourite on the same markets, Holm-corrected "
               "over every primary non-baseline run in this results folder.")
c4.caption(f"{g_coin} of {n_all} beat a coin flip (binomial, Holm)")

lines = []
if n_all:
    if g_mkt == 0:
        lines.append(f"**No method beats the market price.** Of {n_all} fitted runs (every model, dataset, "
                     f"seed, window and decision time), none predicts the outcome significantly more often than "
                     f"simply following the market favourite, after correcting for the number of tests (Holm).")
    else:
        names = gsig[gsig["beats_market"]].sort_values("accuracy", ascending=False)
        top = ", ".join(C.config_label(x, True) for _, x in names.head(5).iterrows())
        lines.append(f"**{g_mkt} of {n_all} runs beat the market price** after Holm correction"
                     + (f": {top}" if top else "") + ".")
    if g_coin == 0:
        lines.append("None is significantly better than a coin flip either.")
    else:
        bc = gsig[gsig["beats_coin"]]
        late = int((bc["offset_s"] > 0).sum())
        early = bc[bc["offset_s"] == 0].sort_values("accuracy", ascending=False)
        mk_by_off = {}
        for row in stats_json.get("market") or []:
            if row.get("fold") == 0:
                mk_by_off.setdefault(int(row.get("offset_s", 0)), row.get("accuracy"))
        txt = f"{g_coin} runs beat a coin flip"
        if late:
            hi_off = max(mk_by_off) if mk_by_off else None
            txt += (f"; {'all' if late == g_coin else late} of them decide later in the period (t0 + 60 s or more), when the price has already "
                    f"moved toward the answer" + (f" (the market favourite is right {C.pct(mk_by_off[hi_off])} at "
                                                  f"t0 + {hi_off}s)" if hi_off else ""))
        if len(early):
            top = ", ".join(C.config_label(x, True) for _, x in early.head(3).iterrows())
            txt += (f". At the period start, {len(early)} do ({top}{', ...' if len(early) > 3 else ''}), "
                    f"but the market favourite is right {C.pct(mk_acc)} there too, so beating 50% mostly means "
                    "having learned what the price already says")
        lines.append(txt + ".")
    if g_brier:
        lines.append(f"{g_brier} have significantly better-calibrated probabilities than the price (Brier, "
                     "Diebold-Mariano, Holm).")
    worse = [f"{g_worse} are significantly less accurate than the market"] if g_worse else []
    if g_worse_brier:
        worse.append(f"{g_worse_brier} have significantly worse probabilities (Brier)")
    if worse:
        lines.append("; ".join(worse) + ".")
    if raw_mkt is not None and exp_fp is not None:
        lines.append(f"Without correction, {raw_mkt} runs would look better than the market at p < 0.05; "
                     f"about {exp_fp:.0f} such false alarms are expected by chance alone"
                     + (f", and {C.pct(share_above, 0)} of runs land above the market line at all." if share_above is not None else "."))
    if best is not None:
        lines.append(f"Best primary run under the current filters: {C.config_label(best)}, {C.pct(best['accuracy'])} "
                     f"({C.ci(best['acc_ci_lo'], best['acc_ci_hi'])}). The paper's best, Boruta + CNN–LSTM, "
                     f"reported {C.pct(paper_ref.TABLE5['accuracy'], 2)} on daily BTC.")
with st.container(border=True):
    st.markdown("  \n".join(lines) if lines else "Not enough runs for a verdict yet.")
    st.caption(f"Verdict source: {vsrc}. Tests per run: exact binomial vs 50% (two-sided), exact McNemar vs "
               "the market favourite (Up iff mid >= 0.5) on the same markets, Diebold-Mariano on Brier scores; "
               "Holm-Bonferroni over all primary runs, alpha = 0.05. Search candidates, copied rows (ARIMA, the "
               "shared W 7 run) and pooled walk-forward rows are not counted twice."
               + (" The run is still in progress; numbers will change." if C.is_partial(d) else ""))

# ---- leaderboard chart ----------------------------------------------------------------
st.subheader("Leaderboard")
board = C.aggregate(r, how)
board = board.merge(sig[["model", "fs", "p_binom_holm", "p_mcnemar_holm", "beats_coin", "beats_market"]],
                    on=["model", "fs"], how="left")
board = board.sort_values("accuracy", ascending=False).reset_index(drop=True)
top_n = st.slider("Show top", 5, max(5, len(board)), min(30, max(5, len(board))), key="ov_top")
b = board.head(top_n).iloc[::-1]
labels = [C.config_label(x) for _, x in b.iterrows()]
fig = go.Figure()
for famname in C.FAMILIES + sorted(set(b["family"]) - set(C.FAMILIES)):
    m = b["family"] == famname
    if not m.any():
        continue
    sub = b[m]
    lab = [labels[i] for i in np.flatnonzero(m.to_numpy())]
    fig.add_trace(go.Scatter(
        x=sub["accuracy"], y=lab, mode="markers", name=C.FAMILY_LABELS.get(famname, famname),
        marker=dict(color=C.family_color(famname), size=9, line=dict(width=2, color="rgba(0,0,0,0)")),
        error_x=dict(type="data", symmetric=False, array=sub["acc_ci_hi"] - sub["accuracy"],
                     arrayminus=sub["accuracy"] - sub["acc_ci_lo"], thickness=1.5, width=0,
                     color=C.family_color(famname)),
        customdata=np.c_[sub["acc_ci_lo"], sub["acc_ci_hi"], sub["auc"], sub["mcc"], sub["brier"]],
        hovertemplate="<b>%{y}</b><br>accuracy %{x:.1%}<br>95% CI %{customdata[0]:.1%} - %{customdata[1]:.1%}"
                      "<br>AUC %{customdata[2]:.3f}, MCC %{customdata[3]:.3f}, Brier %{customdata[4]:.4f}<extra></extra>",
    ))
C.ref_lines(fig, mk_acc, axis="x")
fig.update_xaxes(tickformat=".0%", title="Test accuracy (dot) with 95% block-bootstrap CI (bar)")
fig.update_yaxes(categoryorder="array", categoryarray=labels, showgrid=False)
C.style(fig, height=max(320, 22 * len(b) + 90))
C.show(fig, "ov_board")
st.caption("Read the bars against the two reference lines: a CI that contains the dashed market line means the "
           "method is not distinguishable from following the market favourite (the formal paired test is the "
           "'p vs market' column); a CI containing 50% means it is not distinguishable from a coin. With roughly "
           "440 test markets the CI half-width is about 4.7 pp."
           + (" Mean rows show the average of the per-run CIs." if how == "mean" else ""))

# ---- table view -----------------------------------------------------------------------
cols = ["model", "family", "fs", "accuracy", "acc_ci_lo", "acc_ci_hi", "auc", "mcc", "brier", "precision",
        "recall", "f1", "train_acc", "pred_up_rate", "n_features", "n_test", "p_binom_holm", "p_mcnemar_holm"]
if how == "mean":
    cols[4:4] = ["acc_sd", "n_runs"]
tbl = board[[c for c in cols if c in board.columns]].copy()
tbl.insert(0, "flags", [
    " ".join(f for f, cond in (("beats market", x.get("beats_market") == True),
                                ("beats coin", x.get("beats_coin") == True),
                                ("collapsed", C.collapsed(x.get("pred_up_rate", np.nan))))
             if cond) for _, x in tbl.iterrows()])
st.dataframe(
    tbl, hide_index=True, height=min(600, 36 + 35 * len(tbl)),
    column_config={**C.pct_columns(["accuracy", "acc_ci_lo", "acc_ci_hi", "precision", "recall", "f1",
                                    "train_acc", "pred_up_rate", "acc_sd"]),
                   "flags": st.column_config.TextColumn(width=120, pinned=True),
                   "model": st.column_config.TextColumn(width=110, pinned=True),
                   "fs": st.column_config.TextColumn("dataset", width=110),
                   "auc": st.column_config.NumberColumn(format="%.3f"),
                   "mcc": st.column_config.NumberColumn(format="%.3f"),
                   "brier": st.column_config.NumberColumn(format="%.4f"),
                   "p_binom_holm": st.column_config.NumberColumn("p vs coin (Holm)", format="%.3g"),
                   "p_mcnemar_holm": st.column_config.NumberColumn("p vs market (Holm)", format="%.3g")},
)
st.caption(f"Market favourite on this test set: Brier {mkt['brier']:.4f}, AUC {mkt['auc']:.3f}. "
           "A Brier score below the market's would mean better-calibrated probabilities than the price. "
           "'collapsed' = the model predicts Up in under 10% or over 90% of markets (near-constant output). "
           "train_acc far above accuracy signals overfitting.")

# ---- walk-forward: the folds no tuning or selection step saw (stats.json) -------------------
wf_stats = stats_json.get("walkforward") if isinstance(stats_json.get("walkforward"), dict) else {}
unt = wf_stats.get("pooled_untouched") if isinstance(wf_stats.get("pooled_untouched"), dict) else None
if prot == "walkforward" and unt and unt.get("rows"):
    folds_txt = ", ".join(str(f) for f in unt.get("folds", []))
    st.subheader(f"Walk-forward, folds {folds_txt} only")
    ut = pd.DataFrame(unt["rows"]).sort_values("accuracy", ascending=False)
    ucols = ["model", "fs", "accuracy", "acc_ci_lo", "acc_ci_hi", "mkt_acc", "acc_minus_mkt", "auc", "brier",
             "pred_up_rate", "n_test", "p_mcnemar", "p_mcnemar_holm", "p_binom_holm"]
    st.dataframe(
        ut[[c for c in ucols if c in ut.columns]], hide_index=True,
        column_config={**C.pct_columns(["accuracy", "acc_ci_lo", "acc_ci_hi", "mkt_acc", "pred_up_rate"]),
                       "model": st.column_config.TextColumn(width=110, pinned=True),
                       "fs": st.column_config.TextColumn("dataset", width=110),
                       "acc_minus_mkt": st.column_config.NumberColumn("vs market", format="%+.3f"),
                       "auc": st.column_config.NumberColumn(format="%.3f"),
                       "brier": st.column_config.NumberColumn(format="%.4f"),
                       "p_mcnemar": st.column_config.NumberColumn("p vs market (raw)", format="%.3g"),
                       "p_mcnemar_holm": st.column_config.NumberColumn("p vs market (Holm)", format="%.3g"),
                       "p_binom_holm": st.column_config.NumberColumn("p vs coin (Holm)", format="%.3g")},
    )
    st.caption("The walk-forward configurations were chosen by their accuracy on the 80/20 test set, which is "
               "the same markets as the last walk-forward folds, so the pooled leaderboard above flatters them. "
               "This table pools only the earlier folds, whose labels no tuning or selection step saw "
               "(each fold also tunes its own hyperparameters on its own training rows). "
               "Holm is applied within this table.")

with st.expander("Run status and failures"):
    allr = C.load_runs(d)
    st.write(f"{int(allr['ok'].sum())} finished runs, {int((~allr['ok']).sum())} failed or incomplete.")
    errs = allr[~allr["ok"]]
    if len(errs):
        st.dataframe(errs[["run_key", "model", "fs", "study", "error"]], hide_index=True)
    st.write("Runs per study:")
    st.dataframe(allr.groupby(["protocol", "study"]).size().rename("runs").reset_index(), hide_index=True)
    tail = C.read_log_tail(d, 20)
    if tail:
        st.code(tail, language=None)
