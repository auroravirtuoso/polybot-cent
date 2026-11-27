"""Data: coverage, gaps, class balance, TWAP source mix, split boundaries, feature shift."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats as sps

from polylab import config
from polylab import features as F
from polylab import metrics as M
from polylab import pipeline
from polylab.dashboard import common as C

st.title("Data")
st.caption("What the models were trained and tested on: one row per resolved Polymarket BTC 5-minute "
           "market recorded by polybot, with features computed at the decision time.")

c0, _ = st.columns([1, 3])
with c0:
    off = st.selectbox("Decision offset", config.OFFSETS, format_func=lambda o: f"t0 + {o}s", key="data_off")
df = C.load_dataset(int(off))
if not len(df):
    st.info(f"No dataset at {config.CACHE_DIR}/dataset_off{off}.parquet. Build it with "
            "`cd research && .venv/bin/python -m polylab.features --all`.")
    st.stop()

d = C.current_dir()
meta = C.load_meta(d)
excl = C.excluded_features(meta)
t = pd.to_datetime(df["t0_ms"], unit="ms", utc=True)
day = t.dt.strftime("%Y-%m-%d")
sp = pipeline.chronological_split(df)
part = np.empty(len(df), dtype=object)
part[sp.train], part[sp.valid], part[sp.test] = "train", "valid", "test"
bounds = {k: (t.iloc[idx[0]], t.iloc[idx[-1]]) for k, idx in sp._asdict().items() if len(idx)}

gaps_s = np.diff(df["t0_ms"].to_numpy() // 1000)
missing = int(np.sum(np.maximum(gaps_s // config.PERIOD_S - 1, 0)))
span_periods = int((df["t0_ms"].iloc[-1] - df["t0_ms"].iloc[0]) // 1000 // config.PERIOD_S + 1)

c = st.columns(5)
c[0].metric("Resolved markets", f"{len(df):,}")
c[0].caption(f"{t.iloc[0]:%b %d %H:%M} to {t.iloc[-1]:%b %d %H:%M} UTC")
c[1].metric("Days covered", f"{(t.iloc[-1] - t.iloc[0]).total_seconds() / 86400:.1f}")
c[2].metric("Missing periods", f"{missing:,}")
c[2].caption(f"coverage {len(df) / span_periods:.1%} of {span_periods:,} periods")
c[3].metric("Up share", C.pct(df["y"].mean()))
lo, hi = M.wilson_ci(int(df["y"].sum()), len(df))
c[3].caption(C.ci(float(lo), float(hi)))
c[4].metric("Quality OK", C.pct(df["q_ok"].mean()) if "q_ok" in df else "n/a")
c[4].caption(f"{len(F.feature_names(int(off)))} features, {sum(1 for f in df.columns if f.startswith('f_cal_dow'))} excluded")

s = C.slots()
SPLIT_COL = {"train": C.ink("faint"), "valid": s[3], "test": s[0]}


def split_shading(fig: go.Figure, xs_are_days: bool = False) -> None:
    for name, (a, b) in bounds.items():
        if name == "train":
            continue
        x0, x1 = (a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")) if xs_are_days else (a, b)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=SPLIT_COL[name], opacity=0.10, line_width=0,
                      annotation_text=name, annotation_position="top left",
                      annotation_font=dict(size=11, color=C.ink("muted")))


# ---- coverage ------------------------------------------------------------------------------------
st.subheader("Coverage")
per_day = df.groupby(day).size()
first_day, last_day = per_day.index[0], per_day.index[-1]
exp = pd.Series(288, index=per_day.index, dtype=float)
exp[first_day] = (pd.Timestamp(first_day, tz="UTC") + pd.Timedelta(days=1) - t.iloc[0]).total_seconds() // 300
exp[last_day] = (t.iloc[-1] - pd.Timestamp(last_day, tz="UTC")).total_seconds() // 300 + 1
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=per_day.index, y=per_day.values, name="resolved markets",
                         marker=dict(color=s[0], cornerradius=4),
                         customdata=np.c_[exp.values], hovertemplate="%{x}: %{y} of %{customdata[0]:.0f} periods<extra></extra>"))
    fig.add_trace(go.Scatter(x=exp.index, y=exp.values, mode="markers", name="periods in the day",
                             marker=dict(symbol="line-ew-open", size=26, color=C.ink("muted"), line=dict(width=2)),
                             hovertemplate="%{x}: %{y:.0f} periods<extra></extra>"))
    fig.update_yaxes(title="Markets per day (UTC)")
    C.style(fig, height=320)
    C.show(fig, "data_cov")
with c2:
    hh = pd.DataFrame({"day": day, "hour": t.dt.hour}).groupby(["day", "hour"]).size().unstack(fill_value=0)
    hh = hh.reindex(columns=range(24), fill_value=0).astype(float)
    # hours before the first / after the last recorded market are outside the recording, not gaps: blank
    first_h, last_h = t.iloc[0].floor("h"), t.iloc[-1].floor("h")
    for dd in hh.index:
        for hr in hh.columns:
            ts = pd.Timestamp(dd, tz="UTC") + pd.Timedelta(hours=int(hr))
            if ts < first_h or ts > last_h:
                hh.loc[dd, hr] = np.nan
    fig = go.Figure(go.Heatmap(z=hh.to_numpy(), x=list(range(24)), y=hh.index, zmin=0, zmax=12, hoverongaps=False,
                               colorscale=C.seq_scale(), xgap=1, ygap=1,
                               colorbar=dict(title="of 12", thickness=10),
                               hovertemplate="%{y} %{x}:00 UTC: %{z} of 12 markets<extra></extra>"))
    fig.update_xaxes(title="Hour (UTC)", dtick=2, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    C.style(fig, height=320, legend=False)
    C.show(fig, "data_cov_hm")
st.caption("Left: resolved markets per day against the number of 5-minute periods in that (partial) day. "
           "Right: markets per hour (12 = complete); cells that fade toward the background colour are recorder "
           "gaps or markets without a result; blank cells are outside the recording.")

gi = np.flatnonzero(gaps_s > config.PERIOD_S)
if len(gi):
    gaps = pd.DataFrame({"after": t.iloc[gi].to_numpy(), "next": t.iloc[gi + 1].to_numpy(),
                         "missing_periods": gaps_s[gi] // config.PERIOD_S - 1})
    gaps = gaps.sort_values("missing_periods", ascending=False)
    with st.expander(f"Gaps: {len(gaps)} breaks, {missing} missing periods (largest first)"):
        st.dataframe(gaps, hide_index=True, height=min(400, 36 + 35 * len(gaps)))

# ---- class balance -------------------------------------------------------------------------------
st.subheader("Class balance and split")
c1, c2 = st.columns(2)
with c1:
    g = df.groupby(day)["y"].agg(["sum", "count"])
    lo, hi = M.wilson_ci(g["sum"].to_numpy(), g["count"].to_numpy())
    share = g["sum"] / g["count"]
    fig = go.Figure(go.Scatter(x=g.index, y=share, mode="lines+markers", name="Up share",
                               line=dict(color=s[0], width=2), marker=dict(size=8),
                               error_y=dict(type="data", symmetric=False, array=hi - share, arrayminus=share - lo,
                                            thickness=1, width=0),
                               customdata=np.c_[g["count"], lo, hi],
                               hovertemplate="%{x}: %{y:.1%} Up (95% CI %{customdata[1]:.0%}-%{customdata[2]:.0%}, "
                                             "n=%{customdata[0]})<extra></extra>"))
    fig.add_hline(0.5, line=dict(color=C.ink("faint"), width=1), annotation_text="50%",
                  annotation_font=dict(size=11, color=C.ink("muted")))
    split_shading(fig, xs_are_days=True)
    fig.update_yaxes(tickformat=".0%", title="Share of markets resolving Up")
    C.style(fig, height=320, legend=False)
    C.show(fig, "data_bal")
with c2:
    rows = []
    for name, idx in sp._asdict().items():
        if not len(idx):
            continue
        yy = df["y"].iloc[idx]
        mk = df["mkt_p_up"].iloc[idx].to_numpy(dtype=float)
        okm = np.isfinite(mk)
        rows.append({"part": name, "markets": len(idx), "from (UTC)": f"{t.iloc[idx[0]]:%b %d %H:%M}",
                     "to (UTC)": f"{t.iloc[idx[-1]]:%b %d %H:%M}",
                     "Up share": yy.mean(),
                     "favourite acc": float(np.mean((mk[okm] >= 0.5) == (yy.to_numpy()[okm] == 1)))})
    st.markdown("**Chronological split** (paper protocol, offset-specific)")
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config=C.pct_columns(["Up share", "favourite acc"]))
    st.caption("80% train (its last 10% = validation for early stopping), last 20% = test. A model that "
               "always says the majority class gets the test Up share right; the market favourite is the "
               "real bar.")
    wf = meta.get("walkforward_folds") or {}
    if wf and int(off) == config.PRIMARY_OFFSET:
        def _short(ts):
            try:
                return f"{pd.Timestamp(ts):%b %d %H:%M}"
            except (TypeError, ValueError):
                return ts
        wrows = [{"fold": int(k), "test from (UTC)": _short(v.get("test", {}).get("first_utc")),
                  "test to (UTC)": _short(v.get("test", {}).get("last_utc")), "test n": v.get("test", {}).get("n"),
                  "train n": v.get("train", {}).get("n"), "test Up share": v.get("test_up_rate")}
                 for k, v in sorted(wf.items(), key=lambda kv: int(kv[0]))]
        st.markdown("**Walk-forward folds** (expanding window, from meta.json)")
        st.dataframe(pd.DataFrame(wrows), hide_index=True, column_config=C.pct_columns(["test Up share"]))

# ---- TWAP source mix -----------------------------------------------------------------------------
st.subheader("Price-to-beat source")
src_col = "q_twap_open_src" if "q_twap_open_src" in df.columns else None
if src_col:
    mix = pd.crosstab(day, df[src_col].fillna("missing"), normalize="index")
    order = sorted(mix.columns, key=lambda c: (c != "stream", c))
    fig = go.Figure()
    for i, col in enumerate(order):
        fig.add_trace(go.Bar(x=mix.index, y=mix[col], name=col, marker=dict(color=s[i] if i < 3 else C.ink("neutral")),
                             hovertemplate="%{x}: %{y:.0%} " + col + "<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.25)
    fig.update_traces(marker_line_width=2, marker_line_color="rgba(0,0,0,0)")
    fig.update_yaxes(tickformat=".0%", title="Share of markets", range=[0, 1])
    C.style(fig, height=280)
    C.show(fig, "data_src")
    counts = df[src_col].value_counts()
    st.caption("Source of the Chainlink 60 s TWAP at the period start (the price to beat): 'stream' = recorded "
               "TWAP ticks (only from 2026-11-26 on), 'estimate' = the recorder's reconstruction from spot. "
               + ", ".join(f"{k}: {v:,}" for k, v in counts.items()) + ".")

# ---- feature distributions: train vs test --------------------------------------------------------
st.subheader("Feature shift: train vs test")
feat_cols = [c for c in df.columns if c.startswith("f_")]
used = pipeline.feature_columns(df, exclude=tuple(excl))
tr, te = df.iloc[np.r_[sp.train, sp.valid]], df.iloc[sp.test]
rows = []
for col in feat_cols:
    a = tr[col].to_numpy(dtype=float)
    b = te[col].to_numpy(dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    sd = a.std(ddof=1) if len(a) > 1 else np.nan
    smd = (b.mean() - a.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
    ks = sps.ks_2samp(a, b).statistic if len(a) and len(b) and (a.std() > 0 or b.std() > 0) else np.nan
    rows.append({"feature": col, "smd": smd, "ks": ks, "train_mean": a.mean() if len(a) else np.nan,
                 "test_mean": b.mean() if len(b) else np.nan, "used": col in used})
shift = pd.DataFrame(rows)
shift["abs_smd"] = shift["smd"].abs()
shift = shift.sort_values("abs_smd", ascending=False)
groups = F.feature_groups(int(off))
gmap = {c: g for g, cols in groups.items() for c in cols}
shift["group"] = shift["feature"].map(gmap)

c1, c2 = st.columns([2, 3])
with c1:
    top = shift.head(20).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["smd"], y=[f.removeprefix("f_") + ("" if u else " (excluded)") for f, u in zip(top["feature"], top["used"])],
        orientation="h", marker=dict(color=[s[0] if u else C.ink("faint") for u in top["used"]], cornerradius=4),
        customdata=np.c_[top["ks"]], hovertemplate="%{y}: SMD %{x:+.2f}, KS %{customdata[0]:.2f}<extra></extra>"))
    for xv in (-0.5, 0.5):
        fig.add_vline(xv, line=dict(color=C.ink("muted"), width=1, dash="dot"))
    fig.add_vline(0, line=dict(color=C.ink("faint"), width=1))
    fig.update_xaxes(title="SMD = (test − train) / sd(train)")
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
    C.style(fig, height=560, legend=False)
    C.show(fig, "data_shift")
    st.caption(f"Largest shifts first; dotted lines at ±0.5 sd. Grey = excluded from all models "
               f"({', '.join(excl)}): with ~a week of data the test weekdays never appear in training.")
with c2:
    opts = shift["feature"].tolist()
    default = next((f for f in opts if shift.set_index("feature").loc[f, "used"]), opts[0])
    feat = st.selectbox("Feature", opts, index=opts.index(default), key="data_feat",
                        format_func=lambda f: f"{f}  ({gmap.get(f, '')})")
    a, b = tr[feat].to_numpy(dtype=float), te[feat].to_numpy(dtype=float)
    lo_, hi_ = np.nanpercentile(np.r_[a, b], [0.5, 99.5])
    if not np.isfinite(lo_) or lo_ == hi_:
        lo_, hi_ = np.nanmin(np.r_[a, b]) - 0.5, np.nanmax(np.r_[a, b]) + 0.5
    size = (hi_ - lo_) / 40
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=a, name=f"train + valid (n={len(a)})", histnorm="probability density",
                               xbins=dict(start=lo_, end=hi_, size=size), marker=dict(color=C.ink("neutral")), opacity=0.6,
                               hovertemplate="%{x}: density %{y:.3g}<extra>train</extra>"))
    fig.add_trace(go.Histogram(x=b, name=f"test (n={len(b)})", histnorm="probability density",
                               xbins=dict(start=lo_, end=hi_, size=size), marker=dict(color=s[0]), opacity=0.7,
                               hovertemplate="%{x}: density %{y:.3g}<extra>test</extra>"))
    fig.update_layout(barmode="overlay", bargap=0.04)
    fig.update_xaxes(title=feat, range=[lo_, hi_])
    fig.update_yaxes(title="Density")
    C.style(fig, height=380)
    C.show(fig, "data_feat_hist")
    row = shift.set_index("feature").loc[feat]
    st.caption(f"SMD {row['smd']:+.2f}, KS {row['ks']:.2f}; central 99% of values shown. "
               + ("Excluded from the models." if not row["used"] else ""))
with st.expander("Shift table (all features)"):
    st.dataframe(shift[["feature", "group", "used", "smd", "ks", "train_mean", "test_mean"]], hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3g")
                                for c in ("smd", "ks", "train_mean", "test_mean")})

# ---- quality ---------------------------------------------------------------------------------------
with st.expander("Data-quality flags"):
    if "quality" in df.columns:
        q = df["quality"].fillna("").str.split(";").explode()
        q = q[q != ""].value_counts().rename("markets").reset_index().rename(columns={"index": "flag"})
        st.dataframe(q, hide_index=True)
    st.caption("q_ok is False for rows without a book, with observation gaps, stale BTC or a label "
               "mismatch; models keep every resolved market (the runner does not drop them).")
