"""polylab dashboard entry point (Streamlit multi-page app via st.navigation).

Launch with ``./research/dashboard.sh --port 8501 [--bind 0.0.0.0] [--results DIR]``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_RESEARCH = Path(__file__).resolve().parents[2]
if str(_RESEARCH) not in sys.path:
    sys.path.insert(0, str(_RESEARCH))

import streamlit as st  # noqa: E402

from polylab.dashboard import common  # noqa: E402

st.set_page_config(page_title="polylab", page_icon=":material/insights:", layout="wide",
                   initial_sidebar_state="expanded")

_PAGES = Path(__file__).resolve().parent / "views"  # not "pages/": that name triggers Streamlit's legacy auto-pages
pages = {
    "Results": [
        st.Page(_PAGES / "overview.py", title="Overview", icon=":material/fact_check:", default=True),
        st.Page(_PAGES / "replication.py", title="Paper replication", icon=":material/menu_book:"),
        st.Page(_PAGES / "feature_selection.py", title="Feature selection", icon=":material/filter_alt:"),
        st.Page(_PAGES / "model_explorer.py", title="Model explorer", icon=":material/query_stats:"),
    ],
    "Trading and timing": [
        st.Page(_PAGES / "backtest.py", title="Backtest", icon=":material/account_balance_wallet:"),
        st.Page(_PAGES / "decision_time.py", title="Decision time", icon=":material/schedule:"),
    ],
    "Inputs": [
        st.Page(_PAGES / "data.py", title="Data", icon=":material/database:"),
    ],
}

# ---- sidebar: results run selector ---------------------------------------------------
with st.sidebar:
    cands = common.discover_results()
    if cands:
        default = common.default_results(cands)
        labels = {str(p): common.label_results(p) for p in cands}
        keys = list(labels)
        cur = st.session_state.get("results_dir")
        if cur not in labels:
            cur = str(default) if default is not None else keys[0]
        choice = st.selectbox("Results run", keys, index=keys.index(cur), format_func=labels.get,
                              help=f"Any folder under {common.results_root()}")
        st.session_state["results_dir"] = choice
        d = Path(choice)
        meta = common.load_meta(d)
        runs = common.load_runs(d)
        n_ok = int(runs["ok"].sum()) if len(runs) else 0
        n_err = int(len(runs) - n_ok)
        created = meta.get("created", "")
        st.caption(
            f"{n_ok} runs" + (f", {n_err} failed" if n_err else "")
            + (f"  \ncreated {str(created)[:16].replace('T', ' ')} UTC" if created else "")
            + (f"  \ncommit `{str(meta.get('git_commit', ''))[:7]}`" if meta.get("git_commit") else "")
        )
        if not (d / "stats.json").exists() and n_ok:
            st.caption("stats.json not written yet: run in progress or partial; "
                       "significance is recomputed from predictions.")
    else:
        st.session_state["results_dir"] = None
        st.info(f"No results under {common.results_root()} yet.")
    st.caption("Every accuracy is shown with its 95% CI. With ~440 test markets the CI is "
               "about ±4.7 pp, so differences smaller than that are noise.")

nav = st.navigation(pages)
nav.run()
