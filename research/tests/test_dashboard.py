"""Streamlit AppTest smoke test of every dashboard page against results/quick.

Set ``POLYLAB_TEST_RESULTS`` to test another results folder (e.g. ``results/latest``).
Skipped when that folder's ``runs.parquet`` does not exist (run
``python -m polylab.experiments --quick`` first). Each page must render with zero
exceptions and zero ``st.error`` elements; a second pass changes a few widgets.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parents[1]
APP = RESEARCH / "polylab" / "dashboard" / "app.py"
QUICK = Path(os.environ.get("POLYLAB_TEST_RESULTS") or RESEARCH / "results" / "quick").absolute()
OK_NAMES = {"quick", "latest", QUICK.name, QUICK.resolve().name}
PAGES = ["overview", "replication", "feature_selection", "model_explorer", "backtest", "decision_time", "data"]

pytestmark = pytest.mark.skipif(not (QUICK / "runs.parquet").exists(),
                                reason=f"{QUICK}/runs.parquet missing (run the quick experiment first)")

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture(autouse=True)
def _results_env(monkeypatch):
    monkeypatch.setenv("POLYLAB_DASH_RESULTS", str(QUICK))
    monkeypatch.syspath_prepend(str(RESEARCH))


def _open(page: str):
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    if page != "overview":
        at.switch_page(f"views/{page}.py").run()
    return at


def _assert_clean(at, page: str) -> None:
    exc = [e.value for e in at.exception]
    assert not exc, f"{page}: exceptions {exc}"
    errs = [e.value for e in at.error]
    assert not errs, f"{page}: st.error {errs}"


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _open(page)
    _assert_clean(at, page)
    assert at.title, f"{page}: no title rendered"
    # the sidebar picked the quick results (AppTest drops the entrypoint's sidebar elements
    # after switch_page, so check the session state the selector writes)
    assert Path(at.session_state["results_dir"]).name in OK_NAMES
    if page == "overview":
        sel = [s for s in at.sidebar.selectbox if s.label == "Results run"]
        assert sel and Path(sel[0].value).name in OK_NAMES


def test_overview_verdict_and_leaderboard():
    at = _open("overview")
    text = " ".join(m.value for m in at.markdown)
    assert "market" in text.lower()
    labels = [m.label for m in at.metric]
    assert "Market price (follow the favourite)" in labels
    # the optimistic and the mean aggregation must render too
    for how in ("best", "mean"):
        at.button_group(key="ov_how").set_value(how).run()
        _assert_clean(at, f"overview({how})")
    # another protocol (walk-forward has folds and pooled rows)
    for p in list(at.selectbox(key="ov_prot").options):
        at.selectbox(key="ov_prot").set_value(p).run()
        _assert_clean(at, f"overview(protocol {p})")


def test_backtest_interactions():
    at = _open("backtest")
    _assert_clean(at, "backtest")
    at.button_group(key="bt_preset").set_value("paper").run()
    _assert_clean(at, "backtest(paper preset)")
    assert at.selectbox(key="bt_fee").value == "none" and at.number_input(key="bt_tax").value == 30.0
    at.selectbox(key="bt_strat").set_value("price_protection").run()
    _assert_clean(at, "backtest(price_protection)")
    at.selectbox(key="bt_pos").set_value("long").run()
    at.selectbox(key="bt_sizing").set_value("fraction").run()
    at.toggle(key="bt_edge_on").set_value(True).run()
    at.slider(key="bt_theta").set_value(0.55).run()
    _assert_clean(at, "backtest(widgets)")
    assert at.dataframe, "backtest: no tables"


def test_model_explorer_other_model():
    at = _open("model_explorer")
    sb = at.selectbox(key="mx_model")
    others = [o for o in sb.options if o != sb.value]
    if others:
        sb.set_value(others[0]).run()
    _assert_clean(at, "model_explorer(other)")


def test_data_page_other_offset():
    at = _open("data")
    at.selectbox(key="data_off").set_value(120).run()
    _assert_clean(at, "data(offset 120)")


def test_missing_results_dir(tmp_path, monkeypatch):
    """An empty results folder shows guidance instead of crashing."""
    empty = tmp_path / "empty_run"
    empty.mkdir()
    (empty / "log.txt").write_text("starting\n")
    monkeypatch.setenv("POLYLAB_DASH_RESULTS", str(empty))
    for page in PAGES:
        at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=180)
        at.run()
        # select the empty run in the sidebar
        sel = [s for s in at.sidebar.selectbox if s.label == "Results run"][0]
        sel.set_value(str(empty)).run()
        if page != "overview":
            at.switch_page(f"views/{page}.py").run()
        assert not at.exception, f"{page} (empty results): {[e.value for e in at.exception]}"
