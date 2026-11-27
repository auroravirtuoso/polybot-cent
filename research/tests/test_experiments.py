"""Tests for polylab.experiments (SPEC sections 8 and 9).

Unit tests check the fold layout, the search candidates and the planned grid. The end-to-end
test runs ``--protocol all --quick`` on a small slice of the real cached data (last 360
markets, a handful of models, 2 workers) into a temporary results directory, checks the
results schema, then re-runs it to check that nothing is recomputed (resume) and that an
injected model failure is recorded instead of stopping the run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polylab import config, experiments as E, features

_real = pytest.mark.skipif(not features.dataset_path(0).exists(), reason="dataset cache not built")


def test_fold_split_layout() -> None:
    n = 2180
    sp0 = E.fold_split(n, 0)
    assert [len(p) for p in sp0] == [1570, 174, 436]
    tests = []
    for k in range(1, 6):
        sp = E.fold_split(n, k)
        assert len(sp.train) + len(sp.valid) == sp.test[0]           # expanding window up to the block
        assert sp.train[-1] < sp.valid[0] < sp.test[0]
        np.testing.assert_array_equal(sp.test, np.arange(sp.test[0], sp.test[-1] + 1))
        assert len(sp.valid) == round(config.VALID_FRAC_OF_TRAIN * sp.test[0])
        tests.append(sp.test)
    allt = np.concatenate(tests)
    np.testing.assert_array_equal(allt, np.arange(n - n // 2, n))       # last 50%, disjoint, ordered
    with pytest.raises(ValueError):
        E.fold_split(n, 6)


def test_candidates_deterministic_and_tuple_safe() -> None:
    a = E.candidates("malstm_fcn", "all", 6)
    b = E.candidates("malstm_fcn", "all", 6)
    assert a == b and a[0] == {} and len(a) == 6
    assert all(isinstance(c["filters"], tuple) for c in a[1:])          # tuples sampled by index
    assert len({json.dumps(c, sort_keys=True) for c in a}) == len(a)     # no duplicates
    assert E.candidates("market", "all", 6) == [{}]                      # no search space
    assert E.candidates("cnn_lstm", "boruta", 6) != E.candidates("cnn_lstm", "ga", 6)


def test_apply_caps() -> None:
    S = E.Settings(run_id="x", results_dir="/tmp", protocols=["paper"])
    assert E.apply_caps("cnn_lstm", {"max_epochs": 150}, S, search=True)["max_epochs"] == 100
    assert E.apply_caps("cnn_lstm", {"max_epochs": 150}, S, search=False)["max_epochs"] == 150
    S.max_epochs, S.patience = 5, 3
    p = E.apply_caps("bnn", {}, S, search=False)
    assert p["max_epochs"] == 5 and p["patience"] == 3
    assert E.apply_caps("logreg", {"C": 1.0}, S, search=True) == {"C": 1.0}


def test_full_plan_matches_protocol(tmp_path: Path) -> None:
    out = E.main(["--dry-run", "--run-id", "plan", "--results-dir", str(tmp_path), "--no-latest"])
    jobs = out["jobs"]
    fits = [j for j in jobs.values() if j.kind == "fit"]
    keys = [j.key for j in fits] + [c["key"] for j in fits for c in j.spec["copies"]]
    assert len(keys) == len(set(keys))
    by = Counter((j.spec["study"]) for j in fits)
    # seed study: 3 stochastic paper DL models x 5 datasets x 11 seeds + arima once per dataset
    assert by["seed"] == 3 * 5 * 11 + 5
    # window study: 4 extra windows per DL model and dataset (W=7 is a copy of seed 0)
    assert by["window"] == 3 * 5 * 4
    assert by["fs_lit"] == 8 * (1 + 3 + 3)
    copies = Counter(c["study"] for j in fits for c in j.spec["copies"])
    assert copies["seed"] == 5 * 10 and copies["window"] == 3 * 5 + 5 * 5
    # every selection used for the chronological split is fitted once per (offset, fold, method)
    sels = [j for j in jobs.values() if j.kind == "sel"]
    assert len(sels) == len({(j.spec["offset"], j.spec["fold"], j.spec["fs"]) for j in sels})
    # search: lit models only on 'all'; paper models per dataset
    grps = {j.key for j in jobs.values() if j.kind == "group"}
    assert "grp|logreg|all" in grps and "grp|logreg|boruta" not in grps
    assert {f"grp|cnn_lstm|{d}" for d in config.PAPER_DATASETS} <= grps
    # DL max_epochs capped during the search
    for j in jobs.values():
        if j.kind == "cand" and "max_epochs" in j.spec["params"]:
            assert j.spec["params"]["max_epochs"] <= E.SEARCH_EPOCH_CAP


def test_walkforward_configs_ranking() -> None:
    rows = []
    for m, accs in {"a": [0.6, 0.5], "b": [0.55, 0.56], "market": [0.9]}.items():
        for s, acc in enumerate(accs):
            rows.append({"run_key": f"{m}{s}", "protocol": "paper", "study": "lit", "window": 7,
                         "family": "baseline" if m == "market" else "lit_ml", "model": m, "fs": "all",
                         "seed": s, "accuracy": acc, "error": None, "copied_from": None})
    runs = E.normalize_runs(pd.DataFrame(rows))
    assert E.walkforward_configs(runs, 5) == [("b", "all"), ("a", "all")]


@_real
def test_quick_end_to_end_resume_and_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLYLAB_FAIL_MODELS", "majority")
    argv = ["--protocol", "all", "--quick", "--run-id", "t", "--results-dir", str(tmp_path),
            "--jobs", "2", "--slice", "360", "--models", "logreg,lightgbm,cnn_lstm,arima,market,coin,majority,macd",
            "--fs", "all,univariate,corr_filter,pca", "--offsets", "0,60", "--max-epochs", "2",
            "--seeds", "0,1", "--windows", "3,7", "--wf-top", "2"]
    summary = E.main(argv)
    run = tmp_path / "t"
    for f in ("meta.json", "runs.parquet", "predictions.parquet", "features.parquet", "stats.json", "log.txt"):
        assert (run / f).exists(), f
    runs = pd.read_parquet(run / "runs.parquet")
    for c in E.RUN_COLUMNS:
        assert c in runs.columns, c
    assert runs["run_key"].is_unique
    assert set(runs["study"]) >= {"search", "seed", "window", "lit", "baseline", "fs_lit", "offset", "walkforward"}
    # the injected failure is recorded, not fatal
    bad = runs[runs["model"] == "majority"]
    assert len(bad) and bad["error"].str.contains("injected failure").all()
    good = runs[runs["error"].isna()]
    assert summary["n_errors"] == len(bad) == runs["error"].notna().sum()
    assert good["accuracy"].between(0, 1).all() and (good["acc_ci_lo"] <= good["acc_ci_hi"]).all()
    assert good["pred_up_rate"].between(0, 1).all() and good["train_acc"].notna().all()
    # arima: one fit per dataset, every seed/window row a copy of it
    ar = good[(good["model"] == "arima") & good["study"].isin(["seed", "window"])]
    assert ar["copied_from"].notna().sum() == len(ar) - ar["copied_from"].isna().sum() > 0
    assert ar.groupby("fs")["accuracy"].nunique().max() == 1
    # models without early stopping train on train + valid
    lr = good[(good["model"] == "logreg") & (good["study"] == "lit")].iloc[0]
    cn = good[(good["model"] == "cnn_lstm") & (good["study"] == "seed")].iloc[0]
    assert not lr["uses_valid"] and lr["n_valid"] == 0 and cn["uses_valid"] and cn["n_valid"] > 0
    assert lr["n_train"] == cn["n_train"] + cn["n_valid"]
    # predictions: SPEC columns, one row per test market of every successful non-derived run
    preds = pd.read_parquet(run / "predictions.parquet")
    assert list(preds.columns) == E.PRED_COLUMNS
    fitted = good[(good["study"] != "search") & good["derived"].isna()]
    assert set(preds["run_key"]) == set(fitted["run_key"])
    cnt = preds.groupby("run_key").size()
    assert (cnt.reindex(fitted["run_key"]).to_numpy() == fitted["n_test"].to_numpy()).all()
    assert preds["p_up"].between(0, 1).all()
    # walk-forward: 5 folds per config + pooled rows
    wf = good[good["protocol"] == "walkforward"]
    assert set(wf["fold"]) == {-1, 1, 2, 3, 4, 5}
    pooled = wf[wf["fold"] == -1]
    assert (pooled["n_test"] == 180).all()                 # last 50% of 360 markets
    # features: per (fs, offset, fold) selection, no day-of-week features anywhere
    feats = pd.read_parquet(run / "features.parquet")
    assert list(feats.columns) == E.FEATURE_COLUMNS
    assert not feats["feature"].str.startswith("f_cal_dow").any()
    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "complete" and meta["excluded_features"]["names"] == ["f_cal_dow_sin", "f_cal_dow_cos"]
    for k in ("run_id", "created", "git_commit", "datasets", "splits", "class_balance", "config", "versions",
              "selection_counts", "timings", "search"):
        assert k in meta, k
    st = json.loads((run / "stats.json").read_text())
    for k in ("table2", "table3", "table4", "per_run", "verdict", "walkforward"):
        assert k in st, k
    assert {r["label"] for r in st["table2"]} >= {"AllData + CNN–LSTM", "Univariate + ARIMA"}
    assert len(st["per_run"]) == len(fitted[fitted["copied_from"].isna()])
    # latest symlink: missing before -> points at this (complete) quick run
    assert (tmp_path / "latest").resolve() == run.resolve()

    # resume: nothing but the failed runs is resubmitted; a fixed failure is replaced
    monkeypatch.delenv("POLYLAB_FAIL_MODELS")
    again = E.main(argv)
    n_bad_jobs = len(bad[bad["copied_from"].isna()])
    assert again["n_submitted_this_session"] == n_bad_jobs
    assert again["n_errors"] == 0
    runs2 = pd.read_parquet(run / "runs.parquet")
    assert len(runs2) == len(runs) + 1                      # + the pooled walk-forward row of majority
    assert runs2.set_index("run_key").loc[bad["run_key"], "error"].isna().all()
    same = runs.set_index("run_key").loc[good["run_key"], "accuracy"]
    np.testing.assert_allclose(runs2.set_index("run_key").loc[same.index, "accuracy"], same)
    assert not list((run / "parts").glob("*.parquet"))      # parts consolidated


def test_walkforward_tunes_per_fold_and_untouched_folds() -> None:
    S = E.Settings(run_id="x", results_dir="/tmp", protocols=["walkforward"])
    P = E.Planner(S)
    P.plan_walkforward([("logreg", "all")])
    fits = [j for j in P.jobs.values() if j.kind == "fit" and j.spec["model"] == "logreg"]
    assert len(fits) == S.wf_folds
    for j in fits:
        f = j.spec["fold"]
        assert j.spec["group"] == f"grp|logreg|all|f{f}"            # own search per fold
        cands = [P.jobs[k] for k in P.jobs[j.spec["group"]].deps]
        assert cands and all(c.spec["fold"] == f and c.spec["protocol"] == "walkforward" for c in cands)
        assert all(E.sel_key(0, f, "all") in c.deps for c in cands)
    assert not any(k.startswith("grp|") and k.count("|") == 2 for k in P.jobs)   # no fold-0 search
    # folds whose test block precedes the paper test set (n=2180: blocks of 218 from row 1090; test from 1744)
    assert E.untouched_folds(2180, S) == [1, 2, 3]
