"""Shared helpers of the polylab dashboard: results discovery and cached loading, colours,
Plotly styling, run filters/pickers, market baseline and significance (verdict) tables.

Everything here tolerates partial results (a run still in progress): missing files give
empty frames, missing columns are added as NaN, and pages show what exists.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from polylab import config

# --------------------------------------------------------------------------------------
# Results discovery
# --------------------------------------------------------------------------------------

RUN_COLUMNS = ["run_key", "protocol", "study", "model", "family", "fs", "n_features", "window",
               "seed", "offset_s", "fold", "accuracy", "precision", "recall", "f1", "auc", "mcc",
               "brier", "logloss", "n_test", "acc_ci_lo", "acc_ci_hi", "train_acc",
               "pred_up_rate", "fit_seconds", "params", "error"]
PRED_COLUMNS = ["run_key", "market_id", "t0_ms", "offset_s", "y", "p_up", "mkt_p_up", "up_bid", "up_ask"]

FAMILIES = ["paper", "lit_dl", "lit_ml", "baseline"]
FAMILY_LABELS = {"paper": "Paper DL + ARIMA", "lit_dl": "Literature DL", "lit_ml": "Literature ML",
                 "baseline": "Baselines"}
PAPER_MODELS = ["cnn_lstm", "lstnet", "tcn", "arima"]
PAPER_DATASETS = list(config.PAPER_DATASETS)
COLLAPSE_LO, COLLAPSE_HI = 0.10, 0.90     # pred_up_rate outside -> near-constant classifier


def _cli_results() -> str | None:
    """``--results PATH`` passed after ``--`` by dashboard.sh, or $POLYLAB_DASH_RESULTS."""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--results" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--results="):
            return a.split("=", 1)[1]
    return os.environ.get("POLYLAB_DASH_RESULTS") or None


def results_root() -> Path:
    return Path(config.RESULTS_DIR)


def discover_results() -> list[Path]:
    """Result dirs under research/results (any dir with a results file), newest first.

    A ``latest`` symlink is listed first under its own name. The CLI ``--results`` dir is
    added even when it lives elsewhere.
    """
    out: list[Path] = []
    root = results_root()
    if root.is_dir():
        for p in root.iterdir():
            if p.is_dir() and any((p / f).exists() for f in ("runs.parquet", "meta.json", "log.txt")):
                out.append(p)
    cli = _cli_results()
    if cli:
        cp = Path(cli).expanduser()
        if not cp.is_absolute():
            cp = (Path.cwd() / cp)
        if cp.is_dir() and not any(os.path.abspath(p) == os.path.abspath(cp) for p in out):
            out.append(cp)

    def key(p: Path) -> tuple[int, float]:
        f = p / "runs.parquet"
        mt = f.stat().st_mtime if f.exists() else p.stat().st_mtime
        return (0 if p.name == "latest" else 1, -mt)

    return sorted(out, key=key)


def default_results(cands: list[Path]) -> Path | None:
    cli = _cli_results()
    if cli:
        cp = Path(cli).expanduser()
        cp = cp if cp.is_absolute() else Path.cwd() / cp
        for c in cands:
            if os.path.abspath(c) == os.path.abspath(cp):
                return c
    with_runs = [c for c in cands if (c / "runs.parquet").exists()]
    return (with_runs or cands or [None])[0]


def label_results(p: Path) -> str:
    f = p / "runs.parquet"
    if p.is_symlink():
        tgt = os.readlink(p)
        return f"{p.name} -> {Path(tgt).name}"
    status = "" if f.exists() else " (no runs yet)"
    return f"{p.name}{status}"


def current_dir() -> Path | None:
    d = st.session_state.get("results_dir")
    return Path(d) if d else None


# --------------------------------------------------------------------------------------
# Cached loading (keyed on file mtimes so a growing run refreshes itself)
# --------------------------------------------------------------------------------------

def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return -1.0


@st.cache_data(show_spinner=False, max_entries=16)
def _read_parquet(path: str, mtime: float, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    if mtime < 0:
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=list(columns) if columns else None)
    except Exception:            # partially written file while the runner flushes
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=32)
def _read_json(path: str, mtime: float) -> dict[str, Any]:
    if mtime < 0:
        return {}
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _sources(d: Path, final: str, part_glob: str) -> tuple[tuple[str, float], ...]:
    """The consolidated file plus the runner's incremental parts (written until it finishes)."""
    files = [d / final] if (d / final).exists() else []
    parts = d / "parts"
    if parts.is_dir():
        files += sorted(parts.glob(part_glob))
    return tuple((str(f), _mtime(f)) for f in files)


@st.cache_data(show_spinner=False, max_entries=8)
def _read_many(sources: tuple[tuple[str, float], ...], key_cols: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for path, mt in sources:
        if mt < 0:
            continue
        try:
            frames.append(pd.read_parquet(path))
        except Exception:        # a part being replaced right now
            continue
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if len(frames) > 1 and all(c in df.columns for c in key_cols):
        df = df.drop_duplicates(list(key_cols), keep="last").reset_index(drop=True)
    return df


def is_partial(d: Path | None) -> bool:
    """True while the runner still has unconsolidated parts (run in progress or interrupted)."""
    return bool(d is not None and (d / "parts").is_dir() and any((d / "parts").glob("runs-*.parquet")))


@st.cache_data(show_spinner=False, max_entries=8)
def _normalized_runs(sources: tuple[tuple[str, float], ...]) -> pd.DataFrame:
    df = _read_many(sources, ("run_key",)).copy()
    for c in RUN_COLUMNS + ["copied_from", "derived", "p_binom", "p_mcnemar", "p_binom_holm", "p_mcnemar_holm",
                            "p_brier_dm", "p_brier_dm_holm", "mkt_acc", "acc_minus_mkt", "brier_mkt",
                            "brier_minus_mkt", "valid_acc"]:
        if c not in df.columns:
            df[c] = np.nan
    if len(df):
        for c in ("window", "seed", "offset_s", "fold", "n_features", "n_test"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        for c in ("accuracy", "precision", "recall", "f1", "auc", "mcc", "brier", "logloss", "acc_ci_lo",
                  "acc_ci_hi", "train_acc", "pred_up_rate", "fit_seconds", "p_binom", "p_mcnemar",
                  "p_binom_holm", "p_mcnemar_holm", "p_brier_dm", "p_brier_dm_holm", "mkt_acc",
                  "acc_minus_mkt", "brier_mkt", "brier_minus_mkt", "valid_acc"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        df["offset_s"] = df["offset_s"].fillna(0).astype(int)
        df["fold"] = df["fold"].fillna(0).astype(int)
        for c in ("fs", "family", "model", "protocol", "study"):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
        df["fs"] = df["fs"].fillna("none").astype(str)
        df["family"] = df["family"].fillna("other").astype(str)
        df["model"] = df["model"].fillna("?").astype(str)
        df["protocol"] = df["protocol"].fillna("?").astype(str)
        df["study"] = df["study"].fillna("?").astype(str)
        err = df["error"].astype(object)
        df["ok"] = (err.isna() | err.astype(str).isin(["", "None", "nan"])) & df["accuracy"].notna()
    else:
        df["ok"] = pd.Series(dtype=bool)
    return df


def load_runs(d: Path | None) -> pd.DataFrame:
    """runs.parquet (+ unconsolidated parts) with every schema column present; errors kept."""
    if d is None:
        out = pd.DataFrame(columns=RUN_COLUMNS)
        out["ok"] = pd.Series(dtype=bool)
        return out
    return _normalized_runs(_sources(d, "runs.parquet", "runs-*.parquet"))


def ok_runs(d: Path | None) -> pd.DataFrame:
    r = load_runs(d)
    return r[r["ok"]] if len(r) else r


def _pred_sources(d: Path) -> tuple[tuple[str, float], ...]:
    return _sources(d, "predictions.parquet", "preds-*.parquet")


def load_predictions(d: Path | None, run_keys: Iterable[str] | None = None) -> pd.DataFrame:
    if d is None:
        return pd.DataFrame(columns=PRED_COLUMNS)
    df = _read_many(_pred_sources(d), ("run_key", "market_id"))
    if not len(df):
        return pd.DataFrame(columns=PRED_COLUMNS)
    if run_keys is not None:
        df = df[df["run_key"].isin(set(run_keys))]
    return df


@st.cache_data(show_spinner=False, max_entries=8)
def _pred_index(sources: tuple[tuple[str, float], ...]) -> dict[str, np.ndarray]:
    """run_key -> row positions (fast per-run slicing of a large predictions file)."""
    df = _read_many(sources, ("run_key", "market_id"))
    if not len(df):
        return {}
    return {k: v for k, v in df.groupby("run_key", sort=False).indices.items()}


def keys_with_predictions(d: Path | None) -> set[str]:
    """run_keys that have rows in predictions (search candidates and pooled walk-forward rows do not)."""
    if d is None:
        return set()
    return set(_pred_index(_pred_sources(d)))


def with_predictions(runs: pd.DataFrame, d: Path | None) -> pd.DataFrame:
    """Only the runs a per-run view can show; unchanged when no predictions exist at all."""
    keys = keys_with_predictions(d)
    if not keys or not len(runs):
        return runs
    m = runs["run_key"].isin(keys)
    return runs[m] if m.any() else runs


def run_predictions(d: Path | None, run_key: str) -> pd.DataFrame:
    if d is None:
        return pd.DataFrame(columns=PRED_COLUMNS)
    src = _pred_sources(d)
    idx = _pred_index(src).get(run_key)
    if idx is None:
        return pd.DataFrame(columns=PRED_COLUMNS)
    return _read_many(src, ("run_key", "market_id")).iloc[idx].sort_values("t0_ms", kind="mergesort")


def load_features(d: Path | None) -> pd.DataFrame:
    """features.parquet, or the runner's per-selection files in prep/ while it is running."""
    if d is None:
        return pd.DataFrame(columns=["fs", "offset_s", "fold", "feature", "selected", "score"])
    f = d / "features.parquet"
    if f.exists():
        df = _read_parquet(str(f), _mtime(f))
        if len(df):
            return df
    prep = d / "prep"
    src = tuple((str(x), _mtime(x)) for x in sorted(prep.glob("*.features.parquet"))) if prep.is_dir() else ()
    return _read_many(src, ("fs", "offset_s", "fold", "feature"))


def load_meta(d: Path | None) -> dict[str, Any]:
    if d is None:
        return {}
    f = d / "meta.json"
    return _read_json(str(f), _mtime(f))


def load_stats(d: Path | None) -> dict[str, Any]:
    if d is None:
        return {}
    f = d / "stats.json"
    return _read_json(str(f), _mtime(f))


def read_log_tail(d: Path | None, n: int = 40) -> str:
    if d is None:
        return ""
    f = d / "log.txt"
    try:
        with f.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 20000))
            return "\n".join(fh.read().decode("utf-8", "replace").splitlines()[-n:])
    except OSError:
        return ""


@st.cache_data(show_spinner=False, max_entries=8)
def _dataset(offset: int, mtime: float) -> pd.DataFrame:
    from polylab import pipeline
    return pipeline.load_dataset(offset)


def load_dataset(offset: int) -> pd.DataFrame:
    f = Path(config.CACHE_DIR) / f"dataset_off{int(offset)}.parquet"
    if not f.exists():
        return pd.DataFrame()
    return _dataset(int(offset), _mtime(f))


@st.cache_resource(show_spinner=False, max_entries=2)
def _path_arrays(path: str, mtime: float):
    from polylab import backtest
    return backtest.PathArrays.from_frame(pd.read_parquet(path))


def load_path_arrays():
    f = Path(config.CACHE_DIR) / "paths.parquet"
    if not f.exists():
        return None
    return _path_arrays(str(f), _mtime(f))


@st.cache_data(show_spinner=False, max_entries=2)
def _meta_markets(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_market_meta() -> pd.DataFrame:
    f = Path(config.CACHE_DIR) / "meta.parquet"
    if not f.exists():
        return pd.DataFrame()
    return _meta_markets(str(f), _mtime(f))


# --------------------------------------------------------------------------------------
# Colours (validated with the dataviz palette validator, light on #ffffff and dark on
# Streamlit's dark #171614: all checks pass; light slots 2-5 are < 3:1 contrast, so every
# chart has direct labels or a table view next to it)
# --------------------------------------------------------------------------------------

_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
_INK = {"light": {"muted": "#666666", "faint": "#9a9a9a", "grid": "#e7e7e7", "neutral": "#8c8c8c",
                  "seq": ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
                  "crit": "#dc3c3d", "good": "#006c10"},
        "dark": {"muted": "#9c9c9c", "faint": "#6f6f6f", "grid": "#303030", "neutral": "#8c8c8c",
                 "seq": ["#1a2230", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
                 "crit": "#eb6263", "good": "#53c556"}}


def theme() -> str:
    try:
        t = st.context.theme.type
        return "dark" if t == "dark" else "light"
    except Exception:
        return "light"


def slots() -> list[str]:
    return _DARK if theme() == "dark" else _LIGHT


def ink(role: str):
    return _INK[theme()][role]


def family_color(fam: str) -> str:
    s = slots()
    return {"paper": s[0], "lit_dl": s[1], "lit_ml": s[2], "baseline": s[3]}.get(fam, ink("neutral"))


def model_color(model: str) -> str:
    s = slots()
    if model in PAPER_MODELS:
        return s[PAPER_MODELS.index(model)]
    return ink("neutral")


def fs_color(fs: str) -> str:
    s = slots()
    if fs in PAPER_DATASETS:
        return s[PAPER_DATASETS.index(fs)]
    return ink("neutral")


def seq_scale() -> list[list]:
    cols = ink("seq")
    return [[i / (len(cols) - 1), c] for i, c in enumerate(cols)]


# --------------------------------------------------------------------------------------
# Plotly styling
# --------------------------------------------------------------------------------------

def style(fig: go.Figure, height: int = 360, legend: bool = True, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height + (34 if title else 0), margin=dict(l=8, r=8, t=(64 if legend else 40) if title else 12, b=8),
        title=dict(text=title, font=dict(size=14), x=0, xanchor="left", xref="paper", y=1, yref="container",
                   yanchor="top", pad=dict(t=8)) if title else None,
        hovermode="closest", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        font=dict(size=12),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, zeroline=False, linewidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1, zeroline=False, linewidth=1)
    return fig


def ref_lines(fig: go.Figure, market: float | None, axis: str = "y", coin: bool = True,
              row: int | None = None, col: int | None = None, labels: bool = True) -> go.Figure:
    """Reference lines at 50% (coin flip) and the market baseline accuracy."""
    kw: dict[str, Any] = {}
    if row is not None:
        kw = dict(row=row, col=col)
    add = fig.add_hline if axis == "y" else fig.add_vline
    font = dict(size=11, color=ink("muted"))
    if coin:
        ann = dict(annotation_text="coin 50%", annotation_font=font,
                   annotation_position="top left" if axis == "y" else "bottom right") if labels else {}
        add(0.5, line=dict(color=ink("faint"), width=1), **ann, **kw)
    if market is not None and np.isfinite(market):
        ann = dict(annotation_text=f"market {market:.1%}", annotation_font=font,
                   annotation_position="bottom left" if axis == "y" else "top right") if labels else {}
        add(market, line=dict(color=ink("muted"), width=1.5, dash="dash"), **ann, **kw)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", theme="streamlit", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------

def pct(x: float | None, d: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{100 * x:.{d}f}%"


def ci(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return "CI n/a"
    return f"95% CI {100 * lo:.1f}-{100 * hi:.1f}%"


def acc_ci(acc: float, lo: float, hi: float) -> str:
    return f"{pct(acc)} [{pct(lo)}, {pct(hi)}]"


def config_label(row: pd.Series | dict, with_seed: bool = False) -> str:
    fs = row.get("fs", "")
    s = f"{row.get('model')} ({fs})" if fs and fs not in ("none", "nan") else f"{row.get('model')}"
    if with_seed:
        bits = []
        if pd.notna(row.get("seed")):
            bits.append(f"seed {int(row['seed'])}")
        if pd.notna(row.get("window")):
            bits.append(f"W {int(row['window'])}")
        if int(row.get("offset_s", 0) or 0):
            bits.append(f"+{int(row['offset_s'])}s")
        if int(row.get("fold", 0) or 0):
            bits.append(f"fold {int(row['fold'])}")
        if bits:
            s += ", " + ", ".join(bits)
    return s


ACC_COLUMN = st.column_config.NumberColumn(format="percent")


def pct_columns(cols: Iterable[str]) -> dict[str, Any]:
    return {c: st.column_config.NumberColumn(c, format="percent") for c in cols}


# --------------------------------------------------------------------------------------
# Empty / partial states
# --------------------------------------------------------------------------------------

def require_runs(runs: pd.DataFrame, what: str = "this page") -> bool:
    d = current_dir()
    if d is None:
        st.info("No results found. Run the experiments first: "
                "`cd research && .venv/bin/python -m polylab.experiments --protocol all`, "
                "then pick the results folder in the sidebar.")
        return False
    if not len(runs):
        st.info(f"`{d.name}` has no finished runs yet, so {what} has nothing to show. "
                "If the runner is still going, this page fills in as runs.parquet grows "
                "(reload the page).")
        tail = read_log_tail(d, 15)
        if tail:
            with st.expander("Runner log (last lines)"):
                st.code(tail, language=None)
        return False
    return True


# --------------------------------------------------------------------------------------
# Market baseline, collapsed models, significance
# --------------------------------------------------------------------------------------

def market_baseline(runs: pd.DataFrame, offset: int = 0, fold: int = 0,
                    protocol: str | None = None) -> dict[str, float]:
    """Accuracy (+ CI, Brier) of following the market favourite on the same test set."""
    r = runs[(runs["model"] == "market") & (runs["offset_s"] == offset) & (runs["fold"] == fold)]
    if protocol is not None and (r["protocol"] == protocol).any():
        r = r[r["protocol"] == protocol]
    if len(r):
        row = r.iloc[0]
        return {"accuracy": float(row["accuracy"]), "lo": float(row["acc_ci_lo"]),
                "hi": float(row["acc_ci_hi"]), "brier": float(row["brier"]), "auc": float(row["auc"]),
                "n": float(row["n_test"]), "run_key": row["run_key"]}
    # fall back: any run's predictions at this offset/fold carry mkt_p_up
    d = current_dir()
    cand = runs[(runs["offset_s"] == offset) & (runs["fold"] == fold)]
    if d is None or not len(cand):
        return {"accuracy": float("nan"), "lo": float("nan"), "hi": float("nan"), "brier": float("nan"),
                "auc": float("nan"), "n": float("nan"), "run_key": None}
    p = run_predictions(d, cand.iloc[0]["run_key"])
    return market_from_preds(p)


def market_from_preds(p: pd.DataFrame) -> dict[str, float]:
    from polylab import metrics
    m = p["mkt_p_up"].to_numpy(dtype=float)
    y = p["y"].to_numpy(dtype=float)
    met = metrics.classification_metrics(y, m)
    ok = np.isfinite(m)
    lo, hi = metrics.block_bootstrap_ci(y[ok], (m[ok] >= 0.5).astype(int), n=500) if ok.sum() > 10 else (np.nan, np.nan)
    return {"accuracy": met["accuracy"], "lo": lo, "hi": hi, "brier": met["brier"], "auc": met["auc"],
            "n": met["n"], "run_key": None}


def add_pred_up_rate(runs: pd.DataFrame, d: Path | None) -> pd.DataFrame:
    """Fill missing ``pred_up_rate`` from predictions (older result dirs)."""
    if not len(runs) or runs["pred_up_rate"].notna().all() or d is None:
        return runs
    preds = load_predictions(d)
    if not len(preds):
        return runs
    rate = preds.assign(u=(preds["p_up"] >= 0.5).astype(float)).groupby("run_key")["u"].mean()
    out = runs.copy()
    miss = out["pred_up_rate"].isna()
    out.loc[miss, "pred_up_rate"] = out.loc[miss, "run_key"].map(rate)
    return out


def collapsed(rate: float) -> bool:
    return bool(np.isfinite(rate) and (rate <= COLLAPSE_LO or rate >= COLLAPSE_HI))


def _stats_per_run(stats_json: dict[str, Any]) -> pd.DataFrame:
    """Per-run p-values from stats.json in any of the shapes the runner may write."""
    cand = None
    for k in ("per_run", "runs", "per_run_tests", "run_tests"):
        if k in stats_json:
            cand = stats_json[k]
            break
    if cand is None:
        return pd.DataFrame()
    if isinstance(cand, dict):
        rows = [{"run_key": k, **(v if isinstance(v, dict) else {})} for k, v in cand.items()]
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(cand)
    if "run_key" not in df.columns:
        return pd.DataFrame()
    # flatten nested {"binomial": {...}, "mcnemar": {...}}
    for col in list(df.columns):
        if df[col].map(lambda v: isinstance(v, dict)).any():
            flat = pd.json_normalize(df[col].map(lambda v: v if isinstance(v, dict) else {}))
            flat.columns = [f"{col}_{c}" for c in flat.columns]
            df = pd.concat([df.drop(columns=[col]).reset_index(drop=True), flat], axis=1)
    return df


def _pick(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce")
    return None


@st.cache_data(show_spinner=False, max_entries=16)
def _recompute_tests(sources: tuple[tuple[str, float], ...], keys: tuple[str, ...]) -> pd.DataFrame:
    """Two-sided binomial vs 0.5, exact McNemar and Brier DM vs the market favourite per run."""
    from polylab import stats
    preds = _read_many(sources, ("run_key", "market_id"))
    if not len(preds):
        return pd.DataFrame()
    preds = preds[preds["run_key"].isin(set(keys))]
    rows = []
    for k, g in preds.groupby("run_key", sort=False):
        y = g["y"].to_numpy(dtype=float)
        p = g["p_up"].to_numpy(dtype=float)
        m = g["mkt_p_up"].to_numpy(dtype=float)
        ok = np.isfinite(p) & np.isfinite(y)
        pred = np.where(np.isfinite(p), (p >= 0.5).astype(float), np.nan)
        mk = np.where(np.isfinite(m), (m >= 0.5).astype(float), np.nan)
        b = stats.binomial_vs_half(int(((pred == y) & ok).sum()), int(ok.sum()))
        try:
            p_mc = stats.mcnemar(y, pred, mk)["p_value"]
        except Exception:
            p_mc = float("nan")
        try:
            dm = stats.brier_vs_market(y, p, m)
            p_dm, d_br = dm["p_value"], dm["brier_model"] - dm["brier_market"]
        except Exception:
            p_dm, d_br = float("nan"), float("nan")
        okm = np.isfinite(mk) & ok
        mkt_acc = float(np.mean(mk[okm] == y[okm])) if okm.any() else float("nan")
        rows.append({"run_key": k, "p_binom": b["p_value"], "p_mcnemar": p_mc, "p_brier_dm": p_dm,
                     "brier_minus_mkt": d_br, "mkt_acc": mkt_acc,
                     "acc_minus_mkt": float(np.mean(pred[okm] == y[okm])) - mkt_acc if okm.any() else float("nan")})
    return pd.DataFrame(rows)


def significance(runs: pd.DataFrame, d: Path | None, mkt_acc: float = float("nan")) -> pd.DataFrame:
    """Per-run tests with Holm correction, plus beats_coin / beats_market flags.

    Source preference: the runner's columns in runs.parquet (``p_*_holm``: Holm over *all*
    primary runs of the results folder, the same numbers as stats.json ``per_run``); else
    stats.json ``per_run``; else recomputed from predictions with Holm across ``runs`` only.
    """
    from polylab import stats as st_
    out = runs.copy()
    for c in ("p_binom", "p_mcnemar", "p_brier_dm", "p_binom_holm", "p_mcnemar_holm", "p_brier_dm_holm",
              "acc_minus_mkt", "brier_minus_mkt", "mkt_acc"):
        if c not in out.columns:
            out[c] = np.nan
    src = "runner (Holm over all primary runs)"
    if len(out) and out[["p_binom_holm", "p_mcnemar_holm"]].isna().any(axis=1).any():
        sj = _stats_per_run(load_stats(d))
        if len(sj):
            sj = sj.drop_duplicates("run_key").set_index("run_key")
            for c in ("p_binom", "p_mcnemar", "p_brier_dm", "p_binom_holm", "p_mcnemar_holm", "p_brier_dm_holm",
                      "acc_minus_mkt", "brier_minus_mkt", "mkt_acc"):
                if c in sj.columns:
                    out[c] = out[c].where(out[c].notna(), out["run_key"].map(pd.to_numeric(sj[c], errors="coerce")))
        # copies inherit their source's tests
        if "copied_from" in out.columns:
            allr = load_runs(d).set_index("run_key")
            for c in ("p_binom_holm", "p_mcnemar_holm", "p_brier_dm_holm"):
                src_vals = out["copied_from"].map(allr[c]) if c in allr.columns else np.nan
                out[c] = out[c].where(out[c].notna(), src_vals)
        miss = out[["p_binom_holm", "p_mcnemar_holm"]].isna().any(axis=1)
        if miss.any() and d is not None:
            rc = _recompute_tests(_pred_sources(d), tuple(sorted(out.loc[miss, "run_key"])))
            if len(rc):
                rc = rc.set_index("run_key")
                for c in ("p_binom", "p_mcnemar", "p_brier_dm", "acc_minus_mkt", "brier_minus_mkt", "mkt_acc"):
                    out.loc[miss, c] = out.loc[miss, c].where(out.loc[miss, c].notna(),
                                                              out.loc[miss, "run_key"].map(rc[c]))
            for c in ("p_binom", "p_mcnemar", "p_brier_dm"):
                out.loc[miss, f"{c}_holm"] = _holm_nan(out.loc[miss, c].to_numpy(dtype=float), st_.holm)
            src = ("recomputed from predictions (Holm across the configurations shown)" if miss.all()
                   else "runner + recomputed for runs still missing tests")
    mk = out["mkt_acc"].where(out["mkt_acc"].notna(), mkt_acc if np.isfinite(mkt_acc) else 0.5)
    gap = out["acc_minus_mkt"].where(out["acc_minus_mkt"].notna(), out["accuracy"] - mk)
    out["beats_coin"] = (out["p_binom_holm"] < 0.05) & (out["accuracy"] > 0.5)
    out["beats_market"] = (out["p_mcnemar_holm"] < 0.05) & (gap > 0)
    out["worse_than_market"] = (out["p_mcnemar_holm"] < 0.05) & (gap < 0)
    out["beats_market_brier"] = (out["p_brier_dm_holm"] < 0.05) & (out["brier_minus_mkt"] < 0)
    out["source"] = src
    return out


def _holm_nan(p: np.ndarray, holm) -> np.ndarray:
    res = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        res[ok] = holm(p[ok])
    return res


# --------------------------------------------------------------------------------------
# Selection helpers
# --------------------------------------------------------------------------------------

def fold_label(f: int) -> str:
    f = int(f)
    return {0: "80/20 split", -1: "walk-forward pooled"}.get(f, f"walk-forward fold {f}")


def no_search(runs: pd.DataFrame) -> pd.DataFrame:
    """Drop hyper-parameter search candidates (their test scores must not be cherry-picked)."""
    if not len(runs):
        return runs
    m = runs["study"] == "search"
    return runs[~m] if (~m).any() else runs


def primary_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """One run per (protocol, study-group, model, fs, offset, fold): seed 0 / default window
    when present, else the lowest seed / closest window (the run before any cherry-picking)."""
    if not len(runs):
        return runs
    r = no_search(runs).copy()
    r["_seed"] = r["seed"].fillna(0)
    r["_w"] = (r["window"].fillna(config.DEFAULT_WINDOW) - config.DEFAULT_WINDOW).abs()
    # prefer studies in this order (the search/seed-0 run is the paper's protocol run)
    pref = {"seed": 0, "lit": 0, "baseline": 0, "fs_lit": 1, "offset": 1, "walkforward": 1,
            "window": 2, "search": 3}
    r["_st"] = r["study"].map(pref).fillna(4)
    r = r.sort_values(["_seed", "_w", "_st"])
    return r.drop_duplicates(["protocol", "model", "fs", "offset_s", "fold"]).drop(columns=["_seed", "_w", "_st"])


def aggregate(runs: pd.DataFrame, how: str) -> pd.DataFrame:
    """Leaderboard rows per (model, fs): 'primary' run, 'mean' over runs, or 'best' run."""
    if not len(runs):
        return runs
    keys = ["model", "family", "fs"]
    runs = no_search(runs)
    if how == "best":
        return runs.sort_values("accuracy", ascending=False).drop_duplicates(keys)
    if how == "mean":
        num = ["accuracy", "precision", "recall", "f1", "auc", "mcc", "brier", "logloss", "acc_ci_lo",
               "acc_ci_hi", "train_acc", "pred_up_rate", "n_test", "n_features"]
        g = runs.groupby(keys, dropna=False)
        agg = g[num].mean()
        agg["acc_sd"] = g["accuracy"].std()
        agg["n_runs"] = g.size()
        agg["run_key"] = g["run_key"].first()
        return agg.reset_index()
    return primary_runs(runs)


def filter_bar(runs: pd.DataFrame, key: str, offsets: bool = True, protocols: bool = True,
               default_protocol: str | None = "paper", families: bool = True, datasets: bool = True,
               ) -> pd.DataFrame:
    """One row of filters above the charts. Returns the filtered runs."""
    cols = st.columns([1.1, 0.8, 1.6, 1.6])
    r = runs
    with cols[0]:
        if protocols:
            prots = sorted(r["protocol"].dropna().unique().tolist())
            if prots:
                idx = prots.index(default_protocol) if default_protocol in prots else 0
                prot = st.selectbox("Protocol", prots, index=idx, key=f"{key}_prot",
                                    help="paper = chronological 80/20 split; offsets = later decision "
                                         "times; walkforward = expanding-window folds")
                r = r[r["protocol"] == prot]
    with cols[1]:
        if offsets:
            offs = sorted(r["offset_s"].dropna().unique().astype(int).tolist())
            if offs:
                off = st.selectbox("Decision offset", offs, index=0, key=f"{key}_off",
                                   format_func=lambda o: f"t0 + {o}s", help="Seconds after the period start")
                r = r[r["offset_s"] == off]
        folds = sorted(r["fold"].dropna().unique().astype(int).tolist())
        if len(folds) > 1:
            fi = folds.index(-1) if -1 in folds else 0
            fold = st.selectbox("Fold", folds, index=fi, key=f"{key}_fold", format_func=fold_label)
            r = r[r["fold"] == fold]
    with cols[2]:
        if families:
            fams = [f for f in FAMILIES if f in set(r["family"])] + sorted(set(r["family"]) - set(FAMILIES))
            sel = st.multiselect("Family", fams, default=fams, key=f"{key}_fam",
                                 format_func=lambda f: FAMILY_LABELS.get(f, f))
            r = r[r["family"].isin(sel)]
    with cols[3]:
        if datasets:
            all_fs = sorted(r["fs"].unique().tolist(), key=lambda f: (f not in PAPER_DATASETS,
                                                                       PAPER_DATASETS.index(f) if f in PAPER_DATASETS else 0, f))
            sel = st.multiselect("Dataset (feature selection)", all_fs, default=all_fs, key=f"{key}_fs")
            r = r[r["fs"].isin(sel)]
    return r


def run_picker(runs: pd.DataFrame, key: str, prefer: dict[str, Any] | None = None) -> pd.Series | None:
    """Cascading pickers -> one run row. ``prefer`` sets defaults (model, fs, ...)."""
    if not len(runs):
        return None
    prefer = prefer or {}
    c = st.columns(6)

    def pick(col, label, series, name, fmt=None):
        vals = sorted(series.dropna().unique().tolist(), key=lambda v: (str(type(v)), v))
        if not vals:
            return None
        default = prefer.get(name)
        idx = vals.index(default) if default in vals else 0
        with col:
            return st.selectbox(label, vals, index=idx, key=f"{key}_{name}", format_func=fmt or str)

    r = runs
    v = pick(c[0], "Offset", r["offset_s"], "offset_s", lambda o: f"t0 + {int(o)}s")
    r = r[r["offset_s"] == v]
    fams = [f for f in FAMILIES if f in set(r["family"])]
    models = sorted(r["model"].unique(), key=lambda m: (fams.index(r.loc[r["model"] == m, "family"].iloc[0])
                                                        if r.loc[r["model"] == m, "family"].iloc[0] in fams else 9, m))
    default = prefer.get("model")
    with c[1]:
        m = st.selectbox("Model", models, index=models.index(default) if default in models else 0,
                         key=f"{key}_model")
    r = r[r["model"] == m]
    v = pick(c[2], "Dataset", r["fs"], "fs")
    r = r[r["fs"] == v]
    v = pick(c[3], "Study", r["study"], "study")
    r = r[r["study"] == v]
    if r["seed"].notna().any():
        v = pick(c[4], "Seed / window", r[["seed", "window"]].apply(
            lambda x: f"seed {int(x['seed']) if pd.notna(x['seed']) else '-'}, W {int(x['window']) if pd.notna(x['window']) else '-'}",
            axis=1), "sw")
        r = r[r[["seed", "window"]].apply(
            lambda x: f"seed {int(x['seed']) if pd.notna(x['seed']) else '-'}, W {int(x['window']) if pd.notna(x['window']) else '-'}",
            axis=1) == v]
    if r["fold"].nunique() > 1:
        v = pick(c[5], "Fold", r["fold"], "fold")
        r = r[r["fold"] == v]
    return r.iloc[0] if len(r) else None


def best_primary(runs: pd.DataFrame, exclude_baselines: bool = True) -> pd.Series | None:
    r = primary_runs(runs)
    if exclude_baselines:
        r = r[r["family"] != "baseline"]
    if not len(r):
        return None
    return r.sort_values("accuracy", ascending=False).iloc[0]


def excluded_features(meta: dict[str, Any]) -> list[str]:
    """Feature patterns the runner excluded (meta.json ``excluded_features``)."""
    v = meta.get("excluded_features")
    if isinstance(v, dict):
        pats = v.get("patterns") or v.get("names")
        if pats:
            return list(pats)
    elif isinstance(v, (list, tuple)) and v:
        return list(v)
    return ["f_cal_dow_*"]


def runner_primary(runs: pd.DataFrame) -> pd.DataFrame:
    """The runner's 'primary' runs (stats.json family): no search candidates, copies or pooled rows."""
    if not len(runs):
        return runs
    m = runs["study"] != "search"
    for c in ("copied_from", "derived"):
        if c in runs.columns:
            m &= runs[c].isna() | runs[c].astype(str).isin(["", "None", "nan"])
    return runs[m]
