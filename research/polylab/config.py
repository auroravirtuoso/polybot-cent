"""Paths and constants shared by every module."""
from __future__ import annotations

import os
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = RESEARCH_DIR.parent
DATA_DIR = Path(os.environ.get("POLYLAB_DATA_DIR", REPO_DIR / "data"))
CACHE_DIR = Path(os.environ.get("POLYLAB_CACHE_DIR", RESEARCH_DIR / "cache"))
RESULTS_DIR = Path(os.environ.get("POLYLAB_RESULTS_DIR", RESEARCH_DIR / "results"))
API_BASE = os.environ.get("POLYLAB_API", "http://127.0.0.1:8080")
API_CONCURRENCY = 4

PERIOD_S = 300
OFFSETS = [0, 60, 120, 180, 240]          # decision time tau = t0 + offset (seconds)
PRIMARY_OFFSET = 0
PRICE_HIST_LEN = 120                       # 1-minute BTC closes ending at tau
WINDOWS = [3, 5, 7, 14, 30]                # paper's window sizes (here: markets, 5-min steps)
DEFAULT_WINDOW = 7
SEEDS = list(range(11))                    # paper: seeds 0..10
PAPER_DATASETS = ["boruta", "ga", "lightgbm", "all", "univariate"]
UNIVARIATE_FEATURE = "f_btc_ret_300s"
TRAIN_FRAC = 0.8                           # paper: 80/20 chronological
VALID_FRAC_OF_TRAIN = 0.1                  # last 10% of train -> early stopping
