# polylab: the methods of Omole & Enke (2024) on polybot's BTC 5-minute markets

polylab tests every prediction method used or cited by

> O. Omole, D. Enke, "Deep learning for Bitcoin price direction prediction: models and
> trading strategies empirically compared", *Financial Innovation* 10:117 (2024),
> doi:10.1186/s40854-024-00643-1

against the Polymarket **BTC Up/Down 5-minute** markets that polybot recorded. The question
is plain: can any of these methods call a market's outcome (Up or Down) better than a coin
flip, and better than the market's own price?

Everything lives in `research/`. The recorder (`src/`, `web/`, `Cargo.*`, `data/`) is only
read: polylab never writes to `data/`, never restarts the recorder, and only sends GET
requests to its HTTP API (at most 4 at a time). `SPEC.md` is the contract between the modules.

**How to read the results.** The test set has about 440 markets, so the 95% confidence
interval of an accuracy is roughly ±4.7 percentage points. A model at 56% and the market
at 55% are indistinguishable. The dashboard and `stats.json` show the confidence intervals
and the paired tests next to every number; read them before reading the ranking.

### What the first full run found (`results/full-20261127`, 2026-11-27)

The data covered 2,180 markets (2026-11-20 00:05 to 11-27 13:50 UTC). The test set was the
last 436 markets (11-26 01:35 to 11-27 13:50 UTC). The run fitted 802 models plus 601
search candidates (356 for the 80/20 split, 245 for the per-block walk-forward searches) in
about 20 minutes on 14 cores, with no failures. `runs.parquet` has 1,509 rows: those fits, 90
copied rows of deterministic fits and 16 pooled walk-forward rows.

- **Nothing beat the market price with statistical significance.** At the period start the
  market mid called 55.0% of outcomes correctly (95% CI 50.0-60.1%).
  - The best single run was an LSTM (all features, seed 2) at 59.4% (CI 55.0-64.2%).
  - Against the market on the same markets, McNemar gives p = 0.09 before any correction.
    The same LSTM's other two seeds scored 57.6% and 55.5%.
  - The median of the 561 non-baseline runs was 52.3%. Only 11% scored above the market.
  - None was significantly better than the market on accuracy or on Brier score. 36 were
    significantly worse on Brier, after Holm correction.
- **The paper's own models did not reproduce its numbers.**
  - Boruta + CNN–LSTM scored 51.4% ± 1.3 over seeds; the paper reports 74.4% ± 5.0.
  - The best of the paper's 20 configurations was Boruta + ARIMA at 54.1%. Boruta kept a
    single feature, so this is the price-only ARIMA.
  - Some nets collapse to a near-constant prediction: 58 of 435 distinct neural-net fits
    predicted Up for under 5% or over 95% of markets (LSTNet in 36% of its fits). Check
    `pred_up_rate` and `train_acc` before reading a net's accuracy.
- **Walk-forward (5 blocks, 1,090 markets) agrees.** The market scored 56.2%. The best
  model, logistic regression on best-first features, scored 56.6% (CI 53.6-59.6%, McNemar
  p = 0.78). Blocks 4-5 are the paper test set on which these 10 configs were picked, so the
  pooled score flatters them. On blocks 1-3 alone (654 markets that no tuning or selection
  step saw), the market scored 57.0% and was ahead of every model: the best, twin SVR, scored 56.7%.
  (After the audit, each block tunes its own hyperparameters. The first run had reused the
  80/20 split's search, whose CV had seen blocks 1-3; that version gave twin SVR 57.3%.)
- **Later decision times are easier, but the market moves too.** Market accuracy rises from
  55% at 0 s to 65%, 72%, 84% and 92% at 60-240 s into the period. The models track it,
  and none beats it after correction.

Re-run as more markets are recorded: the conclusions are limited by about 1.5 days of test data.

---

## 1. Install (from scratch)

You need Python 3.12 or newer (developed on 3.14) and about 3 GB of disk for the venv. From
the repository root:

```bash
python3 -m venv research/.venv
research/.venv/bin/pip install --upgrade pip
# CPU-only PyTorch (the default index would download several GB of CUDA libraries)
research/.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
research/.venv/bin/pip install -r research/requirements.txt
```

Check it:

```bash
cd research
TMPDIR=/tmp .venv/bin/python -m pytest -q        # all tests; the real-data ones skip without a cache
```

The dashboard smoke tests (`tests/test_dashboard.py`) render every page against
`results/quick`. To check them against another results folder:

```bash
POLYLAB_TEST_RESULTS=results/latest TMPDIR=/tmp .venv/bin/python -m pytest -q tests/test_dashboard.py
```

Run Python as `research/.venv/bin/python` from `research/` (or set `PYTHONPATH=research`).
Point `TMPDIR` at a scratch directory when running the tests.

## 2. Refresh the data

polybot must be running (it serves the order-book exports on `http://127.0.0.1:8080`; set
`POLYLAB_API` to use another address) and its `data/` directory must be readable.

```bash
cd research
.venv/bin/python -m polylab.data --refresh       # incremental: only new or unfinished markets
.venv/bin/python -m polylab.features --all       # feature tables for every decision offset + price paths
```

This fills `research/cache/` (gitignored): one parquet file per market, the BTC spot and
Chainlink TWAP series on a 1-second grid, `dataset_off{0,60,120,180,240}.parquet` (one row
per resolved market) and `paths.parquet` (second-by-second Up bid/ask, for the backtest).

## 3. Run the experiments

The one-shot script does all three steps (refresh, features, experiments):

```bash
./research/run_all.sh                 # full grid, 14 workers; results/full-<date>-n<markets>
./research/run_all.sh --jobs 8        # fewer workers
./research/run_all.sh --quick         # smoke-test grid into results/quick
```

It is safe to run again: the refresh is incremental, and on unchanged data the default run id
is the same, so the experiment run resumes and only computes what is missing. New markets
give a new run id. A run directory refuses to mix data: resuming it after the dataset changed
stops with an error.

Or call the runner directly:

```bash
cd research
.venv/bin/python -m polylab.experiments --protocol all --quick --run-id quick     # ~3 min on 14 cores
.venv/bin/python -m polylab.experiments --protocol all --run-id full-20261127     # ~20-30 min on 14 cores
```

| flag | meaning |
|---|---|
| `--protocol paper\|offsets\|walkforward\|all` | which protocols (section 5); default `all` |
| `--quick` | tiny grid: 2 search candidates, 5 epochs, seeds 0-2, windows 3/7/14, cheap selections |
| `--jobs N` | worker processes (default min(14, cores − 2)); each uses one thread |
| `--run-id ID` | output folder `results/ID` (default `quick` or a UTC timestamp) |
| `--n-iter-classical N`, `--n-iter-dl N` | random-search candidates (default 12 and 6) |
| `--models a,b`, `--fs a,b`, `--offsets`, `--seeds`, `--windows` | restrict the grid |
| `--wf-top N` | how many top configs get the walk-forward test (default 10) |
| `--max-epochs N` | cap every neural net's epochs |
| `--slice N` | use only the last N markets (tests) |
| `--no-retry-errors` | keep failed runs instead of retrying them on resume |
| `--no-latest` | do not move `results/latest` |
| `--dry-run` | plan and print the job counts only |

**Resuming and failures.** Results are appended to `results/<id>/parts/` as they arrive and
merged at the end, so a crash loses at most the last minute. Run the same command again to
resume: completed runs are skipped, failed ones are retried. A model that raises is recorded
with its traceback in the `error` column and does not stop the run. Progress goes to
`results/<id>/log.txt`.

`results/latest` points at the newest complete full run. Until one exists it points at
`results/quick`.

## 4. Dashboard

```bash
./research/dashboard.sh --port 8501                    # http://127.0.0.1:8501
./research/dashboard.sh --port 8501 --bind 0.0.0.0     # reachable from other machines
./research/dashboard.sh --port 8501 --results research/results/quick
```

It reads `results/latest` unless told otherwise, and has pages for the overview and verdict,
the paper's tables side by side with ours, feature selection, a per-run model explorer, an
interactive backtest, the decision-time study and the data. On the overview, pick the
`walkforward` protocol to see the pooled walk-forward leaderboard and, below it, the folds 1-3
table that no tuning or selection step saw.

## 5. Method in plain words

### The task

One sample is one resolved market. The label is Polymarket's own result: **Up** if the
Chainlink 60-second TWAP at the end of the 5-minute period is at or above the TWAP at its
start (the "price to beat"), otherwise **Down**. A model sees only what was known at the
**decision time** τ = period start + offset. The main experiment uses offset 0, the moment the
price to beat is fixed. The offsets study repeats it at 60, 120, 180 and 240 s into the period.

The bar to beat is the **market** baseline: predict Up when the Up token's mid price at τ is
at or above 0.5, with P(Up) = that mid. That is the price you would pay. A method that cannot
beat it has found nothing you could trade on.

### The data

The analogue of the paper's 87 on-chain metrics is about 90 features computed at τ (prefix `f_`):

- BTC spot returns over 5 s to 1 h, realised volatility, ranges, MACD, RSI, Bollinger %b, EMA distances.
- The TWAP's lag behind spot, and its slope.
- This market's order book: best bid/ask, spread, depth, imbalance, how the mid has moved,
  orders added/cancelled/filled, and trade volume on each side.
- The previous markets' outcomes and margins.
- The hour of day.

**Day-of-week features are excluded everywhere.** The record covers about a week, so the test
days' weekdays never appear in training and those features can only extrapolate. `meta.json`
lists the excluded columns. The `univariate` dataset, the paper's price-only benchmark, is the
single column `f_btc_ret_300s`: the BTC log return over the last 5 minutes.

### Splits and preprocessing

- **Paper split.** Markets are ordered by time. The first 80% are training data, and the last
  10% of those are held out for early stopping. The final 20% (about 436 markets, 1.5 days)
  is the test set. Nothing is shuffled.
- **Train-only fitting.** Standardisation and feature selection are fitted on the training
  rows only. Each selection is computed once per (offset, fold, method) with seed 0 and reused
  by every model, seed and window.
- **Using the validation rows.** The neural nets, XGBoost and LightGBM use the validation
  rows for early stopping. Every other model is trained on training + validation.
- **Walk-forward.** A second check, closer to how a strategy would be used: the last 50% of
  markets are cut into 5 consecutive blocks. Each block is predicted by a model trained on
  everything before it. Scaling, feature selection and the hyperparameter search (CV on
  that block's training rows only) are refitted per block. The pooled rows (fold −1) score
  all five blocks together, about 1,090 markets. The configs are ranked on the paper test
  set, which is blocks 4-5, so `stats.json` → `walkforward.pooled_untouched` also pools
  blocks 1-3 alone: no tuning or selection step saw those labels.

### Methods

- **The paper's four models.** CNN–LSTM, LSTNet, TCN (layer by layer as in the paper's
  figures, in PyTorch: Adam, binary cross-entropy, batch 64, early stopping) and ARIMA/ARIMAX
  on 1-minute BTC closes (Up iff the forecast at the period end ≥ the price to beat).
- **Neural nets the paper cites.** LSTM, LSTM+AR, 1-D CNN, GRU, stacking / averaging /
  blending ensembles of LSTM and GRU, MALSTM-FCN, MLP, and a Bayesian NN (Bayes-by-backprop).
- **Classical models the paper cites.** Logistic regression, LDA, QDA, random forest, extra
  trees, SVM, XGBoost, LightGBM, decision tree, kNN, Gaussian-process classifier, binary
  auto-regressive tree. Also regressors used for direction by the sign of the predicted
  return: linear regression, SVR, LS-SVR, twin SVR, GP regression.
- **Baselines.** The paper's MACD rule, the market price, the majority class, repeating the
  previous outcome, a coin flip, and spot-vs-TWAP.
- **Feature selection.** The paper's three methods: Boruta, a genetic algorithm and LightGBM
  importance with recursive elimination. Plus `all` and `univariate`, and the literature's
  methods: correlation filter, XGBoost importance, random-forest importance, best-first
  search, PCA, binary PSO, VIF < 10 and a (μ+λ) evolution strategy.

### Studies (mirroring the paper)

| study | what | paper analogue |
|---|---|---|
| `search` | random search with 3-fold time-series CV on the training rows only (12 candidates for classical models, 6 for neural nets; candidate 0 = the default architecture; at most 100 epochs while searching). Paper models are searched per dataset; literature models once on `all`, and the choice is reused. Each walk-forward block runs its own search on its own training rows | "hyperparameter tuning" |
| `seed` | paper models × {Boruta, GA, LightGBM, all, univariate}, seeds 0-10, window 7 | Fig. 6, Table 2 |
| `window` | the same, window 3/5/7/14/30 markets, seed 0 | Fig. 7, Table 2 |
| `lit` | every literature model × the 5 datasets, seeds 0-2 (deterministic models once) | the methods the paper reviews |
| `baseline` | the six baselines | MACD benchmark |
| `fs_lit` | the 8 literature selection methods × logistic regression, LightGBM, CNN–LSTM | Table 1 / 7 |
| `offset` | baselines, classical models and the paper models (Boruta, all) at every offset | (new: does waiting help?) |
| `walkforward` | the 10 best non-baseline configs by mean paper-protocol accuracy, plus all baselines | (new: robustness) |

### Statistics (`stats.json`)

- **Table 2 analogue.** Mean ± sd over seeds and over windows, and the overall maximum, per
  paper model × dataset.
- **Table 3 analogue.** Wilcoxon signed-rank test of the best of those 20 configs against each
  of the others. Pairs are matched seeds (window 7) and matched windows (seed 0), with Holm
  adjustment alongside.
  ARIMA's 15 "pairs" are copies of one deterministic fit. A pair of two such constants is
  a single comparison, so its p-value is left empty.
- **Table 4 analogue.** Friedman test over the same matrix. The constant (ARIMA) columns
  inflate it, so `table4_no_constant` repeats the test without them.
- **Literature comparison.** Wilcoxon and Friedman tests across all models, with the 5
  datasets as blocks. Stochastic models are averaged over seeds. Deterministic models and
  baselines are not repeated across seeds, since that would be pseudo-replication.
  `lit_friedman_no_constant` drops the dataset-independent baselines.
- **Table 5 analogue.** The best config's metrics.
- **Per-run tests.** An exact binomial test of accuracy against 0.5. An exact McNemar test
  against the market classifier on the same test markets. A Diebold–Mariano test (HAC
  variance) of the Brier score against the market price's. Each has Holm-adjusted p-values
  over all runs.
- **Verdict counts.** Overall and per offset, compared with the number of "wins" chance alone
  would produce.
- **Accuracy intervals.** Every accuracy has a 95% block-bootstrap CI (blocks of 12
  consecutive markets, because neighbouring markets are correlated).
- **Up-prediction share.** Every run records `pred_up_rate`. Some nets collapse to an almost
  constant prediction, which shows up as a rate near 0 or 1.

### What was adapted from the paper, and why

| paper | here | why |
|---|---|---|
| daily BTC close-to-close direction, 2013-2022 | 5-minute Polymarket outcome (TWAP-based), about a week of markets | that is the market being traded |
| 87 on-chain metrics | ~90 price, TWAP, order-book, flow and history features at τ | on-chain data does not move within 5 minutes; the order book is the closest "fundamental" signal |
| window = lagged days | window = the W most recent markets (5-minute steps), each row at its own τ | same idea at this time scale |
| 80/20 split, about 730 test days | 80/20 split, about 436 test markets | far less data, so wide intervals: about ±4.7 pp |
| MACD on daily prices | MACD 12/26/9 on 1-minute BTC bars at τ | same rule, shorter bars |
| baseline = MACD / buy-and-hold | also the **market price**, coin, majority, previous outcome, spot vs TWAP | a prediction market already prices the outcome; beating 50% is not enough |
| hyperparameter ranges not published | modest ranges around the paper's defaults; the default is always candidate 0 | fidelity first |
| ARIMA on daily prices | ARIMA/ARIMAX on 1-minute closes, P(Up) from the forecast distribution vs the price to beat | the label is relative to the price to beat |
| backtest: long/short BTC, 30% tax, 0.5% cost | buy Up or Down shares at the ask, $1 payout, Polymarket's taker fee (optional "paper settings") | binary shares, see `backtest.py` |

### Limitations

- About a week of data: 436 test markets cannot separate methods that differ by a few points.
  The many runs are correlated (same test set), so count "significant" raw p-values against
  the expected false positives, or use the Holm columns.
- Hyperparameter search is small (6-12 candidates) and noisy at this sample size.
- Boruta is strict here (offset 0 keeps about 2 features). The algorithm is the faithful one,
  and the counts are in `meta.json` / `features.parquet`.
- Market regimes over one week may not represent other weeks. Re-run as more data is recorded.

## 6. Results layout (`results/<run_id>/`)

| file | contents |
|---|---|
| `meta.json` | run id, timestamps, status, git commit, data fingerprint, dataset sizes and split boundaries (ids + UTC) per offset, walk-forward folds, class balance, excluded features, selection counts and timings, chosen search parameters, config, package versions, timings |
| `runs.parquet` | one row per run: `run_key, protocol, study, model, family, fs, n_features, window, seed, offset_s, fold`, the metrics (`accuracy … logloss, n_test, acc_ci_lo, acc_ci_hi, train_acc, fit_seconds`), `params` (JSON), `error`, plus `pred_up_rate, valid_acc, mkt_acc, acc_minus_mkt, brier_mkt, brier_minus_mkt, p_binom, p_mcnemar, p_brier_dm` (+ `_holm`), `search_group, search_cv_acc, copied_from, derived` and more. `search` rows score candidates by out-of-fold CV; `copied_from` marks rows reused from a deterministic fit (ARIMA's seeds and windows; the window study's W=7 row) |
| `predictions.parquet` | `run_key, market_id, t0_ms, offset_s, y, p_up, mkt_p_up, up_bid, up_ask` for every test market of every successful run (not for search candidates or pooled rows) |
| `features.parquet` | `fs, offset_s, fold, feature, selected, score, is_transform, n_output` per selection |
| `stats.json` | the tables and tests of section 5 |
| `log.txt` | progress log |
| `prep/`, `cache/` | fitted preprocessors and shared price histories (used to resume) |

Fold numbering: 0 = the paper split; 1-5 = walk-forward blocks; −1 = walk-forward pooled.

## 7. Code map

`polylab/config.py` paths and constants · `data.py` extraction · `features.py` features and
price paths · `pipeline.py` splits and train-only preprocessing · `feature_selection.py` ·
`models/` (`dl_paper.py`, `dl_lit.py`, `classical.py`, `registry.py`) · `metrics.py` ·
`stats.py` · `backtest.py` · `experiments.py` runner · `dashboard/` Streamlit app ·
`tests/` pytest.
