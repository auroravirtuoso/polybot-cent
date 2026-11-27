# polylab — testing the methods of Omole & Enke (2024) on polybot's recordings

Source paper: O. Omole, D. Enke, "Deep learning for Bitcoin price direction prediction:
models and trading strategies empirically compared", *Financial Innovation* 10:117 (2024),
doi:10.1186/s40854-024-00643-1 (open access).

Goal: measure, honestly and reproducibly, how well **every prediction method the paper
uses or cites** predicts the outcome of Polymarket's BTC 5-minute Up/Down markets that
polybot recorded, and show it in a **Python dashboard**. The existing Rust recorder and
its dashboard (`src/`, `web/`, `Cargo.*`) must NOT be modified, rebuilt or restarted.
The production recorder runs under PM2 on `http://127.0.0.1:8080` and writes `data/`;
we only *read* (files read-only, HTTP GETs at modest concurrency ≤ 4).

Everything new lives in `research/`:

```
research/
  SPEC.md                 this file (the contract between modules)
  .venv/                  python venv (gitignored) — use research/.venv/bin/python
  polylab/                package
    __init__.py
    config.py             paths, constants
    data.py               extraction from data/ + the recorder HTTP API, cached
    features.py           feature table per (market, decision offset); price paths
    feature_selection.py  Boruta, GA, LightGBM (+ the literature's methods)
    models/
      base.py             Model interface + Split container (FIXED — do not change)
      dl_paper.py         CNN–LSTM, LSTNet, TCN (paper's architectures)
      dl_lit.py           other neural nets the paper cites
      classical.py        ARIMA + classical ML the paper cites + baselines
      registry.py         name -> factory, families, which are "paper" models
    metrics.py            classification metrics
    backtest.py           trading simulation (vectorised; used live by dashboard)
    stats.py              Wilcoxon, Friedman, binomial, McNemar, bootstrap CIs
    experiments.py        experiment runner (CLI) -> results/<run_id>/
    dashboard/            Streamlit app (multi-page)
  tests/                  pytest
  cache/                  extracted data (gitignored)
  results/                experiment outputs (gitignored)
  dashboard.sh            launcher: ./research/dashboard.sh --port 8501 [--bind 0.0.0.0]
  README.md               how to run everything
```

Run Python as `research/.venv/bin/python` with `PYTHONPATH=research` (or `cd research`).
Tests: `cd research && .venv/bin/python -m pytest -q`. Point `TMPDIR` at a scratch dir.

## 1. The prediction task (the paper's task, mapped onto this data)

Paper: binary classification, class 1 iff price(t+1) > price(t), daily, 80/20
chronological split, inputs = 87 on-chain metrics, "window size" = number of lagged days.

Here: **one sample per resolved market** (`data/markets/<day>/<id>.json` with
`winner ∈ {Up, Down}`; ≈2,180 so far, growing ~288/day). `<id>` = period start t0 in unix
seconds; the period is [t0, t0+300 s). Label `y = 1` iff `winner == "Up"` — Polymarket's
own result (Up iff Chainlink 60 s TWAP at t0+300 ≥ TWAP at t0, the "price to beat").

**Decision time** τ = t0 + offset. Offsets `OFFSETS = [0, 60, 120, 180, 240]` seconds;
the primary experiment uses offset 0 (period start: price to beat just fixed). Every feature
of a sample must be computable from information with timestamp ≤ τ. NO LOOK-AHEAD — this
is the single most important correctness property; tests must check it.

## 2. Data sources (read-only)

* `data/btc/<day>.bin`, `data/twap/<day>.bin`: 16-byte LE records (i64 ms, f64 price),
  ~1/s, ticks may be out of order (sort; dedupe by ts). TWAP stream exists only from
  2026-11-26; elsewhere the recorder's API serves a reconstruction (`btc_twap_src=estimate`).
* `data/markets/<day>/<id>.json`: metadata (winner, twap_open/close (+_src),
  btc_open/close, created_ms, start_ms, end_ms, stats, resolution_source …).
* Order book / flow / trades: the recorder HTTP API (do not parse `.ev.gz` yourself):
  `GET /api/markets/<id>/export.csv?kind=summary&t0=<ms>&t1=<ms>&bucket=<ms>` → per bucket:
  `bb,ba` (best bid/ask of the **Up** token), `bid_sz,ask_sz,bid_cnt,ask_cnt,bid_near,ask_near`,
  order flow `b_add_n,b_add_sz,b_can_n,b_can_sz,b_fill_n,b_fill_sz,a_*` (bid side / ask side),
  trades `ub_*` (Up buy), `us_*` (Up sell), `db_*`, `ds_*` (Down buy/sell) counts and sizes,
  `tr_px`, `obs`, `btc_usd`, `btc_twap_usd`, `btc_twap_src`. ≤ 2048 buckets per request.
  The Down book is the mirror of Up (Down bid = 1 − Up ask, Down ask = 1 − Up bid).
  **Verify the exact semantics in `src/agg.rs` / `src/export.rs` (read only):** whether a
  bucket's state columns are the state at bucket start or end, and whether flows cover
  [start, start+bucket). Use only buckets that END at or before τ for flows; for book state
  use the state as of τ. Document what you found in `data.py`.

Extraction (`polylab.data`): per market fetch (a) 1 s buckets over [t0 − 600 s, t0 + 300 s]
and (b) 60 s buckets over [created_ms, t0 − 600 s] (pre-period, 24 h), cache each market as
parquet under `research/cache/markets/<id>.parquet` (skip if cached and finalized). Load BTC
spot/TWAP from the .bin files into one sorted 1 s series (`cache/btc_1s.parquet`,
`cache/twap_1s.parquet`, forward-filled onto a 1 s grid, with a column for the source).
CLI: `python -m polylab.data --refresh` (incremental). Keep requests ≤ 4 concurrent.

## 3. Features (`polylab.features`) — the analogue of the paper's 87 on-chain metrics

`build_dataset(offset) -> pd.DataFrame` indexed by market id (sorted by t0) with columns:
`t0_ms, offset_s, y, ret_bp` (= 1e4·(twap_close − twap_open)/twap_open, regression target
for regressors), `mkt_p_up` (Up mid at τ = (bb+ba)/2), `up_ask, up_bid` at τ,
`quality` flags, and ~80–90 numeric feature columns (prefix `f_`), e.g.:

* BTC spot: log returns over 5/10/30/60/120/300/600/900/1800/3600 s; realised vol
  60/300/900/3600 s; range (high−low)/price 300/900 s; 1-min-bar MACD line, signal, histogram;
  RSI-14; Bollinger %b(20); EMA(12/26/60) distances; z-score vs 1 h; tick rate.
* TWAP: spot − TWAP at τ (TWAP lags spot ~30 s, so this is predictive), TWAP slope 10/30/60 s,
  for offset > 0: TWAP(τ) − price_to_beat, spot − price_to_beat, seconds left.
* Order book of this market at τ: bb, ba, mid, spread, sizes, counts, near depth,
  imbalances; mid change over 10/60/300 s and over the pre-period; flows (adds/cancels/fills
  per side) over last 10/60/300 s; trade volume/count Up-buy/Up-sell/Down-buy/Down-sell over
  10/60/300 s and total pre-period; net taker flow; VWAP of trades vs mid.
* History: previous 1/2/3 market outcomes (known by τ: the previous period ended at t0),
  streak length, previous margins in bp, previous market's final mid.
* Calendar: hour-of-day sin/cos, day-of-week sin/cos.

All features finite (impute with train-safe constants, e.g. 0 + an `_isna` flag; never use
statistics of the full dataset). `feature_groups()` returns {group: [cols]} for the dashboard.
`univariate` dataset (paper's price-only benchmark) = the single column `f_btc_ret_300s`
(log return of BTC spot over the last 300 s at τ) — documented as the price-only input.

`build_paths() -> DataFrame` (market id, sec ∈ 0..300 step 1 relative to t0, up_bid, up_ask)
for the backtest's early-exit strategies. `cache/dataset_off<offset>.parquet`, `cache/paths.parquet`.

**Sequences (paper's "window size")**: a sample's sequence = the feature rows of the W
most recent markets up to and including itself (rows at their own τ, i.e. 5-minute steps),
shape (W, F). Markets missing from the record are skipped (use the previous available rows);
for the first W−1 samples pad by repeating the earliest row. Built in `models/base.py`
(`make_sequences`).

## 4. Model interface — `polylab/models/base.py` (fixed; read it)

Every method is a `Model` subclass with `fit(train, valid, seed)` and
`predict_proba(split) -> P(Up)` and a `search_space()` dict for random search.
`Split` carries standardised `X_tab (n,F)`, `X_seq (n,W,F)`, `y`, `ret_bp`,
`price_hist (n,L)` (BTC 1-min closes ending at τ, L=120, raw USD), `ptb` (price to beat),
`mkt_p_up`, `feature_names`, `ids`. Standardisation and feature selection are fitted on the
training split only (runner does this).

## 5. Methods to implement (all of them; name = registry key)

Paper (family "paper"): `cnn_lstm`, `lstnet`, `tcn`, `arima` — architectures exactly as in
the paper (§ "Deep learning models"): CNN–LSTM: Conv1D(64,k3,ReLU) → BN → AvgPool(1) →
Dropout .5 → LSTM128(tanh) → BN → Dropout .5 → LSTM80 → BN → Dropout .5 → Dense1 sigmoid.
LSTNet: CNN branch Conv1D(128,k3)→Conv1D(64,k3)→TD Dense 64/32/1→GAP; LSTM branch
LSTM256→LSTM128→TD Dense 64/32/1→GAP; AR branch Dense 64/32/1 (time-distributed over
inputs) → GAP; sum → Dense64 → Drop .5 → Dense32 → Drop .5 → Dense1 sigmoid. TCN: TCN(64
filters, k3, dilations 1,2,4,8, ReLU, return sequences) → Drop .5 → TCN(64, k3, dilations
1,2,4,8,16, last step) → Drop .5 → Dense1 sigmoid (residual blocks with causal dilated
convs, as Bai et al. 2018). ARIMA: ARIMA on the price series, ARIMAX (exogenous = the
selected features) for multivariate datasets; Up iff forecast at the period end ≥ ptb;
order chosen by AIC on training data; P(Up) from the forecast distribution.
Training: Adam, BCE, early stopping on `valid` (patience ~10), max ~100 epochs, batch 64,
torch CPU, `torch.set_num_threads(1)` inside fit (runner parallelises across processes).

Literature (family "lit_dl"): `lstm`, `lstm_ar` (Wu et al. 2019: LSTM + linear AR term),
`cnn1d` (Cavalli & Amoretti), `gru`, `stack_lstm_gru` (Ye et al. stacking with meta-learner),
`avg_lstm_gru` (average ensemble), `blend_lstm_gru` (blending on a holdout), `malstm_fcn`
(multivariate attention LSTM-FCN, Karim et al.), `mlp` (ANN/MLP), `bnn` (Bayesian NN —
MC-dropout or Bayes-by-backprop; say which).

Literature (family "lit_ml"): `logreg`, `lda`, `qda`, `rf`, `svm` (SVC, probability),
`xgboost`, `dtree`, `knn`, `extra_trees`, `gp` (Gaussian process classifier),
`bart_tree` (Derbentsev et al.'s binary auto-regressive tree: regression tree on lagged
target/returns), `lightgbm`. Regressors turned into direction by sign of predicted
`ret_bp` (P(Up) via a logistic calibration fitted on train): `linreg`, `svr`, `lssvr`
(least-squares SVR / kernel ridge), `twsvr` (twin SVR — implement the Peng 2010 dual QP or a
documented faithful approximation), `gp_reg`.

Baselines (family "baseline"): `macd` (paper's baseline: MACD 12/26/9 on 1-min BTC bars at
τ; Up iff MACD line > signal; P(Up) = sigmoid of the scaled histogram), `market`
(P(Up) = market mid at τ — the price the user would pay; the bar to beat), `majority`
(train majority class), `prev_outcome` (repeat the last market's result), `coin` (0.5),
`spot_vs_twap` (Up iff spot > TWAP at τ / spot > ptb for offset>0).

## 6. Feature selection (`polylab.feature_selection`)

`select(method, X, y, feature_names, seed) -> list[str]`, fitted on train only.
Paper: `boruta` (shadow features, RF, MZSA, two-sided binomial test, iterate — implement,
no external boruta package needed), `ga` (genetic algorithm wrapper, RF fitness via
time-series CV, population/generations configurable, defaults modest), `lightgbm`
(importance-ranked, recursive elimination with CV or top-n). Plus `none` (all) and
`univariate`. Literature: `corr_filter`, `xgb_importance`, `rf_importance`,
`best_first` (forward best-first search), `pca` (returns transformed components — flag it
as a transform), `pso` (binary particle swarm), `vif` (iterative VIF < 10),
`evolutionary` (an evolution strategy distinct from GA, e.g. (μ+λ)). Return the selected
names plus per-feature scores where meaningful.

## 7. Evaluation (`metrics.py`, `stats.py`)

Metrics (paper eqs. 1–5): accuracy, precision, recall, F1, ROC-AUC, MCC; plus Brier,
log loss, n. Stats: Wilcoxon signed-rank (paired over seeds/windows, paper Table 3),
Friedman (Table 4), exact binomial test vs 0.5, McNemar vs `market`, bootstrap 95% CI of
accuracy (block bootstrap over time, block ~12 samples). With ~440 test markets, ±4.6 pp
is roughly the 95% CI — the dashboard must make that visible.

## 8. Protocols (`experiments.py`)

* `paper`: chronological 80/20 (first 80% train, last 10% of train = validation for early
  stopping), standardise + select on train. Random-search hyperparameters (TimeSeriesSplit
  CV on train, small n_iter, configurable) at seed 0 / W=7, then: **seed study** seeds 0–10 at
  W=7, **window study** W ∈ {3,5,7,14,30} at seed 0 — for paper models × datasets
  {boruta, ga, lightgbm, all, univariate} (paper Table 2, Figs 6–7). Lit models and
  baselines: all datasets, seeds 0–2, W=7. Literature FS methods: evaluated with
  `logreg`, `lightgbm`, `cnn_lstm`.
* `offsets`: every offset in OFFSETS for baselines, lit_ml, and paper models on boruta (seed 0).
* `walkforward`: expanding window, test = consecutive blocks over the last 50%
  (5 folds), for the top-10 models by paper-protocol accuracy + baselines.

CLI: `python -m polylab.experiments --protocol paper|offsets|walkforward|all
[--quick] [--jobs N] [--run-id ID]`. `--quick` = tiny grid for smoke tests. Parallel
over processes (`--jobs`, default cores−2). Resumable: skip run keys already in output.

## 9. Results schema (written by experiments.py, read by the dashboard)

`research/results/<run_id>/` (and `research/results/latest` → symlink):
* `meta.json`: run_id, created, git commit, dataset sizes per offset, split boundaries
  (ids + UTC), class balance, config, package versions.
* `runs.parquet`: one row per fitted run — `run_key` (str, unique), `protocol`,
  `study` (search|seed|window|lit|baseline|fs_lit|offset|walkforward), `model`, `family`,
  `fs` (dataset/FS method), `n_features`, `window`, `seed`, `offset_s`, `fold`,
  `accuracy, precision, recall, f1, auc, mcc, brier, logloss, n_test,
  acc_ci_lo, acc_ci_hi, train_acc, fit_seconds`, `params` (JSON str), `error` (str|None).
* `predictions.parquet`: `run_key, market_id, t0_ms, offset_s, y, p_up, mkt_p_up,
  up_bid, up_ask`.
* `features.parquet`: `fs, offset_s, fold, feature, selected (bool), score`.
* `stats.json`: Wilcoxon table (best vs each), Friedman, per-run binomial/McNemar p-values.
* `log.txt`.

## 10. Backtest (`backtest.py`) — paper's strategies, adapted to binary shares

Inputs: predictions of one run + `paths` + config. A position = shares of Up (long) or
Down (short) bought at τ at the ask (Up ask; Down ask = 1 − Up bid). A share pays $1 if
its side wins. Config: start capital $1000, sizing `fixed` ($ per trade, default 10) or
`fraction` of equity (default 2%), threshold θ on P(Up) (default .5) and optional
min-confidence band, fee model (Polymarket taker fee: look up the current fee formula
for crypto 5-minute markets in Polymarket's docs and implement it as a selectable option,
plus a flat `cost_pct`; default as Polymarket charges, adjustable), optional `tax_pct` on
realised profit (paper used 30% tax, 0.5% cost — offer a "paper settings" preset),
optional edge filter (only trade when P(side) − price ≥ e).

Strategies × positions (paper Table 6): `buy_and_sell` = hold to settlement;
`price_protection` = adapted "never sell below entry": exit early by selling at the bid at
the first second the bid of the held token ≥ entry + Δ (take-profit, default Δ=0.10),
otherwise hold to settlement; `macd` baseline strategy = signals from the `macd` model;
`oracle` = 100% accurate signals (paper's ground-truth simulation). Positions: `long`,
`short`, `long_short`. Output: equity curve per period, trades, and metrics: ROR %, ROR per
day, Sharpe (per-period, annualised with 288·365 periods/yr — show also per-trade), MDD,
market exposure (fraction of periods in a position), volatility (std of per-period return
%), trades, win rate, avg entry price, avg edge, fees paid. Must be vectorised/fast
(< 50 ms per run on 2k markets) — the dashboard recomputes on slider changes.

## 11. Dashboard (`dashboard/`, Streamlit + Plotly)

Launch: `./research/dashboard.sh --port 8501 [--bind 0.0.0.0] [--results research/results/latest]`.
Pages:
1. **Overview** — headline: best model vs market vs 50%, leaderboard (accuracy with 95% CI
   error bars, AUC, MCC, Brier vs market), filters (family, dataset, offset, protocol).
   A plain-language verdict: which methods beat the market price / coin flip with
   statistical significance and which do not.
2. **Paper replication** — Table 2 analogue (seed mean ± sd, window mean ± sd, overall max
   per model × dataset), Fig. 6/7 analogues (accuracy vs seed / vs window per dataset),
   Table 3 (Wilcoxon), Table 4 (Friedman), Table 5 (best model's metrics), side-by-side
   with the paper's published numbers (hard-code them from the paper with citation).
3. **Feature selection** — Table 1/7 analogue: features chosen by each method, counts,
   scores, heatmap method × feature; literature FS study results.
4. **Model explorer** — pick a run: confusion matrix, ROC, calibration curve vs market,
   predicted P(Up) over time vs outcomes, per-hour accuracy.
5. **Backtest** — interactive: run, strategy, position, sizing, fee, θ, Δ, edge filter;
   equity curves (model vs MACD vs market-favourite vs oracle), Table 6 analogue across
   strategies × positions, trades table.
6. **Decision time** — accuracy / backtest vs offset (does waiting help, and does the
   market price absorb it).
7. **Data** — markets covered, coverage gaps, class balance per day, TWAP src mix,
   feature distributions, train/test split.
Respect light/dark themes; colourblind-safe palette; consistent model colours.
