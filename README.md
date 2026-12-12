# Aegis Alpha: Algorithmic Crypto Research and Execution Pipeline

**Disclaimer:** Aegis Alpha is an open-source research and educational project built for the DataTalks.Club Stock Markets Analytics Zoomcamp. It is **not** financial or investment advice. Automated order execution defaults to `DRY_RUN` simulation mode and requires explicit dual opt-in before routing live orders.

**Beginner Guide:** For a plain-English walkthrough designed for readers with no prior background in quantitative trading or Python, read [docs/Aegis_Alpha_User_Guide.pdf](docs/Aegis_Alpha_User_Guide.pdf).

---

## 1. Status and Verification Summary

- **Automated Test Suite:** `19/19` `pytest` checks pass locally (`tests/`), covering future-leakage invariance (`test_features_ignore_the_future`), next-bar-open entry and Stop-Loss-before-Take-Profit tie-breaking, max-3 slot enforcement, stateful broker duplicate-buy prevention and horizon exits, live-trading dual guard, Telegram token redaction, closed-candle cutoff, and SQLite WAL incremental loading.
- **Results Snapshot:** Validation and test outcomes are summarized in Section 2 and committed under `reports/`.
- **Data Scope Note:** Raw historical OHLCV data (`data/market_data.db`, >1M 15-minute bars across 5 pairs from `2020-01-01`) is gitignored due to size. Run `python main.py --mode online --train --export-offline-snapshot` locally (or supply an offline snapshot via `--offline-url`) to populate `reports/model_metadata.json` and `reports/simulation_report_validation.json` / `reports/simulation_report_test.json` with full multi-year metrics.

### Summary Comparison Structure (Validation vs. Frozen Test)

Every full evaluation writes the following comparison into `reports/simulation_report_<period>.json` (default `--period validation`; `--period test` requires `--confirm-frozen` per [reports/test_protocol.md](reports/test_protocol.md)):

| Strategy / Benchmark | Evaluation Role | Entry / Cost Model | Key Reported Metrics |
| :--- | :--- | :--- | :--- |
| `pred_custom_rule` (Exact Sim) | Primary 4-gate strategy (`prob > 0.65`, `FG < 45`, `vol != extreme`, `RSI < 70`) | Next-bar `open[t+1]`, `0.10%` fee/side, `2 bps` slippage, max 3 pos, 2% SL / 4% TP | Total Return, CAGR, Sharpe (+ 95% block-bootstrap CI), MaxDD, Avg Exposure %, Return/Exposure, Win Rate |
| `ctrl_no_gates_050` | Unfiltered model baseline (`prob > 0.50`) | Same exact execution rules | Isolates whether the 4 gates improve precision and Sharpe |
| `ctrl_random_matched` | Seeded random entry matching monthly signal counts | Same exact execution rules | Null control verifying model selection beats random timing |
| `BTC/USDT` Buy-and-Hold | Single-asset passive crypto benchmark | `open[0]` entry, `0.10%` fee, `100%` exposure | Total Return, CAGR, Sharpe, MaxDD |
| `5-Coin Equal-Weight Basket` | Universe passive benchmark | `open[0]` equal split, `0.10%` fee, `100%` exposure | Total Return, CAGR, Sharpe, MaxDD |
| `USDT Cash` | Zero-risk cash baseline | `0%` exposure | `0.00%` return, `0.00%` MaxDD |

---

## 2. Results

Chronological split: train 2020-2024, validation 2025, test 2026 (data through 2026-12-12). Entry at the next bar open, 0.10% fee per side, 2 bps slippage per side. The 2026 test period was run once, with the rules frozen beforehand.

### Strategy vs benchmarks

| Period | `pred_custom_rule` strategy | BTC buy-and-hold | 5-coin basket |
| :--- | :--- | :--- | :--- |
| Validation 2025 | 0 trades, 0.0% | -6.54% (max DD -35.76%) | -17.95% (max DD -47.59%) |
| Test 2026 | 0 trades, 0.0% | -45.69% (max DD -57.69%, Sharpe -1.08) | -52.16% (max DD -62.75%, Sharpe -1.18) |

The four-gate rule (`prob > 0.65`) never fired in either period, so the strategy stayed in cash. That is not skill: 2026 was a strong bear market and staying out of the market only looks good against buy-and-hold. The looser baseline rule (`prob >= 0.55`, vectorized screen, capacity-unconstrained) fired 0 times on validation and 2,145 times on test, with a 53.01% win rate, +$10.47 gross and -$504.33 net on $100 trades (profit factor 0.82). Gross edge was about zero and costs explain the whole loss. The change from 0 to 2,145 signals between periods is threshold drift (see Limits).

### Model quality (ROC-AUC)

| Model | Validation | Test |
| :--- | :--- | :--- |
| Symbol base rate | 0.558 | 0.543 |
| Volatility only | 0.609 | 0.605 |
| Logistic regression | 0.602 | 0.608 |
| Decision tree | 0.590 | 0.578 |
| Random forest | 0.613 | 0.612 |
| Tuned XGBoost | 0.614 | 0.614 |

### Finding: the models predict volatility, not direction

- A volatility-only logistic model scores almost the same AUC as the tuned XGBoost (0.605 vs 0.614 on test), so the 40 technical features add little beyond volatility.
- Across score deciles the chance of a +0.5% move rises from about 12-14% to 39-44%, but the average 4-hour return stays within about +/-0.1% of zero in every decile, far below the 0.20% round-trip fee. Mean realized volatility rises with the score, and so does the share of -0.5% or worse moves (validation top decile: 44% up, 36% down).
- Alternative targets were checked on validation only (`python -m scripts.target_check`): next 4-hour direction (AUC 0.524, top-minus-bottom decile return -0.04%) and excess return over the 5-coin average (AUC 0.521, spread +0.07% per 4 hours, gross). Neither is tradable after costs.
- Conclusion: no tradable edge was found in these features at a 15-minute resolution and 4-hour horizon. This does not prove that none exists; only a limited set of models, targets and thresholds was tested.

Raw numbers are in `reports/model_metadata.json`, `reports/simulation_report_validation.json` and `reports/simulation_report_test.json`.

---

## 3. Problem Description and Target Definition

Cryptocurrency spot markets trade 24/7 with pronounced volatility clustering and non-trivial exchange fees (`0.10%` per side on Binance, or `0.20%` round-trip plus slippage).

- **Prediction Target (`TO_PREDICT`):** `is_positive_growth_4h = 1` if `(close[t+16] / open[t+1]) - 1.0 >= 0.005`, else `0`. Defining the return from the **next bar open (`open[t+1]`)** ensures the model is trained strictly on a price executable after bar `t` closes.
- **Asset Universe (5 Pairs):** `BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `BNB/USDT`, `ADA/USDT` at `15m` resolution from `2020-01-01T00:00:00Z`.
- **Universe Selection & Survivorship Bias Note:** These five liquid USDT pairs were selected in 2026 based on current market capitalization and Binance spot liquidity. Backtesting hindsight-selected survivors from 2020 introduces upward survivorship bias, and `SOL/USDT` began trading on Binance later than `2020-01-01` (August 2020), so per-symbol row counts are unequal.

---

## 4. System Architecture

```text
+-------------------------------------------------------------------------+
| PHASE 1: INCREMENTAL INGESTION (src/data_fetcher.py)                    |
|  - Binance 15m OHLCV via ccxt (enableRateLimit=True, limit=1000 loop)   |
|  - Closed-candle boundary guard + exponential-backoff retries           |
|  - Crypto Fear & Greed API + BeautifulSoup / Playwright fallbacks       |
|  - SQLite WAL storage (data/market_data.db), composite PK (sym, ts)     |
|  - Freshness & 15m time-gap audit helpers (src/check_sources.py)        |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| PHASE 2: CAUSAL FEATURES & EDA (src/features.py, 01_eda.ipynb)          |
|  - Causal UTC daily Fear & Greed join (no bfill lookahead)              |
|  - 40 NUMERIC features + 57 DUMMIES across 6 categorical sets           |
|  - Retains newest unlabelled 16 bars (drop_na_target=False) for live    |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| PHASE 3: FROZEN PROTOCOL & MODELING (src/train.py, test_protocol.md)    |
|  - Splits: Train (2020-2024) | Val (2025) | Test (2026+) + 16-bar embargo|
|  - Baselines: SymbolBaseRate, VolatilityOnly, LogisticRegression        |
|  - Tree/DL : DecisionTree, RandomForest, Optuna XGBoost, optional LSTM  |
|  - Platt calibration on Val; Train+Val refit for frozen Test scoring    |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| PHASE 4: REALISTIC SIMULATIONS & CONTROLS (src/simulator.py)            |
|  - Vectorized screen (sim1_*, sim2_*; labeled capacity-unconstrained)   |
|  - Exact itertuples sim: open[t+1] fill, slippage_bps, max 3 pos, SL/TP |
|  - Controls (no-gates, ablations, random), 3 benchmarks, block-boot CI  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| PHASE 5: STATEFUL BROKER, ALERTS & AUTOMATION (main.py, broker, notify) |
|  - --mode offline | --mode online | --mode update (lightweight cron)    |
|  - Persistent open_positions.json (atomic write per order, SL/TP/exit)  |
|  - Dual live-trading guard + redacted Telegram alerts + rate-limited err|
+-------------------------------------------------------------------------+
```

---

## 5. Data Sources, Feature Summary, and EDA

- **Market Data:** `ccxt.binance({'enableRateLimit': True})` fetching `15m` candles (`>1,050,000` rows across 5 pairs from 2020-01-01). Resumes via `SELECT MAX(timestamp) FROM ohlcv WHERE symbol = ?` and stores rows in SQLite with `PRAGMA journal_mode=WAL;`.
- **Alternative Data:** Historical daily Crypto Fear & Greed Index from `https://api.alternative.me/fng/?limit=0&format=json` (with BeautifulSoup/Playwright fallbacks).
- **Feature Contract ([docs/features.md](docs/features.md)):** Every feature uses only data available at or before bar `t` close, verified by `tests/test_features.py::test_features_ignore_the_future`:
  - `TO_PREDICT` (1): `is_positive_growth_4h`
  - `NUMERIC` (40): RSI-14, MACD/Signal/Hist, Bollinger Upper/Mid/Lower/Bandwidth/%B, ATR-14 & ATR%, EMA-9/21/50/200 & spreads, 1h/4h/24h realized volatility, OBV & OBV momentum, rolling 24h VWAP ratio, volume z-score, Fear & Greed value/lags/change/7d mean, 52-week low/high ratios, multi-horizon returns, and candle ratios.
  - `DUMMIES` (57 across 6 sets): `hour_of_day` (24), `day_of_week` (7), `month` (12), causal trailing-quantile `volatility_regime_bins` (4), `sentiment_regime_dummies` (5), and `symbol` (5).
- **EDA Notebook:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) audits warmup NaNs, class balance per asset/year/regime, and Pearson feature correlations against `TO_PREDICT`.

---

## 6. Modeling, Calibration, and Test Discipline

Full protocol details are frozen in [reports/test_protocol.md](reports/test_protocol.md).

1. **Embargoed Chronological Splits:** Drops `16` bars (4 hours) before the `2025-01-01` and `2026-01-01` split boundaries so forward 4h labels never bleed across splits.
2. **Naive & Linear Baselines:**
   - `SymbolBaseRateBaseline`: per-symbol training positive rate.
   - `VolatilityOnlyBaseline`: `LogisticRegression` on volatility features + symbol dummies to detect whether AUC is merely volatility clustering.
   - `LogisticRegression`: `SimpleImputer` + `StandardScaler` + L2 logistic model tuned over `C in {0.01, 0.1, 1.0}`.
3. **Tree & Deep Models:** `DecisionTreeClassifier`, `RandomForestClassifier`, hyperparameter-tuned `XGBClassifier` (Optuna TPE or `RandomizedSearchCV` + `TimeSeriesSplit`), and optional PyTorch `CryptoLSTMClassifier` over 16-bar per-symbol windows.
4. **Refit & Calibration:** After hyperparameter selection and early stopping on 2025 Validation, final tabular models refit on `Train + Validation` with fixed hyperparameters and tree count. Validation predictions fit a 1D Platt calibrator (`pred_prob_calibrated`), and monthly signal rates are audited for threshold drift (`check_threshold_drift`).
5. **Test Guard:** Evaluating `--period test` requires `--confirm-frozen` in both `main.py` and `python -m src.simulator`.

---

## 7. Simulation Realism and Controls

- **Vectorized Screening (`sim1_*`, `sim2_*`):** Retained for rapid diagnostics and explicitly labeled as capacity-unconstrained (sums every signal bar without concurrency caps).
- **Exact Iterative Portfolio (`run_exact_simulation`):**
  - Signal on bar `t` close enters at **next bar `open[t+1]`** plus `slippage_bps` (default `2.0 bps` per side; sensitivity grid `0, 2, 5, 10 bps` reported).
  - Enforces `$10,000` starting capital, max `3` concurrent positions (max 1 per symbol), probability-scaled slot sizing with capital reinvestment, `0.10%` fee per side, conservative intrabar `2.0%` Stop-Loss (checked before `4.0%` Take-Profit), and `16-bar` timeout.
  - Reports time-weighted **Average Exposure %**, **Return per Unit of Exposure**, **Base Rate & Lift**, **Top-Decile Precision & Median Return**, and **95% UTC-Day Block-Bootstrap Confidence Intervals** for ROC-AUC and Sharpe Ratio.

---

## 8. Limits and Methodological Caveats

1. **Single Out-of-Sample Test Window:** Only one `2026+` test segment exists; performance in a different macro cycle (e.g., prolonged multi-year crypto winter or regulatory shock) is unmeasured.
2. **Correlated Universe & Overlapping Labels:** The five pairs share strong BTC market beta, and adjacent 16-bar (`4h`) targets overlap by up to 15 bars. Effective independent sample size is far smaller than raw row count, which is why day-level block bootstrapping is used instead of i.i.d. standard errors.
3. **Universe Survivorship Bias:** Five hindsight-chosen 2026 top assets overstate historical viability compared to an uncurated 2020 exchange listing universe.
4. **Execution Approximations:** Even with `open[t+1]` entry, `2 bps` slippage, and SL-before-TP tie-breaking, intrabar 15m OHLC simulations cannot model order-book depth during flash crashes or Binance API latency/downtime. Fee calculations assume a `0.10%` spot tier.
5. **Unbalanced / Uncalibrated Raw Scores:** Tree and boosted models use `class_weight="balanced"` / `scale_pos_weight`, shifting raw probabilities upward. Fixed thresholds (e.g., `> 0.65`) can experience signal-rate drift across regimes; inspect `threshold_drift` and `pred_prob_calibrated` before acting on any run.
6. **Bear-Market Test Window:** BTC fell about 46% in the 2026 test period, so a strategy that does not trade looks good in comparison. The comparison says nothing about performance in other regimes.
7. **Limited Search:** Only the 4-hour, +0.5% target (plus two validation-only alternatives), one feature set and a small set of models and thresholds were evaluated. A negative result here is not evidence that no edge exists elsewhere.
8. **Threshold Drift Observed:** The `prob >= 0.55` baseline rule produced 0 signals on validation and 2,145 on test after the Train+Validation refit, so fixed probability cut-offs are not stable across periods.

---

## 9. Two-Regime Reproduction and Automation

### Setup (Python 3.12 on Pop!_OS / Ubuntu Linux or Windows)

```bash
git clone https://github.com/Infrixxx/Aegis-Alpha.git
cd Aegis-Alpha
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
# Optional: pip install -r requirements-optional.txt  (adds PyTorch LSTM, Playwright, ReportLab)
cp .env.example .env
```

### Preflight Source and Gap Check

```bash
python -m src.check_sources
```

### Regime A: Offline Mode (Fast Peer-Review Reproduction)

```bash
# Default validation evaluation (no live API calls; uses local DB or data/offline_snapshot.parquet)
python main.py --mode offline --train --skip-lstm

# Download a hosted Parquet snapshot via Google Drive (with PAR1 validation & optional SHA-256)
python main.py --mode offline \
  --offline-url "https://drive.google.com/uc?id=<FILE_ID>" \
  --offline-path data/offline_snapshot.parquet \
  --train

# Evaluate frozen 2026 test period (requires explicit protocol acknowledgment)
python main.py --mode offline --period test --confirm-frozen
```

### Regime B: Online & Cron Update Modes

```bash
# Full initial backfill + training + offline snapshot export
python main.py --mode online --train --export-offline-snapshot

# Lightweight 15-minute cron execution (sync -> freshness check -> score newest closed bars -> stateful DRY-RUN)
python main.py --mode update

# Binance Spot Testnet execution (requires BINANCE_API_KEY/SECRET and BINANCE_TESTNET=true in .env)
python main.py --mode update --execute-orders

# Live trading is double-locked: requires BINANCE_TESTNET=false, ALLOW_LIVE_TRADING=true, AND:
python main.py --mode update --execute-orders --i-understand-live
```

### Pop!_OS / Linux Cron Schedule (`crontab -e`)

```cron
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# 15-minute lightweight update (runs at :01, :16, :31, :46 past each hour; no backtest spam)
1,16,31,46 * * * * cd /home/$USER/Aegis-Alpha && /home/$USER/Aegis-Alpha/.venv/bin/python main.py --mode update >> /home/$USER/Aegis-Alpha/logs/cron_update.log 2>&1

# Weekly Sunday 02:00 UTC full sync, model retraining, and snapshot export
0 2 * * 0 cd /home/$USER/Aegis-Alpha && /home/$USER/Aegis-Alpha/.venv/bin/python main.py --mode online --train --export-offline-snapshot >> /home/$USER/Aegis-Alpha/logs/cron_retrain.log 2>&1
```

### Docker Execution (`python:3.12-slim`)

`.dockerignore` excludes `.env`, `data/`, `.git/`, and binary weights so secrets and large databases are never baked into image layers.

```bash
docker build -t aegis-alpha:latest .

docker run --rm --env-file .env \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  aegis-alpha:latest python main.py --mode offline --train --skip-lstm
```

### Running Tests

```bash
pytest -v
```

---

## 10. Repository Structure

```text
Aegis-Alpha/
|-- .dockerignore                  # Excludes .env, data/, models/*.joblib|pt, logs/
|-- .env.example                   # Env template (DATA_DIR, ALLOW_LIVE_TRADING, keys)
|-- .github/workflows/ci.yml       # Python 3.12 CI: syntax, ASCII check, pytest, preflight
|-- .gitignore                     # Excludes data/, .env, *.db*, heavy binary weights
|-- Dockerfile                     # Non-root python:3.12-slim runtime image
|-- README.md                      # Project overview, methodology, limits & quickstart
|-- main.py                        # Testable CLI (--mode offline | online | update)
|-- pyproject.toml                 # Pytest configuration
|-- requirements.txt               # Pinned core dependencies
|-- requirements-optional.txt      # Optional torch, playwright, reportlab
|-- docs/
|   |-- features.md                # Full 40 NUMERIC + 57 DUMMIES feature dictionary
|   `-- Aegis_Alpha_User_Guide.pdf # Beginner-friendly illustrated manual
|-- notebooks/
|   |-- 01_eda.ipynb               # Target distributions, NaN audit & correlations
|   `-- 02_workflow_runner.ipynb   # End-to-end modular runner
|-- reports/
|   |-- test_protocol.md           # Frozen evaluation protocol prior to test runs
|   |-- model_metadata.json        # Model metrics, drift audit, tuning details
|   `-- simulation_report_*.json   # Validation and frozen test simulation results
|-- scripts/
|   |-- generate_guide_pdf.py      # Reproducible generator for the beginner PDF manual
|   `-- target_check.py            # Validation-only check of direction / excess-return targets
|-- src/
|   |-- __init__.py
|   |-- broker.py                  # Stateful spot broker (open_positions.json, exits, live guard)
|   |-- check_sources.py           # Preflight API, credential, freshness & gap checks
|   |-- config.py                  # Env-driven DATA_DIR/MODELS_DIR/STATE_DIR & constants
|   |-- data_fetcher.py            # ccxt 15m OHLCV + Fear & Greed + freshness/gap audits
|   |-- features.py                # Causal features, next-open target & dummy sets
|   |-- notifier.py                # Redacted Telegram alerts, daily digest & failure alerts
|   |-- simulator.py               # Next-open exact sim, controls, benchmarks, bootstrap CIs
|   `-- train.py                   # Embargoed splits, baselines, XGBoost/LSTM, Platt & refit
`-- tests/
    |-- conftest.py                # Seeded synthetic OHLCV & Fear & Greed fixtures
    |-- test_broker_and_notifier.py
    |-- test_data_fetcher.py
    |-- test_features.py           # Includes look-ahead invariance & next-open target tests
    |-- test_main_and_preflight.py
    |-- test_simulator.py          # Next-open, SL-before-TP, max-3 slot & benchmark tests
    `-- test_train.py              # Embargo, baselines, calibration & rule gate tests
```
