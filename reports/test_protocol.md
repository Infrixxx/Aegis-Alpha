# Aegis Alpha Frozen Test Protocol

**Status:** Frozen prior to out-of-sample 2026 evaluation (`--confirm-frozen` required).

## 1. Chronological Splits and Embargo
- **Train:** `2020-01-01T00:00:00Z` through `2024-12-31T23:59:59Z` minus `16` bars (4 hours) embargo before boundary.
- **Validation:** `2025-01-01T00:00:00Z` through `2025-12-31T23:59:59Z` minus `16` bars (4 hours) embargo before boundary.
- **Test (Frozen):** `2026-01-01T00:00:00Z` to present.
- **Target (`TO_PREDICT`):** `is_positive_growth_4h = 1` if `(close[t+16] / open[t+1]) - 1 >= 0.005`, else `0`.

## 2. Candidate Models and Naive Baselines
- **Naive Baselines:**
  1. `symbol_base_rate`: Training positive class rate per symbol.
  2. `volatility_only`: `LogisticRegression` on `vol_1h`, `vol_4h`, `vol_24h`, `atr_pct_14`, `bb_bandwidth`, and symbol dummies.
- **Linear Baseline:**
  3. `logistic_regression`: `SimpleImputer(median)` + `StandardScaler` + `LogisticRegression` (`C in {0.01, 0.1, 1.0}` tuned on Validation).
- **Tree & Sequence Models:**
  4. `decision_tree`: `DecisionTreeClassifier(max_depth=10, min_samples_leaf=50)`.
  5. `random_forest`: `RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=50)`.
  6. `xgboost_tuned`: `XGBClassifier` tuned via Optuna TPE (12 trials) or `RandomizedSearchCV` on Validation; refitted on `Train + Validation` using the best iteration count from Validation early stopping.
  7. `lstm` (optional via `--skip-lstm`): 2-layer PyTorch `CryptoLSTMClassifier` on 16-bar standardized sequences.
- **Ensemble & Calibration:** `pred_prob_ensemble = 0.65 * P(XGB) + 0.35 * P(LSTM)` (or `P(XGB)` if LSTM skipped), calibrated via 1D Platt scaling fit on Validation.

## 3. Fixed Strategy and Control Rules
- **Primary Decision Rule (`pred_custom_rule`):** `pred_prob_ensemble > 0.65` AND `fg_value < 45` AND `volatility_regime != "extreme"` AND `rsi_14 < 70`.
- **Execution Assumptions:** Enter at next bar open (`open[t+1]`), `0.10%` fee per side, `2.0 bps` slippage per side (`0, 2, 5, 10 bps` sensitivity reported), max `3` concurrent positions (max 1 per symbol), confidence-scaled slot sizing, `2.0%` Stop-Loss (checked before TP), `4.0%` Take-Profit, `16-bar` timeout.
- **Controls:** `ctrl_no_gates_050`, `ctrl_prob_only_065`, `ctrl_no_fg`, `ctrl_no_vol`, `ctrl_no_rsi`, `ctrl_random_matched`.
- **Benchmarks:** `BTC/USDT` Buy-and-Hold, `5-Coin Equal-Weight Basket`, `USDT Cash`.

## 4. Reporting Measures
- Classification: ROC-AUC (+ 95% UTC-day block-bootstrap CI), Base Rate, Precision, Lift, Top-Decile Precision & Median Return, Monthly Signal-Rate Drift.
- Portfolio: Total Return, CAGR, Annualized Sharpe (+ 95% bootstrap CI), Max Drawdown, Average Exposure %, Return per Unit of Exposure, Win Rate, Profit Factor.
- The best single cell across any parameter grid must NOT be retroactively substituted as the headline strategy.
