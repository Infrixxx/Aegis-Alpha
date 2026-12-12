# Aegis Alpha Feature Dictionary

All feature lists are exported programmatically in [src/features.py](../src/features.py) as `TO_PREDICT`, `NUMERIC`, `DUMMIES`, and `FEATURE_COLS`. Indicators are computed strictly per symbol in chronological order using `pandas_ta` (with deterministic vectorized Pandas fallbacks). No backward-filling (`bfill`) is used anywhere in feature construction; `tests/test_features.py::test_features_ignore_the_future` verifies that mutating future prices, volumes, or sentiment leaves all past features bit-for-bit identical.

## Target Contract (`TO_PREDICT`)

| Column | Type | Definition |
| :--- | :--- | :--- |
| `is_positive_growth_4h` | `int` (0/1) | `1` when `(close[t+16] / open[t+1]) - 1.0 >= 0.005`, else `0`. Entry uses the next bar open (`open[t+1]`) so the target aligns with tradeable execution. |

## Continuous Features (`NUMERIC` - 40 Features)

| Category | Feature Name | Definition / Formula |
| :--- | :--- | :--- |
| Momentum (`pandas_ta`) | `rsi_14` | 14-period Relative Strength Index |
| Momentum (`pandas_ta`) | `macd` | MACD line (EMA 12 minus EMA 26) |
| Momentum (`pandas_ta`) | `macd_signal` | 9-period EMA signal line of MACD |
| Momentum (`pandas_ta`) | `macd_hist` | MACD histogram (`macd - macd_signal`) |
| Volatility Bands (`pandas_ta`) | `bb_upper` | 20-period Bollinger Band Upper (`+2.0` std) |
| Volatility Bands (`pandas_ta`) | `bb_mid` | 20-period Bollinger Band Mid (SMA 20) |
| Volatility Bands (`pandas_ta`) | `bb_lower` | 20-period Bollinger Band Lower (`-2.0` std) |
| Volatility Bands | `bb_bandwidth` | Normalized band width: `(bb_upper - bb_lower) / bb_mid` |
| Volatility Bands | `bb_percent_b` | Relative band position: `(close - bb_lower) / (bb_upper - bb_lower)` |
| Volatility (`pandas_ta`) | `atr_14` | 14-period Average True Range |
| Volatility | `atr_pct_14` | Price-normalized ATR: `atr_14 / close` |
| Trend EMAs (`pandas_ta`) | `ema_9`, `ema_21`, `ema_50`, `ema_200` | 9, 21, 50, and 200-bar Exponential Moving Averages |
| Trend Spreads | `ema_9_21_ratio`, `ema_50_200_ratio` | Short-term (`ema_9 / ema_21 - 1`) and macro (`ema_50 / ema_200 - 1`) trend spreads |
| Mean Reversion | `close_to_ema_50`, `close_to_ema_200` | Distance from medium and macro trend anchors |
| Realized Volatility | `vol_1h`, `vol_4h`, `vol_24h` | Rolling log-return standard deviation over 4, 16, and 96 bars |
| Volume Flow (`pandas_ta`) | `obv` | On-Balance Volume cumulative flow |
| Volume Flow | `obv_momentum_24h` | 24h OBV change scaled by 24h mean absolute OBV |
| Liquidity Anchor | `vwap_ratio` | `close / rolling_24h_vwap` (typical price weighted by 96-bar volume) |
| Volume Anomaly | `volume_zscore_24h` | Standardized 15m volume vs. trailing 24h mean and std |
| Sentiment (Alt Data) | `fg_value` | Daily Crypto Fear & Greed Index (0-100) joined on UTC date (causal forward-fill only) |
| Sentiment Lags | `fg_value_lag_1d`, `fg_value_lag_3d`, `fg_value_lag_7d` | 1-day, 3-day, and 7-day lagged Fear & Greed Index |
| Sentiment Dynamics | `fg_change_1d`, `fg_rolling_7d_mean` | 1-day sentiment delta and 7-day rolling sentiment mean |
| Macro Price Position | `price_to_52w_low`, `price_to_52w_high` | Ratio of `close` to trailing 52-week (35,040-bar) low and high |
| Multi-Horizon Returns | `ret_15m`, `ret_1h`, `ret_4h`, `ret_24h` | Trailing 1, 4, 16, and 96-bar percentage returns |
| Candle Microstructure | `candle_body_pct`, `candle_range_pct` | `(close - open) / open` and `(high - low) / close` |

## Transformation and Dummy Feature Sets (`DUMMIES` - 6 Sets, 57 Indicators)

| Set | Columns | Construction |
| :--- | :--- | :--- |
| 1. `hour_of_day` | `hour_0` .. `hour_23` (24 cols) | UTC hour one-hot encoding capturing Asian/EU/US session liquidity shifts |
| 2. `day_of_week` | `dow_0` .. `dow_6` (7 cols) | Weekday vs. weekend regime encoding |
| 3. `month` | `month_1` .. `month_12` (12 cols) | Calendar seasonality indicators |
| 4. `volatility_regime_bins` | `vol_regime_low`, `vol_regime_normal`, `vol_regime_high`, `vol_regime_extreme` (4 cols) | Causal trailing 30-day rolling quantile bins (`<=25%`, `25-75%`, `75-90%`, `>=90%`) |
| 5. `sentiment_regime_dummies` | `sent_regime_extreme_fear`, `sent_regime_fear`, `sent_regime_neutral`, `sent_regime_greed`, `sent_regime_extreme_greed` (5 cols) | Standard Alternative.me Fear & Greed classification bins |
| 6. `symbol` | `sym_btc_usdt` .. `sym_ada_usdt` (5 cols) | Asset-level fixed effects for cross-sectional modeling |
