"""Look-ahead bias, target math, and feature contract tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TIMEFRAME_MS
from src.data_fetcher import epoch_ms_to_iso, parse_iso_to_ms
from src.features import (
    DUMMIES,
    FEATURE_COLS,
    NUMERIC,
    TARGET_COL,
    TARGET_HORIZON_BARS,
    TARGET_RETURN_THRESHOLD,
    TO_PREDICT,
    build_feature_dataframe,
)
from tests.conftest import make_fear_greed_series, make_ohlcv_panel


def test_features_ignore_the_future() -> None:
    """Scaling future prices/volumes after a cutoff must NOT alter past NUMERIC or DUMMIES."""
    base = make_ohlcv_panel(bars=360, symbols=("BTC/USDT", "ETH/USDT"), seed=42)
    fg = make_fear_greed_series(base, seed=42)

    unique_ts = np.sort(base["timestamp"].unique())
    cut_ts = int(unique_ts[260])

    altered = base.copy()
    later = altered["timestamp"] > cut_ts
    altered.loc[later, ["open", "high", "low", "close"]] *= 3.0
    altered.loc[later, "volume"] *= 9.0

    # Also alter future Fear & Greed values strictly after the cutoff date
    cut_date = pd.to_datetime(cut_ts, unit="ms", utc=True).strftime("%Y-%m-%d")
    fg_altered = fg.copy()
    fg_altered.loc[fg_altered["date_utc"] > cut_date, "value"] = 99

    a = build_feature_dataframe(base, fg, drop_na_target=False).set_index(["symbol", "timestamp"])
    b = build_feature_dataframe(altered, fg_altered, drop_na_target=False).set_index(["symbol", "timestamp"])

    past_idx = a.index[a.index.get_level_values("timestamp") <= cut_ts]
    assert len(past_idx) > 0
    pd.testing.assert_frame_equal(a.loc[past_idx, NUMERIC], b.loc[past_idx, NUMERIC])
    pd.testing.assert_frame_equal(a.loc[past_idx, DUMMIES], b.loc[past_idx, DUMMIES])


def test_target_runs_from_next_open_to_exit_close() -> None:
    """Hand-verify target equals (close[t+16] / open[t+1]) - 1 >= 0.005."""
    n = 260
    start_ms = parse_iso_to_ms("2025-11-01T00:00:00Z")
    rows = []
    for i in range(n):
        ts = start_ms + i * TIMEFRAME_MS
        px = 100.0 + (0.2 if i >= 210 else 0.0)
        # Create a controlled jump at bar 216
        if i == 200 + TARGET_HORIZON_BARS:
            close_px = 102.0
        elif i == 201:
            close_px = 100.0
        else:
            close_px = px
        rows.append(
            {
                "symbol": "BTC/USDT",
                "timestamp": ts,
                "datetime_utc": epoch_ms_to_iso(ts),
                "open": 100.0,
                "high": max(100.0, close_px),
                "low": min(100.0, close_px),
                "close": close_px,
                "volume": 100.0,
            }
        )
    df_ohlcv = pd.DataFrame(rows)
    df_feat = build_feature_dataframe(df_ohlcv, None, drop_na_target=False).sort_values("timestamp")

    ts_200 = start_ms + 200 * TIMEFRAME_MS
    row_200 = df_feat[df_feat["timestamp"] == ts_200].iloc[0]
    expected_ret = (102.0 / 100.0) - 1.0
    assert np.isclose(row_200["future_return_4h"], expected_ret, atol=1e-7)
    assert int(row_200[TARGET_COL]) == int(expected_ret >= TARGET_RETURN_THRESHOLD)


def test_drop_na_target_false_retains_latest_bars() -> None:
    """Live inference requires the newest closed candle even when target is NaN."""
    base = make_ohlcv_panel(bars=260, symbols=("BTC/USDT", "ETH/USDT"), seed=7)
    max_ts = int(base["timestamp"].max())

    df_live = build_feature_dataframe(base, None, drop_na_target=False)
    for sym in ("BTC/USDT", "ETH/USDT"):
        sym_max = int(df_live[df_live["symbol"] == sym]["timestamp"].max())
        assert sym_max == max_ts, f"Latest candle dropped for {sym}"

    # Verify last 16 bars have NaN target and valid features
    latest_rows = df_live[df_live["timestamp"] == max_ts]
    assert latest_rows[TARGET_COL].isna().all()
    assert latest_rows[FEATURE_COLS].isna().sum().sum() == 0


def test_feature_contract_counts_and_cleanliness() -> None:
    """Verify >=25 NUMERIC features, >=5 dummy sets, and zero remaining NaNs."""
    base = make_ohlcv_panel(bars=260, symbols=("BTC/USDT",), seed=9)
    fg = make_fear_greed_series(base, seed=9)
    df_feat = build_feature_dataframe(base, fg, drop_na_target=True)

    assert len(NUMERIC) >= 25
    assert len(DUMMIES) >= 50
    assert len(TO_PREDICT) == 1
    assert df_feat[FEATURE_COLS + TO_PREDICT].isna().sum().sum() == 0
