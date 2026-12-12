"""Shared synthetic market-data fixtures for Aegis Alpha pytest suite."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.config import TIMEFRAME_MS
from src.data_fetcher import epoch_ms_to_iso, parse_iso_to_ms


def make_ohlcv_panel(
    bars: int = 320,
    symbols: Sequence[str] = ("BTC/USDT", "ETH/USDT", "SOL/USDT"),
    start_iso: str = "2025-11-01T00:00:00Z",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic multi-symbol 15m OHLCV panel for tests."""
    rng = np.random.default_rng(seed)
    start_ms = parse_iso_to_ms(start_iso)
    timestamps = [start_ms + i * TIMEFRAME_MS for i in range(bars)]

    rows: list[dict[str, object]] = []
    base_prices = {"BTC/USDT": 62000.0, "ETH/USDT": 3100.0, "SOL/USDT": 175.0}
    for sym in symbols:
        base_px = base_prices.get(sym, 100.0)
        rets = rng.normal(0.0002, 0.0045, size=bars)
        closes = base_px * np.cumprod(1.0 + rets)
        for i, ts in enumerate(timestamps):
            c = float(closes[i])
            o = float(closes[i - 1]) if i > 0 else c
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.0025))))
            l = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.0025))))
            v = float(rng.uniform(80.0, 450.0))
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": ts,
                    "datetime_utc": epoch_ms_to_iso(ts),
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                }
            )
    return pd.DataFrame(rows)


def make_fear_greed_series(
    df_ohlcv: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic daily Crypto Fear & Greed rows covering df_ohlcv dates."""
    rng = np.random.default_rng(seed)
    dates = sorted(
        set(pd.to_datetime(df_ohlcv["datetime_utc"], utc=True).dt.strftime("%Y-%m-%d"))
    )
    rows: list[dict[str, object]] = []
    for d in dates:
        val = int(rng.integers(15, 75))
        rows.append(
            {
                "timestamp": parse_iso_to_ms(f"{d}T00:00:00Z"),
                "date_utc": d,
                "value": val,
                "classification": "Fear" if val < 45 else "Neutral",
                "source": "synthetic_test",
            }
        )
    return pd.DataFrame(rows)
