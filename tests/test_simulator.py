"""Exact iterative simulator, next-open fill, SL/TP tie-break, and benchmark tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TIMEFRAME_MS
from src.data_fetcher import epoch_ms_to_iso, parse_iso_to_ms
from src.simulator import (
    compute_btc_benchmark,
    compute_equal_weight_basket_benchmark,
    compute_usdt_cash_benchmark,
    run_exact_simulation,
    run_vectorized_simulations,
)


def _bar(sym: str, ts: int, o: float, h: float, l: float, c: float, sig: int, prob: float = 0.70) -> dict[str, object]:
    return {
        "symbol": sym,
        "timestamp": ts,
        "datetime_utc": epoch_ms_to_iso(ts),
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "pred_custom_rule": sig,
        "pred_baseline": sig,
        "pred_prob_ensemble": prob,
        "future_return_4h": 0.01,
    }


def test_entry_uses_next_bar_open_not_signal_bar() -> None:
    """Signal on bar 0 must fill at bar 1 open (+ slippage), never bar 0 close."""
    t0 = parse_iso_to_ms("2026-01-01T00:00:00Z")
    df = pd.DataFrame(
        [
            _bar("BTC/USDT", t0, 100.0, 101.0, 99.0, 100.0, sig=1, prob=0.85),
            _bar("BTC/USDT", t0 + TIMEFRAME_MS, 105.0, 106.0, 104.0, 105.5, sig=0, prob=0.40),
            _bar("BTC/USDT", t0 + 2 * TIMEFRAME_MS, 105.5, 111.0, 105.0, 110.0, sig=0, prob=0.40),
        ]
    )
    trades, _, metrics = run_exact_simulation(
        df,
        initial_capital=10000.0,
        max_concurrent_positions=1,
        fee_rate=0.001,
        slippage_bps=0.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        max_holding_bars=16,
    )
    assert len(trades) == 1
    assert np.isclose(trades.iloc[0]["entry_price"], 105.0, atol=1e-6)
    assert trades.iloc[0]["entry_timestamp"] == t0 + TIMEFRAME_MS
    assert trades.iloc[0]["exit_reason"] == "TAKE_PROFIT"
    assert np.isclose(trades.iloc[0]["exit_price"], 105.0 * 1.04, atol=1e-6)
    assert metrics["entry_timing"] == "next_bar_open"


def test_stop_loss_wins_when_bar_touches_both_sl_and_tp() -> None:
    """Conservative intrabar tie-breaker: Stop-Loss executes before Take-Profit."""
    t0 = parse_iso_to_ms("2026-01-01T00:00:00Z")
    df = pd.DataFrame(
        [
            _bar("ETH/USDT", t0, 100.0, 100.5, 99.5, 100.0, sig=1, prob=0.85),
            # Bar 1 opens at 100.0 and touches BOTH 97.0 (< 98 SL) and 106.0 (> 104 TP)
            _bar("ETH/USDT", t0 + TIMEFRAME_MS, 100.0, 106.0, 97.0, 102.0, sig=0, prob=0.40),
        ]
    )
    trades, _, _ = run_exact_simulation(
        df,
        initial_capital=10000.0,
        max_concurrent_positions=1,
        fee_rate=0.001,
        slippage_bps=0.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
    )
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "STOP_LOSS"
    assert np.isclose(trades.iloc[0]["exit_price"], 98.0, atol=1e-6)


def test_position_limit_and_duplicate_symbols_respected() -> None:
    """Enforce max 3 concurrent positions and no duplicate open position per symbol."""
    t0 = parse_iso_to_ms("2026-01-01T00:00:00Z")
    t1 = t0 + TIMEFRAME_MS
    t2 = t0 + 2 * TIMEFRAME_MS

    rows = []
    for sym, prob in [
        ("BTC/USDT", 0.90),
        ("ETH/USDT", 0.85),
        ("SOL/USDT", 0.80),
        ("BNB/USDT", 0.75),
    ]:
        rows.append(_bar(sym, t0, 100.0, 100.5, 99.5, 100.0, sig=1, prob=prob))
        # Also fire repeat signal on bar 1 for BTC/USDT
        rows.append(_bar(sym, t1, 100.0, 100.5, 99.5, 100.0, sig=1 if sym == "BTC/USDT" else 0, prob=prob))
        rows.append(_bar(sym, t2, 100.0, 100.5, 99.5, 100.0, sig=0, prob=0.40))

    df = pd.DataFrame(rows)
    trades, eq, _ = run_exact_simulation(
        df,
        initial_capital=10000.0,
        max_concurrent_positions=3,
        fee_rate=0.001,
        slippage_bps=0.0,
    )
    assert eq["open_positions"].max() <= 3
    # BNB (lowest prob 0.75) should not enter because 3 slots were full; BTC should only enter once
    assert len(trades) == 3
    assert set(trades["symbol"]) == {"BTC/USDT", "ETH/USDT", "SOL/USDT"}
    assert (trades["exit_reason"] == "END_OF_SIMULATION").all()


def test_vectorized_sim_and_benchmarks() -> None:
    """Verify sim1/sim2 vectorized columns and BTC/Basket/Cash benchmarks."""
    t0 = parse_iso_to_ms("2026-01-01T00:00:00Z")
    rows = []
    for i in range(10):
        ts = t0 + i * TIMEFRAME_MS
        rows.append(_bar("BTC/USDT", ts, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, sig=1 if i == 0 else 0))
        rows.append(_bar("ETH/USDT", ts, 50.0 + i, 51.0 + i, 49.0 + i, 50.5 + i, sig=1 if i == 0 else 0))
    df = pd.DataFrame(rows)
    df_vec, vec_sum = run_vectorized_simulations(df)
    for col in ("sim1_gross_rev", "sim1_net_rev", "sim2_gross_rev", "sim2_net_rev"):
        assert col in df_vec.columns
    assert "overstates" in vec_sum["note"].lower() or "unconstrained" in vec_sum["note"].lower()

    _, btc_m = compute_btc_benchmark(df_vec)
    _, basket_m = compute_equal_weight_basket_benchmark(df_vec)
    cash_m = compute_usdt_cash_benchmark(df_vec)
    assert btc_m["total_return_pct"] > 0.0
    assert basket_m["total_return_pct"] > btc_m["total_return_pct"] * 0.5
    assert cash_m["total_return_pct"] == 0.0
