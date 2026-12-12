"""Vectorized and exact iterative trading simulations plus diagnostic analytics.

Phase 4 module for Aegis Alpha (upgraded execution realism & controls):
- Vectorized screening simulations (sim1_gross_rev/sim1_net_rev and sim2_*),
  explicitly labeled as capacity-unconstrained quick screens.
- Exact iterative portfolio simulation using DataFrame.itertuples():
  * Enters on the NEXT bar open (open[t+1]) after a signal on bar t close
  * Applies configurable round-trip slippage (slippage_bps) + 0.1% fee per side
  * $10,000 starting capital with dynamic capital reinvestment
  * Max 3 concurrent open positions (max 1 per symbol)
  * Dynamic position sizing scaled by prediction probability
  * Strict 2% Stop-Loss / 4% Take-Profit (SL checked before TP conservatively)
    and 16-bar (4h) horizon timeout
  * Reports time-weighted portfolio exposure and return per unit of exposure
- Benchmarks: BTC/USDT Buy-and-Hold, Equal-Weight 5-Coin Basket, and USDT Cash.
- Control strategies, gate ablations, slippage sensitivity, top-decile ranking
  metrics, and UTC-day block-bootstrap confidence intervals for AUC and Sharpe.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SLIPPAGE_BPS,
    INITIAL_CAPITAL,
    MAX_CONCURRENT_POSITIONS,
    MODELS_DIR,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
    TRADING_FEE_RATE,
    configure_logging,
)
from src.features import TARGET_COL, TARGET_HORIZON_BARS, load_dataframe

logger = logging.getLogger("aegis_alpha.simulator")


@dataclass
class OpenPosition:
    """State of an active long spot position during exact iterative simulation."""

    symbol: str
    entry_timestamp: int
    entry_datetime: str
    entry_price: float
    quantity: float
    entry_notional: float
    entry_fee: float
    stop_loss_price: float
    take_profit_price: float
    entry_prob: float
    sentiment_regime: str
    volatility_regime: str
    bars_held: int = 0


def run_vectorized_simulations(
    df: pd.DataFrame,
    unit_investment: float = 100.0,
    fee_rate: float = TRADING_FEE_RATE,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    baseline_col: str = "pred_baseline",
    custom_col: str = "pred_custom_rule",
    return_col: str = "future_return_4h",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run vectorized screening simulations (sim1_* and sim2_*).

    Note: Vectorized simulations are quick, capacity-unconstrained screens that
    sum every signal bar without enforcing concurrency or cash caps.
    """
    out = df.copy()
    round_trip_cost = 2.0 * (fee_rate + (slippage_bps / 10000.0))
    fwd_ret = out[return_col].fillna(0.0).astype(float)

    sig1 = out[baseline_col].fillna(0).astype(int)
    sig2 = out[custom_col].fillna(0).astype(int)

    out["sim1_gross_rev"] = sig1 * unit_investment * fwd_ret
    out["sim1_net_rev"] = sig1 * unit_investment * (fwd_ret - round_trip_cost)

    out["sim2_gross_rev"] = sig2 * unit_investment * fwd_ret
    out["sim2_net_rev"] = sig2 * unit_investment * (fwd_ret - round_trip_cost)

    out["sim1_cum_net_rev"] = out["sim1_net_rev"].cumsum()
    out["sim2_cum_net_rev"] = out["sim2_net_rev"].cumsum()

    def _summarize(sig_col: str, gross_col: str, net_col: str) -> dict[str, Any]:
        active = out[out[sig_col] == 1]
        n_trades = int(len(active))
        if n_trades == 0:
            return {
                "signals": 0,
                "win_rate": 0.0,
                "gross_pnl_usd": 0.0,
                "net_pnl_usd": 0.0,
                "avg_net_return_pct": 0.0,
                "profit_factor": 0.0,
            }
        gross_pnl = float(active[gross_col].sum())
        net_pnl = float(active[net_col].sum())
        wins = active[active[net_col] > 0.0][net_col].sum()
        losses = abs(active[active[net_col] < 0.0][net_col].sum())
        profit_factor = float(wins / losses) if losses > 0 else 999.0
        return {
            "signals": n_trades,
            "win_rate": round(float((active[net_col] > 0.0).mean()), 5),
            "gross_pnl_usd": round(gross_pnl, 2),
            "net_pnl_usd": round(net_pnl, 2),
            "avg_net_return_pct": round(float(net_pnl / (n_trades * unit_investment) * 100.0), 4),
            "profit_factor": round(profit_factor, 4) if np.isfinite(profit_factor) else 999.0,
        }

    summary = {
        "note": "Quick capacity-unconstrained screen; sums every signal bar without concurrency limits.",
        "unit_investment_usd": unit_investment,
        "round_trip_cost_rate": round(round_trip_cost, 6),
        "slippage_bps": slippage_bps,
        "sim1_baseline": _summarize(baseline_col, "sim1_gross_rev", "sim1_net_rev"),
        "sim2_custom_rule": _summarize(custom_col, "sim2_gross_rev", "sim2_net_rev"),
    }
    return out, summary


def _compute_confidence_scale(prob: float) -> float:
    """Scale position allocation smoothly by model probability in [0.35, 1.00]."""
    raw = (prob - 0.50) / 0.35
    return float(np.clip(raw, 0.35, 1.00))


def run_exact_simulation(
    df: pd.DataFrame,
    signal_col: str = "pred_custom_rule",
    prob_col: str = "pred_prob_ensemble",
    initial_capital: float = INITIAL_CAPITAL,
    max_concurrent_positions: int = MAX_CONCURRENT_POSITIONS,
    fee_rate: float = TRADING_FEE_RATE,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    stop_loss_pct: float = STOP_LOSS_PCT,
    take_profit_pct: float = TAKE_PROFIT_PCT,
    max_holding_bars: int = TARGET_HORIZON_BARS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Exact event-driven iterative portfolio simulation via DataFrame.itertuples().

    Execution order at each timestamp step:
    1. A signal detected at bar t close is queued for the NEXT bar (t+1) open.
    2. At bar t+1, previously open positions are checked first for intrabar
       Stop-Loss, Take-Profit, or Horizon Timeout (SL checked before TP).
    3. Queued entries from bar t enter at bar t+1's open price + slippage, then
       bar t+1's high/low is checked for immediate intrabar SL/TP triggers.
    4. Any new signals on bar t+1 close are queued for bar t+2 open.
    """
    required_cols = [
        "timestamp",
        "datetime_utc",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        signal_col,
        prob_col,
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Exact simulation missing required columns: {missing}")

    work = df.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    if "sentiment_regime" not in work.columns:
        work["sentiment_regime"] = "unknown"
    if "volatility_regime" not in work.columns:
        work["volatility_regime"] = "unknown"

    sim_cols = [
        "timestamp",
        "datetime_utc",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        signal_col,
        prob_col,
        "sentiment_regime",
        "volatility_regime",
    ]
    iter_df = work[sim_cols].rename(
        columns={signal_col: "sim_signal", prob_col: "sim_prob"}
    )

    slip_frac = slippage_bps / 10000.0
    cash = float(initial_capital)
    open_positions: dict[str, OpenPosition] = {}
    last_known_price: dict[str, float] = {}
    closed_trades: list[dict[str, Any]] = []
    equity_records: list[dict[str, Any]] = []
    total_fees_paid = 0.0

    # Pending signals from timestamp t queued to fill at timestamp t+1 open
    queued_signals: dict[str, dict[str, Any]] = {}
    current_ts: int | None = None
    current_dt_utc: str = ""
    current_bar_rows: list[Any] = []

    def _mark_to_market_equity() -> float:
        mtm = cash
        for sym, pos in open_positions.items():
            px = last_known_price.get(sym, pos.entry_price)
            mtm += pos.quantity * px
        return mtm

    def _invested_value() -> float:
        total = 0.0
        for sym, pos in open_positions.items():
            px = last_known_price.get(sym, pos.entry_price)
            total += pos.quantity * px
        return total

    def _close_position(
        pos: OpenPosition,
        raw_exit_price: float,
        exit_ts: int,
        exit_dt: str,
        exit_reason: str,
    ) -> None:
        nonlocal cash, total_fees_paid
        exec_exit_price = max(1e-12, raw_exit_price * (1.0 - slip_frac))
        gross_proceeds = pos.quantity * exec_exit_price
        exit_fee = gross_proceeds * fee_rate
        net_proceeds = gross_proceeds - exit_fee
        cash += net_proceeds
        total_fees_paid += exit_fee

        gross_pnl = gross_proceeds - pos.entry_notional
        net_pnl = net_proceeds - (pos.entry_notional + pos.entry_fee)
        return_pct = net_pnl / (pos.entry_notional + pos.entry_fee)

        closed_trades.append(
            {
                "symbol": pos.symbol,
                "entry_timestamp": pos.entry_timestamp,
                "entry_datetime_utc": pos.entry_datetime,
                "exit_timestamp": exit_ts,
                "exit_datetime_utc": exit_dt,
                "entry_price": pos.entry_price,
                "exit_price": exec_exit_price,
                "quantity": pos.quantity,
                "entry_notional": pos.entry_notional,
                "entry_prob": pos.entry_prob,
                "bars_held": pos.bars_held,
                "exit_reason": exit_reason,
                "gross_pnl_usd": gross_pnl,
                "fees_usd": pos.entry_fee + exit_fee,
                "net_pnl_usd": net_pnl,
                "net_return_pct": return_pct,
                "sentiment_regime": pos.sentiment_regime,
                "volatility_regime": pos.volatility_regime,
            }
        )

    def _process_timestamp_group(ts_val: int, dt_val: str, rows: list[Any]) -> None:
        nonlocal cash, total_fees_paid, queued_signals
        rows_by_sym = {str(r.symbol): r for r in rows}

        # Update closing prices only after checking entries/exits cleanly
        # Step 1: Manage existing open positions from prior bars
        for r in rows:
            sym = str(r.symbol)
            if sym not in open_positions:
                continue
            pos = open_positions[sym]
            pos.bars_held += 1

            hit_sl = float(r.low) <= pos.stop_loss_price
            hit_tp = float(r.high) >= pos.take_profit_price

            if hit_sl:
                _close_position(pos, pos.stop_loss_price, ts_val, dt_val, "STOP_LOSS")
                del open_positions[sym]
            elif hit_tp:
                _close_position(pos, pos.take_profit_price, ts_val, dt_val, "TAKE_PROFIT")
                del open_positions[sym]
            elif pos.bars_held >= max_holding_bars:
                _close_position(pos, float(r.close), ts_val, dt_val, "HORIZON_TIMEOUT")
                del open_positions[sym]

        # Step 2: Fill queued signals from bar t at bar t+1 OPEN price
        if queued_signals and len(open_positions) < max_concurrent_positions:
            ordered_queued = sorted(
                queued_signals.values(), key=lambda item: item["prob"], reverse=True
            )
            for q in ordered_queued:
                if len(open_positions) >= max_concurrent_positions:
                    break
                sym = q["symbol"]
                if sym in open_positions or sym not in rows_by_sym:
                    continue

                bar_row = rows_by_sym[sym]
                raw_open = float(bar_row.open)
                if raw_open <= 0.0:
                    continue
                exec_entry_price = raw_open * (1.0 + slip_frac)

                portfolio_equity = _mark_to_market_equity()
                base_slot = portfolio_equity / float(max_concurrent_positions)
                scale = _compute_confidence_scale(float(q["prob"]))
                target_spend = base_slot * scale

                max_affordable_notional = cash / (1.0 + fee_rate)
                entry_notional = min(target_spend, max_affordable_notional)
                if entry_notional < 10.0:
                    continue

                entry_fee = entry_notional * fee_rate
                quantity = entry_notional / exec_entry_price
                cash -= entry_notional + entry_fee
                total_fees_paid += entry_fee

                pos = OpenPosition(
                    symbol=sym,
                    entry_timestamp=ts_val,
                    entry_datetime=dt_val,
                    entry_price=exec_entry_price,
                    quantity=quantity,
                    entry_notional=entry_notional,
                    entry_fee=entry_fee,
                    stop_loss_price=exec_entry_price * (1.0 - stop_loss_pct),
                    take_profit_price=exec_entry_price * (1.0 + take_profit_pct),
                    entry_prob=float(q["prob"]),
                    sentiment_regime=q["sentiment_regime"],
                    volatility_regime=q["volatility_regime"],
                    bars_held=1,
                )

                # Check intrabar SL/TP on the entry bar itself (SL checked first conservatively)
                if float(bar_row.low) <= pos.stop_loss_price:
                    _close_position(pos, pos.stop_loss_price, ts_val, dt_val, "STOP_LOSS")
                elif float(bar_row.high) >= pos.take_profit_price:
                    _close_position(pos, pos.take_profit_price, ts_val, dt_val, "TAKE_PROFIT")
                elif pos.bars_held >= max_holding_bars:
                    _close_position(pos, float(bar_row.close), ts_val, dt_val, "HORIZON_TIMEOUT")
                else:
                    open_positions[sym] = pos

        # Step 3: Record mark-to-market at bar close and queue signals for NEXT bar open
        next_queued: dict[str, dict[str, Any]] = {}
        for r in rows:
            sym = str(r.symbol)
            last_known_price[sym] = float(r.close)
            if int(r.sim_signal) == 1 and sym not in open_positions:
                next_queued[sym] = {
                    "symbol": sym,
                    "prob": float(r.sim_prob),
                    "sentiment_regime": str(r.sentiment_regime),
                    "volatility_regime": str(r.volatility_regime),
                }
        queued_signals = next_queued

        equity_val = _mark_to_market_equity()
        invested_val = _invested_value()
        equity_records.append(
            {
                "timestamp": ts_val,
                "datetime_utc": dt_val,
                "cash": cash,
                "equity": equity_val,
                "open_positions": len(open_positions),
                "exposure_ratio": (invested_val / equity_val) if equity_val > 0 else 0.0,
            }
        )

    for row in iter_df.itertuples(index=False):
        row_ts = int(row.timestamp)
        row_dt = str(row.datetime_utc)
        if current_ts is not None and row_ts != current_ts:
            _process_timestamp_group(current_ts, current_dt_utc, current_bar_rows)
            current_bar_rows = []
        current_ts = row_ts
        current_dt_utc = row_dt
        current_bar_rows.append(row)

    if current_ts is not None and current_bar_rows:
        _process_timestamp_group(current_ts, current_dt_utc, current_bar_rows)
        for sym in list(open_positions.keys()):
            pos = open_positions.pop(sym)
            final_px = last_known_price.get(sym, pos.entry_price)
            _close_position(pos, final_px, current_ts, current_dt_utc, "END_OF_SIMULATION")
        if equity_records:
            equity_records[-1]["cash"] = cash
            equity_records[-1]["equity"] = cash
            equity_records[-1]["open_positions"] = 0
            equity_records[-1]["exposure_ratio"] = 0.0

    trades_df = pd.DataFrame(closed_trades)
    equity_df = pd.DataFrame(equity_records)
    if not equity_df.empty:
        equity_df["datetime"] = pd.to_datetime(equity_df["datetime_utc"], utc=True)

    metrics = compute_performance_metrics(
        equity_df=equity_df,
        trades_df=trades_df,
        initial_capital=initial_capital,
        total_fees_paid=total_fees_paid,
    )
    metrics["slippage_bps"] = slippage_bps
    metrics["entry_timing"] = "next_bar_open"
    return trades_df, equity_df, metrics


def compute_performance_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame | None = None,
    initial_capital: float = INITIAL_CAPITAL,
    total_fees_paid: float = 0.0,
    default_exposure_pct: float = 0.0,
) -> dict[str, Any]:
    """Compute CAGR, Sharpe Ratio, Max Drawdown, 30d Rolling Returns, and exposure."""
    if equity_df.empty:
        return {
            "initial_capital": initial_capital,
            "final_equity": initial_capital,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_open_positions": 0.0,
            "avg_exposure_pct": default_exposure_pct,
            "return_per_unit_exposure_pct": 0.0,
            "rolling_30d_return_mean_pct": 0.0,
            "rolling_30d_return_min_pct": 0.0,
            "rolling_30d_return_max_pct": 0.0,
            "rolling_30d_positive_pct": 0.0,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_fees_usd": 0.0,
            "exit_reasons": {},
        }

    eq = equity_df.sort_values("datetime").copy().set_index("datetime")
    final_equity = float(eq["equity"].iloc[-1])
    total_return = (final_equity / initial_capital) - 1.0

    elapsed_days = max((eq.index[-1] - eq.index[0]).total_seconds() / 86400.0, 1.0)
    years = elapsed_days / 365.25
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) if (final_equity > 0.0 and years > 0.0) else -1.0

    daily_eq = eq["equity"].resample("1D").last().ffill().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = (
        float((daily_ret.mean() / daily_ret.std(ddof=1)) * np.sqrt(365.0))
        if (len(daily_ret) > 1 and float(daily_ret.std(ddof=1)) > 0.0)
        else 0.0
    )

    running_max = eq["equity"].cummax()
    drawdown = (eq["equity"] / running_max) - 1.0
    max_drawdown = float(drawdown.min())

    if "exposure_ratio" in eq.columns:
        avg_exposure_pct = float(eq["exposure_ratio"].mean() * 100.0)
    else:
        avg_exposure_pct = float(default_exposure_pct)

    avg_open_pos = float(eq["open_positions"].mean()) if "open_positions" in eq.columns else 0.0
    ret_per_exposure = (
        (total_return * 100.0) / (avg_exposure_pct / 100.0)
        if avg_exposure_pct > 1e-6
        else 0.0
    )

    rolling_window = 30 if len(daily_eq) > 30 else max(min(len(daily_eq) - 1, 7), 1)
    rolling_ret = daily_eq.pct_change(rolling_window).dropna()
    if len(rolling_ret) > 0:
        roll_mean = float(rolling_ret.mean() * 100.0)
        roll_min = float(rolling_ret.min() * 100.0)
        roll_max = float(rolling_ret.max() * 100.0)
        roll_pos = float((rolling_ret > 0.0).mean() * 100.0)
    else:
        roll_mean = roll_min = roll_max = float(total_return * 100.0)
        roll_pos = 100.0 if total_return > 0.0 else 0.0

    metrics: dict[str, Any] = {
        "initial_capital": round(float(initial_capital), 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(float(total_return * 100.0), 3),
        "cagr_pct": round(float(cagr * 100.0), 3),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(float(max_drawdown * 100.0), 3),
        "avg_open_positions": round(avg_open_pos, 3),
        "avg_exposure_pct": round(avg_exposure_pct, 2),
        "return_per_unit_exposure_pct": round(ret_per_exposure, 3),
        "rolling_window_days": int(rolling_window),
        "rolling_30d_return_mean_pct": round(roll_mean, 3),
        "rolling_30d_return_min_pct": round(roll_min, 3),
        "rolling_30d_return_max_pct": round(roll_max, 3),
        "rolling_30d_positive_pct": round(roll_pos, 2),
        "elapsed_days": round(elapsed_days, 2),
        "total_fees_usd": round(float(total_fees_paid), 2),
    }

    if trades_df is not None and not trades_df.empty:
        wins = trades_df[trades_df["net_pnl_usd"] > 0.0]["net_pnl_usd"].sum()
        losses = abs(trades_df[trades_df["net_pnl_usd"] < 0.0]["net_pnl_usd"].sum())
        pf = float(wins / losses) if losses > 0 else 999.0
        metrics.update(
            {
                "total_trades": int(len(trades_df)),
                "win_rate_pct": round(float((trades_df["net_pnl_usd"] > 0.0).mean() * 100.0), 2),
                "profit_factor": round(pf, 4),
                "avg_trade_pnl_usd": round(float(trades_df["net_pnl_usd"].mean()), 2),
                "exit_reasons": {
                    str(k): int(v) for k, v in trades_df["exit_reason"].value_counts().items()
                },
            }
        )
    else:
        metrics.update(
            {
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "avg_trade_pnl_usd": 0.0,
                "exit_reasons": {},
            }
        )

    return metrics


def compute_btc_benchmark(
    df: pd.DataFrame,
    benchmark_symbol: str = "BTC/USDT",
    initial_capital: float = INITIAL_CAPITAL,
    fee_rate: float = TRADING_FEE_RATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute BTC/USDT Buy-and-Hold benchmark equity curve and metrics."""
    btc = df[df["symbol"] == benchmark_symbol].sort_values("timestamp").copy()
    if btc.empty:
        first_sym = str(df["symbol"].iloc[0])
        btc = df[df["symbol"] == first_sym].sort_values("timestamp").copy()
        benchmark_symbol = first_sym

    entry_price = float(btc["open"].iloc[0])
    qty = (initial_capital * (1.0 - fee_rate)) / entry_price
    btc["equity"] = qty * btc["close"].astype(float)
    btc["datetime"] = pd.to_datetime(btc["datetime_utc"], utc=True)

    bench_eq = btc[["timestamp", "datetime_utc", "datetime", "equity"]].copy()
    metrics = compute_performance_metrics(
        equity_df=bench_eq,
        trades_df=None,
        initial_capital=initial_capital,
        total_fees_paid=initial_capital * fee_rate,
        default_exposure_pct=100.0,
    )
    metrics["benchmark_symbol"] = benchmark_symbol
    return bench_eq, metrics


def compute_equal_weight_basket_benchmark(
    df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
    fee_rate: float = TRADING_FEE_RATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute equal-weight buy-and-hold basket benchmark across all symbols."""
    ordered = df.sort_values(["timestamp", "symbol"]).copy()
    symbols = sorted(ordered["symbol"].unique())
    if not symbols:
        return pd.DataFrame(), compute_performance_metrics(pd.DataFrame(), initial_capital=initial_capital)

    alloc_per_sym = (initial_capital * (1.0 - fee_rate)) / float(len(symbols))
    quantities: dict[str, float] = {}
    for sym in symbols:
        first_open = float(ordered[ordered["symbol"] == sym]["open"].iloc[0])
        quantities[sym] = alloc_per_sym / max(first_open, 1e-12)

    piv = ordered.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last").ffill().bfill()
    equity_series = sum(piv[sym] * quantities[sym] for sym in symbols)
    dt_map = ordered.drop_duplicates("timestamp").set_index("timestamp")["datetime_utc"]

    basket_eq = pd.DataFrame(
        {
            "timestamp": piv.index.astype(np.int64),
            "datetime_utc": dt_map.reindex(piv.index).to_numpy(),
            "equity": equity_series.to_numpy(dtype=float),
        }
    )
    basket_eq["datetime"] = pd.to_datetime(basket_eq["datetime_utc"], utc=True)

    metrics = compute_performance_metrics(
        equity_df=basket_eq,
        trades_df=None,
        initial_capital=initial_capital,
        total_fees_paid=initial_capital * fee_rate,
        default_exposure_pct=100.0,
    )
    metrics["benchmark_symbol"] = f"EW_BASKET_{len(symbols)}"
    return basket_eq, metrics


def compute_usdt_cash_benchmark(
    df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    """Compute 0% risk-free USDT cash baseline over the evaluation window."""
    ordered = df.drop_duplicates("timestamp").sort_values("timestamp")
    if ordered.empty:
        return compute_performance_metrics(pd.DataFrame(), initial_capital=initial_capital)
    cash_eq = pd.DataFrame(
        {
            "timestamp": ordered["timestamp"].to_numpy(),
            "datetime_utc": ordered["datetime_utc"].to_numpy(),
            "equity": np.full(len(ordered), float(initial_capital)),
        }
    )
    cash_eq["datetime"] = pd.to_datetime(cash_eq["datetime_utc"], utc=True)
    metrics = compute_performance_metrics(
        equity_df=cash_eq,
        trades_df=None,
        initial_capital=initial_capital,
        total_fees_paid=0.0,
        default_exposure_pct=0.0,
    )
    metrics["benchmark_symbol"] = "USDT_CASH"
    return metrics


def run_slippage_sensitivity(
    df: pd.DataFrame,
    slippage_grid: Sequence[float] = (0.0, 2.0, 5.0, 10.0),
    signal_col: str = "pred_custom_rule",
    prob_col: str = "pred_prob_ensemble",
) -> list[dict[str, Any]]:
    """Evaluate exact simulation sensitivity across a slippage_bps grid."""
    rows: list[dict[str, Any]] = []
    for bps in slippage_grid:
        _, _, m = run_exact_simulation(
            df,
            signal_col=signal_col,
            prob_col=prob_col,
            slippage_bps=float(bps),
        )
        rows.append(
            {
                "slippage_bps": float(bps),
                "final_equity": m["final_equity"],
                "total_return_pct": m["total_return_pct"],
                "sharpe_ratio": m["sharpe_ratio"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "total_trades": m["total_trades"],
            }
        )
    return rows


def run_control_strategies(
    df: pd.DataFrame,
    prob_col: str = "pred_prob_ensemble",
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run ablation and control strategies to isolate model and gate contributions."""
    work = df.copy()
    dt = pd.to_datetime(work["datetime_utc"], utc=True)
    work["_ym"] = dt.dt.strftime("%Y-%m")
    base_rate = float(work[TARGET_COL].mean()) if TARGET_COL in work.columns else 0.0

    prob_gt_050 = work[prob_col] > 0.50
    prob_gt_065 = work[prob_col] > 0.65
    fg_ok = work["fg_value"] < 45.0
    vol_ok = work["volatility_regime"] != "extreme"
    rsi_ok = work["rsi_14"] < 70.0

    work["ctrl_no_gates_050"] = prob_gt_050.astype(int)
    work["ctrl_prob_only_065"] = prob_gt_065.astype(int)
    work["ctrl_no_fg"] = (prob_gt_065 & vol_ok & rsi_ok).astype(int)
    work["ctrl_no_vol"] = (prob_gt_065 & fg_ok & rsi_ok).astype(int)
    work["ctrl_no_rsi"] = (prob_gt_065 & fg_ok & vol_ok).astype(int)
    work["ctrl_full_custom"] = (prob_gt_065 & fg_ok & vol_ok & rsi_ok).astype(int)

    # Random-entry control matched to the exact per-month signal count of ctrl_full_custom
    rng = np.random.default_rng(seed)
    rand_sig = np.zeros(len(work), dtype=int)
    for _, grp in work.groupby("_ym"):
        k = int(grp["ctrl_full_custom"].sum())
        if k > 0:
            chosen = rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False)
            rand_sig[chosen] = 1
    work["ctrl_random_matched"] = rand_sig

    control_cols = [
        "ctrl_no_gates_050",
        "ctrl_prob_only_065",
        "ctrl_no_fg",
        "ctrl_no_vol",
        "ctrl_no_rsi",
        "ctrl_full_custom",
        "ctrl_random_matched",
    ]

    results: dict[str, dict[str, Any]] = {}
    for col in control_cols:
        active = work[work[col] == 1]
        n_sig = int(len(active))
        prec = float(active[TARGET_COL].mean()) if (n_sig > 0 and TARGET_COL in work.columns) else 0.0
        lift = (prec / base_rate) if base_rate > 0 else 0.0
        _, _, exact_m = run_exact_simulation(
            work,
            signal_col=col,
            prob_col=prob_col,
            slippage_bps=slippage_bps,
        )
        results[col] = {
            "signals": n_sig,
            "base_rate": round(base_rate, 5),
            "precision": round(prec, 5),
            "lift": round(lift, 3),
            "exact_return_pct": exact_m["total_return_pct"],
            "exact_sharpe": exact_m["sharpe_ratio"],
            "exact_max_dd_pct": exact_m["max_drawdown_pct"],
            "avg_exposure_pct": exact_m["avg_exposure_pct"],
            "exact_trades": exact_m["total_trades"],
        }
    return results


def compute_top_decile_metrics(
    df: pd.DataFrame,
    prob_col: str = "pred_prob_ensemble",
    top_share: float = 0.10,
) -> dict[str, Any]:
    """Evaluate precision, lift, and median forward return on the top decile of scores."""
    if df.empty or TARGET_COL not in df.columns:
        return {"overall": {}, "by_month": []}

    work = df.copy()
    work["year_month"] = pd.to_datetime(work["datetime_utc"], utc=True).dt.strftime("%Y-%m")
    cutoff = float(work[prob_col].quantile(1.0 - top_share))
    top_df = work[work[prob_col] >= cutoff]

    base_rate = float(work[TARGET_COL].mean())
    top_prec = float(top_df[TARGET_COL].mean()) if len(top_df) > 0 else 0.0
    med_ret = float(top_df["future_return_4h"].median()) if ("future_return_4h" in top_df.columns and len(top_df) > 0) else 0.0

    monthly_rows: list[dict[str, Any]] = []
    for ym, grp in work.groupby("year_month", sort=True):
        m_cut = float(grp[prob_col].quantile(1.0 - top_share))
        m_top = grp[grp[prob_col] >= m_cut]
        m_base = float(grp[TARGET_COL].mean())
        m_prec = float(m_top[TARGET_COL].mean()) if len(m_top) > 0 else 0.0
        m_med = float(m_top["future_return_4h"].median()) if ("future_return_4h" in m_top.columns and len(m_top) > 0) else 0.0
        monthly_rows.append(
            {
                "year_month": str(ym),
                "rows": int(len(grp)),
                "top_decile_count": int(len(m_top)),
                "base_rate": round(m_base, 5),
                "top_decile_precision": round(m_prec, 5),
                "lift": round(m_prec / m_base, 3) if m_base > 0 else 0.0,
                "median_fwd_return_4h": round(m_med, 5),
            }
        )

    return {
        "top_share": top_share,
        "prob_cutoff": round(cutoff, 5),
        "overall": {
            "count": int(len(top_df)),
            "base_rate": round(base_rate, 5),
            "precision": round(top_prec, 5),
            "lift": round(top_prec / base_rate, 3) if base_rate > 0 else 0.0,
            "median_fwd_return_4h": round(med_ret, 5),
        },
        "by_month": monthly_rows,
    }


def compute_block_bootstrap_ci(
    df: pd.DataFrame,
    equity_df: pd.DataFrame,
    prob_col: str = "pred_prob_ensemble",
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute UTC-day block-bootstrap 95% confidence intervals for AUC and Sharpe."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}

    if not df.empty and TARGET_COL in df.columns and prob_col in df.columns:
        work = df[[ "datetime_utc", TARGET_COL, prob_col ]].dropna().copy()
        work["date_utc"] = work["datetime_utc"].astype(str).str.slice(0, 10)
        day_groups = [grp[[TARGET_COL, prob_col]].to_numpy() for _, grp in work.groupby("date_utc")]
        if len(day_groups) >= 5:
            aucs: list[float] = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(day_groups), size=len(day_groups))
                sample = np.vstack([day_groups[i] for i in idx])
                y_t = sample[:, 0].astype(int)
                y_p = sample[:, 1].astype(float)
                if len(np.unique(y_t)) > 1:
                    aucs.append(float(roc_auc_score(y_t, y_p)))
            if aucs:
                out["roc_auc_ci_95"] = [
                    round(float(np.percentile(aucs, 2.5)), 5),
                    round(float(np.percentile(aucs, 97.5)), 5),
                ]
                out["roc_auc_boot_mean"] = round(float(np.mean(aucs)), 5)

    if not equity_df.empty and "equity" in equity_df.columns:
        eq = equity_df.sort_values("datetime").set_index("datetime")
        daily_eq = eq["equity"].resample("1D").last().ffill().dropna()
        daily_ret = daily_eq.pct_change().dropna().to_numpy(dtype=float)
        if len(daily_ret) >= 5:
            sharpes: list[float] = []
            for _ in range(n_boot):
                sample_r = rng.choice(daily_ret, size=len(daily_ret), replace=True)
                std = float(np.std(sample_r, ddof=1))
                sharpes.append(float((np.mean(sample_r) / std) * np.sqrt(365.0)) if std > 0 else 0.0)
            out["sharpe_ci_95"] = [
                round(float(np.percentile(sharpes, 2.5)), 4),
                round(float(np.percentile(sharpes, 97.5)), 4),
            ]
            out["sharpe_boot_mean"] = round(float(np.mean(sharpes)), 4)

    out["n_boot"] = int(n_boot)
    return out


def run_diagnostics(
    df_sim: pd.DataFrame,
    trades_df: pd.DataFrame,
    signal_col: str = "pred_custom_rule",
    baseline_col: str = "pred_baseline",
    net_rev_col: str = "sim2_net_rev",
) -> dict[str, Any]:
    """Slice precision, base rate, lift, and PnL by ticker, month, sentiment, and vol."""
    work = df_sim.copy()
    dt = pd.to_datetime(work["datetime_utc"], utc=True)
    work["year_month"] = dt.dt.strftime("%Y-%m")

    def _slice_table(group_col: str) -> list[dict[str, Any]]:
        if group_col not in work.columns:
            return []
        rows: list[dict[str, Any]] = []
        for grp_val, grp in work.groupby(group_col, sort=True):
            preds = grp[grp[signal_col] == 1]
            n_sig = int(len(preds))
            base_rate = float(grp[TARGET_COL].mean()) if TARGET_COL in grp.columns else 0.0
            precision = float(preds[TARGET_COL].mean()) if (n_sig > 0 and TARGET_COL in preds.columns) else 0.0
            lift = (precision / base_rate) if base_rate > 0 else 0.0
            vec_net = float(preds[net_rev_col].sum()) if (n_sig > 0 and net_rev_col in preds.columns) else 0.0

            exact_pnl = 0.0
            exact_trades = 0
            exact_win_rate = 0.0
            if not trades_df.empty:
                if group_col == "year_month":
                    t_slice = trades_df[
                        trades_df["entry_datetime_utc"].str.slice(0, 7) == str(grp_val)
                    ]
                elif group_col in trades_df.columns:
                    t_slice = trades_df[trades_df[group_col] == grp_val]
                else:
                    t_slice = pd.DataFrame()
                if not t_slice.empty:
                    exact_trades = int(len(t_slice))
                    exact_pnl = float(t_slice["net_pnl_usd"].sum())
                    exact_win_rate = float((t_slice["net_pnl_usd"] > 0.0).mean())

            rows.append(
                {
                    group_col: str(grp_val),
                    "total_bars": int(len(grp)),
                    "signals": n_sig,
                    "signal_rate": round(n_sig / max(len(grp), 1), 5),
                    "base_rate": round(base_rate, 4),
                    "precision": round(precision, 4),
                    "lift": round(lift, 3),
                    "vector_net_pnl_usd": round(vec_net, 2),
                    "exact_trades": exact_trades,
                    "exact_win_rate": round(exact_win_rate, 4),
                    "exact_net_pnl_usd": round(exact_pnl, 2),
                }
            )
        return rows

    fp_debug: dict[str, Any] = {}
    if TARGET_COL in work.columns:
        base_signals = work[work[baseline_col] == 1]
        custom_signals = work[work[signal_col] == 1]

        base_fp = int((base_signals[TARGET_COL] == 0).sum())
        custom_fp = int((custom_signals[TARGET_COL] == 0).sum())
        custom_tp = int((custom_signals[TARGET_COL] == 1).sum())
        base_rate_all = float(work[TARGET_COL].mean())

        fp_reduction_pct = ((base_fp - custom_fp) / base_fp * 100.0) if base_fp > 0 else 0.0

        diagnostic_features = [
            c
            for c in ["rsi_14", "atr_pct_14", "vol_24h", "ema_50_200_ratio", "vwap_ratio", "fg_value"]
            if c in work.columns
        ]
        tp_rows = base_signals[base_signals[TARGET_COL] == 1]
        fp_rows = base_signals[base_signals[TARGET_COL] == 0]
        feature_deltas: dict[str, dict[str, float]] = {}
        for feat in diagnostic_features:
            tp_mean = float(tp_rows[feat].mean()) if len(tp_rows) > 0 else 0.0
            fp_mean = float(fp_rows[feat].mean()) if len(fp_rows) > 0 else 0.0
            feature_deltas[feat] = {
                "tp_mean": round(tp_mean, 5),
                "fp_mean": round(fp_mean, 5),
                "fp_minus_tp": round(fp_mean - tp_mean, 5),
            }

        base_prec = float(base_signals[TARGET_COL].mean()) if len(base_signals) > 0 else 0.0
        cust_prec = float(custom_signals[TARGET_COL].mean()) if len(custom_signals) > 0 else 0.0
        fp_debug = {
            "base_rate": round(base_rate_all, 4),
            "baseline_signals": int(len(base_signals)),
            "baseline_false_positives": base_fp,
            "baseline_precision": round(base_prec, 4),
            "baseline_lift": round(base_prec / base_rate_all, 3) if base_rate_all > 0 else 0.0,
            "custom_signals": int(len(custom_signals)),
            "custom_true_positives": custom_tp,
            "custom_false_positives": custom_fp,
            "custom_precision": round(cust_prec, 4),
            "custom_lift": round(cust_prec / base_rate_all, 3) if base_rate_all > 0 else 0.0,
            "false_positive_reduction_pct": round(fp_reduction_pct, 2),
            "fp_vs_tp_feature_profile": feature_deltas,
        }

    return {
        "by_ticker": _slice_table("symbol"),
        "by_month": _slice_table("year_month"),
        "by_sentiment_regime": _slice_table("sentiment_regime"),
        "by_volatility_regime": _slice_table("volatility_regime"),
        "false_positive_debugging": fp_debug,
    }


def format_simulation_report(
    vec_summary: dict[str, Any],
    exact_metrics: dict[str, Any],
    bench_metrics: dict[str, Any],
    basket_metrics: dict[str, Any] | None = None,
) -> str:
    """Render a clean ASCII comparison table for console logging and notebooks."""
    s1 = vec_summary["sim1_baseline"]
    s2 = vec_summary["sim2_custom_rule"]
    lines = [
        "==========================================================================================",
        "AEGIS ALPHA - SIMULATION & BENCHMARK PERFORMANCE SUMMARY",
        "==========================================================================================",
        "VECTORIZED SCREENING ($100 unit; capacity-unconstrained - overstates deployable capacity)",
        f"  Sim 1 (Baseline Rule) : signals={s1['signals']:,} | win_rate={s1['win_rate']*100:.2f}% | "
        f"gross=${s1['gross_pnl_usd']:,.2f} | net=${s1['net_pnl_usd']:,.2f} | PF={s1['profit_factor']:.2f}",
        f"  Sim 2 (Custom Rule)   : signals={s2['signals']:,} | win_rate={s2['win_rate']*100:.2f}% | "
        f"gross=${s2['gross_pnl_usd']:,.2f} | net=${s2['net_pnl_usd']:,.2f} | PF={s2['profit_factor']:.2f}",
        "------------------------------------------------------------------------------------------",
        f"{'Metric':<30} | {'Exact Strategy':>16} | {'BTC Buy-Hold':>16} | {'5-Coin Basket':>16}",
        "------------------------------------------------------------------------------------------",
    ]
    bm = basket_metrics or {
        "initial_capital": 10000.0,
        "final_equity": 0.0,
        "total_return_pct": 0.0,
        "cagr_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "avg_exposure_pct": 100.0,
        "rolling_30d_return_mean_pct": 0.0,
        "total_fees_usd": 0.0,
    }
    lines.extend(
        [
            f"{'Initial Capital (USD)':<30} | {exact_metrics['initial_capital']:>16,.2f} | {bench_metrics['initial_capital']:>16,.2f} | {bm['initial_capital']:>16,.2f}",
            f"{'Final Equity (USD)':<30} | {exact_metrics['final_equity']:>16,.2f} | {bench_metrics['final_equity']:>16,.2f} | {bm['final_equity']:>16,.2f}",
            f"{'Total Return (%)':<30} | {exact_metrics['total_return_pct']:>15.2f}% | {bench_metrics['total_return_pct']:>15.2f}% | {bm['total_return_pct']:>15.2f}%",
            f"{'CAGR (%)':<30} | {exact_metrics['cagr_pct']:>15.2f}% | {bench_metrics['cagr_pct']:>15.2f}% | {bm['cagr_pct']:>15.2f}%",
            f"{'Sharpe Ratio (Annualized)':<30} | {exact_metrics['sharpe_ratio']:>16.3f} | {bench_metrics['sharpe_ratio']:>16.3f} | {bm['sharpe_ratio']:>16.3f}",
            f"{'Max Drawdown (%)':<30} | {exact_metrics['max_drawdown_pct']:>15.2f}% | {bench_metrics['max_drawdown_pct']:>15.2f}% | {bm['max_drawdown_pct']:>15.2f}%",
            f"{'Avg Exposure (%)':<30} | {exact_metrics['avg_exposure_pct']:>15.2f}% | {bench_metrics['avg_exposure_pct']:>15.2f}% | {bm['avg_exposure_pct']:>15.2f}%",
            f"{'Return / Unit Exposure (%)':<30} | {exact_metrics['return_per_unit_exposure_pct']:>15.2f}% | {bench_metrics['return_per_unit_exposure_pct']:>15.2f}% | {bm['return_per_unit_exposure_pct']:>15.2f}%",
            f"{'Rolling 30d Mean Return (%)':<30} | {exact_metrics['rolling_30d_return_mean_pct']:>15.2f}% | {bench_metrics['rolling_30d_return_mean_pct']:>15.2f}% | {bm['rolling_30d_return_mean_pct']:>15.2f}%",
            f"{'Total Closed Trades':<30} | {exact_metrics['total_trades']:>16,} | {'1 (Hold)':>16} | {'5 (Hold)':>16}",
            f"{'Win Rate (%)':<30} | {exact_metrics['win_rate_pct']:>15.2f}% | {'N/A':>16} | {'N/A':>16}",
            f"{'Total Fees Paid (USD)':<30} | {exact_metrics['total_fees_usd']:>16,.2f} | {bench_metrics['total_fees_usd']:>16,.2f} | {bm['total_fees_usd']:>16,.2f}",
            "==========================================================================================",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI for running simulations on saved predictions."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Run Aegis Alpha trading simulations.")
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=MODELS_DIR / "predictions_test.parquet",
        help="Path to predictions Parquet/CSV file.",
    )
    parser.add_argument(
        "--period",
        choices=["validation", "test"],
        default="test",
        help="Evaluation period label.",
    )
    parser.add_argument(
        "--confirm-frozen",
        action="store_true",
        help="Required acknowledgment when evaluating the frozen test period.",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=DEFAULT_SLIPPAGE_BPS,
        help="Per-side slippage in basis points (default: 2.0).",
    )
    args = parser.parse_args(argv)

    if args.period == "test" and not args.confirm_frozen:
        raise SystemExit(
            "Refusing to run test-period simulation without --confirm-frozen. "
            "Review reports/test_protocol.md before opening the frozen 2026 test set."
        )

    df_pred = load_dataframe(args.predictions_path)
    df_vec, vec_summary = run_vectorized_simulations(df_pred, slippage_bps=args.slippage_bps)
    trades_df, equity_df, exact_metrics = run_exact_simulation(
        df_vec, slippage_bps=args.slippage_bps
    )
    _, btc_metrics = compute_btc_benchmark(df_vec)
    _, basket_metrics = compute_equal_weight_basket_benchmark(df_vec)
    print(format_simulation_report(vec_summary, exact_metrics, btc_metrics, basket_metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
