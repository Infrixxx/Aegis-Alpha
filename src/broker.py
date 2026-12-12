"""Binance Spot Testnet and Dry-Run broker execution module for Aegis Alpha.

Phase 5 module (hardened):
- Persistent position state in data/state/open_positions.json, written atomically
  after every individual BUY or SELL order so mid-run crashes never lose track.
- Evaluates Stop-Loss, Take-Profit, and 16-bar (4h) horizon timeout exits on
  every cycle before opening new positions.
- Prevents duplicate buys for symbols already held and enforces max 3 slots.
- Double-gated live trading safety: requires BINANCE_TESTNET=false,
  ALLOW_LIVE_TRADING=true, AND explicit confirm_live=True (--i-understand-live).
- Redacts API credentials from all exception logs.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALLOW_LIVE_TRADING,
    BINANCE_API_KEY,
    BINANCE_API_SECRET,
    BINANCE_TESTNET,
    INITIAL_CAPITAL,
    MAX_CONCURRENT_POSITIONS,
    REQUEST_TIMEOUT_SEC,
    STATE_DIR,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
    TIMEFRAME_MS,
    TRADING_FEE_RATE,
)
from src.features import TARGET_HORIZON_BARS
from src.notifier import redact_secrets

logger = logging.getLogger("aegis_alpha.broker")


@dataclass
class OrderReceipt:
    """Standardized execution receipt returned by live, testnet, or dry-run orders."""

    order_id: str
    mode: str
    symbol: str
    side: str
    status: str
    price: float
    quantity: float
    notional_usd: float
    estimated_fee_usd: float
    stop_loss_price: float
    take_profit_price: float
    prediction_prob: float
    timestamp_utc: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BrokerPosition:
    """Persistent open spot position tracked across cron invocations."""

    symbol: str
    order_id: str
    mode: str
    entry_timestamp: int
    entry_datetime_utc: str
    exit_after_timestamp: int
    entry_price: float
    quantity: float
    notional_usd: float
    stop_loss_price: float
    take_profit_price: float
    prediction_prob: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BrokerPosition":
        return cls(
            symbol=str(payload["symbol"]),
            order_id=str(payload["order_id"]),
            mode=str(payload.get("mode", "DRY_RUN")),
            entry_timestamp=int(payload["entry_timestamp"]),
            entry_datetime_utc=str(payload["entry_datetime_utc"]),
            exit_after_timestamp=int(payload["exit_after_timestamp"]),
            entry_price=float(payload["entry_price"]),
            quantity=float(payload["quantity"]),
            notional_usd=float(payload["notional_usd"]),
            stop_loss_price=float(payload["stop_loss_price"]),
            take_profit_price=float(payload["take_profit_price"]),
            prediction_prob=float(payload.get("prediction_prob", 0.0)),
        )


class BinanceBroker:
    """Stateful spot order execution client supporting Testnet and Dry-Run fallback."""

    def __init__(
        self,
        api_key: str = BINANCE_API_KEY,
        api_secret: str = BINANCE_API_SECRET,
        testnet: bool = BINANCE_TESTNET,
        dry_run: bool = False,
        allow_live_trading: bool = ALLOW_LIVE_TRADING,
        confirm_live: bool = False,
        state_path: Path | None = None,
        exchange: Any | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip()
        self.testnet = testnet
        self.dry_run = dry_run or (exchange is None and not (self.api_key and self.api_secret))
        self.allow_live_trading = allow_live_trading
        self.confirm_live = confirm_live
        self.state_path = Path(state_path) if state_path else (STATE_DIR / "open_positions.json")
        self.exchange: Any = exchange

        if not self.dry_run and not self.testnet:
            if not (self.allow_live_trading and self.confirm_live):
                raise RuntimeError(
                    "Refusing to start BinanceBroker in LIVE trading mode. "
                    "Set BINANCE_TESTNET=true for Spot Testnet, or explicitly enable BOTH "
                    "ALLOW_LIVE_TRADING=true and --i-understand-live."
                )

        if self.dry_run:
            logger.info(
                "BinanceBroker initialized in DRY-RUN mode "
                "(BINANCE_API_KEY/BINANCE_API_SECRET not set or dry_run=True)."
            )
        elif self.exchange is None:
            self._init_ccxt_client()

    def _init_ccxt_client(self) -> None:
        try:
            import ccxt
        except ImportError:
            logger.warning("ccxt is not installed; falling back to DRY-RUN broker mode.")
            self.dry_run = True
            return

        self.exchange = ccxt.binance(
            {
                "apiKey": self.api_key,
                "secret": self.api_secret,
                "enableRateLimit": True,
                "timeout": REQUEST_TIMEOUT_SEC * 1000,
                "options": {"defaultType": "spot"},
            }
        )
        if self.testnet:
            self.exchange.set_sandbox_mode(True)
            logger.info("BinanceBroker initialized on Binance Spot TESTNET.")
        else:
            logger.warning("BinanceBroker initialized on LIVE Binance Spot exchange.")

    @property
    def mode_label(self) -> str:
        if self.dry_run:
            return "DRY_RUN"
        return "BINANCE_TESTNET" if self.testnet else "BINANCE_LIVE"

    def load_positions(self) -> dict[str, BrokerPosition]:
        """Load open positions from persistent JSON state."""
        if not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {
                    sym: BrokerPosition.from_dict(item)
                    for sym, item in raw.items()
                }
        except Exception as exc:
            logger.warning(
                "Failed to load broker state from %s (%s); starting empty.",
                self.state_path,
                redact_secrets(str(exc), self.api_key, self.api_secret),
            )
        return {}

    def save_positions(self, positions: dict[str, BrokerPosition]) -> None:
        """Atomically persist open positions after each individual order."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {sym: pos.to_dict() for sym, pos in sorted(positions.items())}
        fd, tmp_name = tempfile.mkstemp(
            prefix="positions_", suffix=".tmp", dir=str(self.state_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_name, self.state_path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

    def get_usdt_balance(self, default_equity: float = INITIAL_CAPITAL) -> float:
        """Return available USDT balance (or simulated cash in dry-run mode)."""
        if self.dry_run or self.exchange is None:
            positions = self.load_positions()
            locked = sum(p.notional_usd * (1.0 + TRADING_FEE_RATE) for p in positions.values())
            return max(0.0, float(default_equity) - locked)
        try:
            balance = self.exchange.fetch_balance()
            return float(balance.get("USDT", {}).get("free", 0.0))
        except Exception as exc:
            logger.warning(
                "Failed to query exchange balance (%s); using default equity.",
                redact_secrets(str(exc), self.api_key, self.api_secret),
            )
            return float(default_equity)

    def place_market_buy(
        self,
        symbol: str,
        notional_usd: float,
        reference_price: float,
        prediction_prob: float = 0.65,
        stop_loss_pct: float = STOP_LOSS_PCT,
        take_profit_pct: float = TAKE_PROFIT_PCT,
        reason: str = "ENTRY_SIGNAL",
    ) -> OrderReceipt:
        """Place a market BUY order (or log a simulated order in dry-run mode)."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if reference_price <= 0.0 or notional_usd <= 0.0:
            raise ValueError("reference_price and notional_usd must be strictly positive.")

        stop_loss_price = reference_price * (1.0 - stop_loss_pct)
        take_profit_price = reference_price * (1.0 + take_profit_pct)

        if self.dry_run or self.exchange is None:
            qty = notional_usd / reference_price
            receipt = OrderReceipt(
                order_id=f"SIM-{uuid.uuid4().hex[:10].upper()}",
                mode=self.mode_label,
                symbol=symbol,
                side="BUY",
                status="SIMULATED_FILLED",
                price=round(reference_price, 6),
                quantity=round(qty, 8),
                notional_usd=round(notional_usd, 2),
                estimated_fee_usd=round(notional_usd * TRADING_FEE_RATE, 4),
                stop_loss_price=round(stop_loss_price, 6),
                take_profit_price=round(take_profit_price, 6),
                prediction_prob=round(prediction_prob, 5),
                timestamp_utc=now_utc,
                reason=reason,
            )
            logger.info(
                "[%s] BUY %s | qty=%.6f @ $%.4f | notional=$%.2f | SL=$%.4f | TP=$%.4f | prob=%.4f",
                receipt.mode,
                receipt.symbol,
                receipt.quantity,
                receipt.price,
                receipt.notional_usd,
                receipt.stop_loss_price,
                receipt.take_profit_price,
                receipt.prediction_prob,
            )
            return receipt

        try:
            ticker = self.exchange.fetch_ticker(symbol)
            exec_price = float(ticker.get("last") or reference_price)
            raw_qty = notional_usd / exec_price
            if hasattr(self.exchange, "amount_to_precision"):
                precision_qty = float(self.exchange.amount_to_precision(symbol, raw_qty))
            else:
                precision_qty = round(raw_qty, 8)
            order = self.exchange.create_market_buy_order(symbol, precision_qty)
        except Exception as exc:
            raise RuntimeError(
                f"Market BUY failed for {symbol}: "
                f"{redact_secrets(str(exc), self.api_key, self.api_secret)}"
            ) from exc

        filled_price = float(order.get("average") or order.get("price") or exec_price)
        filled_qty = float(order.get("filled") or precision_qty)
        filled_notional = filled_price * filled_qty
        receipt = OrderReceipt(
            order_id=str(order.get("id", "UNKNOWN")),
            mode=self.mode_label,
            symbol=symbol,
            side="BUY",
            status=str(order.get("status", "SUBMITTED")).upper(),
            price=round(filled_price, 6),
            quantity=round(filled_qty, 8),
            notional_usd=round(filled_notional, 2),
            estimated_fee_usd=round(filled_notional * TRADING_FEE_RATE, 4),
            stop_loss_price=round(filled_price * (1.0 - stop_loss_pct), 6),
            take_profit_price=round(filled_price * (1.0 + take_profit_pct), 6),
            prediction_prob=round(prediction_prob, 5),
            timestamp_utc=now_utc,
            reason=reason,
        )
        logger.info(
            "[%s] Submitted BUY %s: %s qty=%.6f @ $%.4f",
            receipt.mode,
            receipt.order_id,
            receipt.symbol,
            receipt.quantity,
            receipt.price,
        )
        return receipt

    def place_market_sell(
        self,
        position: BrokerPosition,
        reference_price: float,
        reason: str,
    ) -> OrderReceipt:
        """Close an existing spot position via market SELL order (or dry-run log)."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.dry_run or self.exchange is None:
            notional = position.quantity * reference_price
            receipt = OrderReceipt(
                order_id=f"SIM-{uuid.uuid4().hex[:10].upper()}",
                mode=self.mode_label,
                symbol=position.symbol,
                side="SELL",
                status="SIMULATED_FILLED",
                price=round(reference_price, 6),
                quantity=round(position.quantity, 8),
                notional_usd=round(notional, 2),
                estimated_fee_usd=round(notional * TRADING_FEE_RATE, 4),
                stop_loss_price=0.0,
                take_profit_price=0.0,
                prediction_prob=round(position.prediction_prob, 5),
                timestamp_utc=now_utc,
                reason=reason,
            )
            logger.info(
                "[%s] SELL %s (%s) | qty=%.6f @ $%.4f | notional=$%.2f",
                receipt.mode,
                receipt.symbol,
                reason,
                receipt.quantity,
                receipt.price,
                receipt.notional_usd,
            )
            return receipt

        try:
            ticker = self.exchange.fetch_ticker(position.symbol)
            exec_price = float(ticker.get("last") or reference_price)
            if hasattr(self.exchange, "amount_to_precision"):
                precision_qty = float(
                    self.exchange.amount_to_precision(position.symbol, position.quantity)
                )
            else:
                precision_qty = round(position.quantity, 8)
            order = self.exchange.create_market_sell_order(position.symbol, precision_qty)
        except Exception as exc:
            raise RuntimeError(
                f"Market SELL failed for {position.symbol}: "
                f"{redact_secrets(str(exc), self.api_key, self.api_secret)}"
            ) from exc

        filled_price = float(order.get("average") or order.get("price") or exec_price)
        filled_qty = float(order.get("filled") or precision_qty)
        filled_notional = filled_price * filled_qty
        receipt = OrderReceipt(
            order_id=str(order.get("id", "UNKNOWN")),
            mode=self.mode_label,
            symbol=position.symbol,
            side="SELL",
            status=str(order.get("status", "SUBMITTED")).upper(),
            price=round(filled_price, 6),
            quantity=round(filled_qty, 8),
            notional_usd=round(filled_notional, 2),
            estimated_fee_usd=round(filled_notional * TRADING_FEE_RATE, 4),
            stop_loss_price=0.0,
            take_profit_price=0.0,
            prediction_prob=round(position.prediction_prob, 5),
            timestamp_utc=now_utc,
            reason=reason,
        )
        logger.info(
            "[%s] Submitted SELL %s (%s): %s qty=%.6f @ $%.4f",
            receipt.mode,
            receipt.order_id,
            reason,
            receipt.symbol,
            receipt.quantity,
            receipt.price,
        )
        return receipt

    def execute_latest_signals(
        self,
        predictions_df: pd.DataFrame,
        signal_col: str = "pred_custom_rule",
        prob_col: str = "pred_prob_ensemble",
        max_positions: int = MAX_CONCURRENT_POSITIONS,
        fallback_equity: float = INITIAL_CAPITAL,
        max_holding_bars: int = TARGET_HORIZON_BARS,
        timeframe_ms: int = TIMEFRAME_MS,
    ) -> list[OrderReceipt]:
        """Manage exits on open positions, then execute new BUY signals respecting slots.

        State is saved atomically after every single order execution.
        """
        if predictions_df.empty:
            return []

        latest_per_symbol = (
            predictions_df.sort_values("timestamp")
            .groupby("symbol", as_index=False)
            .tail(1)
            .sort_values(prob_col, ascending=False)
        )
        latest_by_sym = {
            str(row.symbol): row for row in latest_per_symbol.itertuples(index=False)
        }

        positions = self.load_positions()
        receipts: list[OrderReceipt] = []

        # 1. Check exits on currently held positions (SL -> TP -> Horizon Timeout)
        for sym in list(positions.keys()):
            pos = positions[sym]
            bar = latest_by_sym.get(sym)
            if bar is None:
                continue

            bar_ts = int(bar.timestamp)
            if bar_ts <= pos.entry_timestamp:
                continue

            bar_low = float(getattr(bar, "low", bar.close))
            bar_high = float(getattr(bar, "high", bar.close))
            bar_close = float(bar.close)

            exit_reason = ""
            exit_ref_price = bar_close
            if bar_low <= pos.stop_loss_price:
                exit_reason = "STOP_LOSS"
                exit_ref_price = pos.stop_loss_price
            elif bar_high >= pos.take_profit_price:
                exit_reason = "TAKE_PROFIT"
                exit_ref_price = pos.take_profit_price
            elif bar_ts >= pos.exit_after_timestamp:
                exit_reason = "HORIZON_TIMEOUT"
                exit_ref_price = bar_close

            if exit_reason:
                sell_receipt = self.place_market_sell(
                    position=pos,
                    reference_price=exit_ref_price,
                    reason=exit_reason,
                )
                receipts.append(sell_receipt)
                del positions[sym]
                self.save_positions(positions)

        # 2. Check free slots and filter out symbols already held
        free_slots = max_positions - len(positions)
        if free_slots <= 0:
            logger.info(
                "All %d position slots are occupied (%s); skipping new BUY entries.",
                max_positions,
                list(positions.keys()),
            )
            return receipts

        candidates = latest_per_symbol[
            (latest_per_symbol[signal_col] == 1)
            & (~latest_per_symbol["symbol"].isin(positions.keys()))
        ].head(free_slots)

        if candidates.empty:
            logger.info("No new actionable BUY signals for unoccupied symbols.")
            return receipts

        available_usdt = self.get_usdt_balance(default_equity=fallback_equity)
        total_equity_est = available_usdt + sum(
            p.quantity * float(getattr(latest_by_sym.get(p.symbol), "close", p.entry_price))
            for p in positions.values()
        )
        base_slot = total_equity_est / float(max_positions)

        for row in candidates.itertuples(index=False):
            if len(positions) >= max_positions:
                break
            prob = float(getattr(row, prob_col))
            scale = float(np.clip((prob - 0.50) / 0.35, 0.35, 1.0))
            notional = min(base_slot * scale, available_usdt / (1.0 + TRADING_FEE_RATE))
            if notional < 10.0:
                continue

            entry_ts = int(row.timestamp)
            entry_dt = str(getattr(row, "datetime_utc", ""))
            buy_receipt = self.place_market_buy(
                symbol=str(row.symbol),
                notional_usd=notional,
                reference_price=float(row.close),
                prediction_prob=prob,
            )
            receipts.append(buy_receipt)

            positions[str(row.symbol)] = BrokerPosition(
                symbol=str(row.symbol),
                order_id=buy_receipt.order_id,
                mode=buy_receipt.mode,
                entry_timestamp=entry_ts,
                entry_datetime_utc=entry_dt,
                exit_after_timestamp=entry_ts + (max_holding_bars * timeframe_ms),
                entry_price=buy_receipt.price,
                quantity=buy_receipt.quantity,
                notional_usd=buy_receipt.notional_usd,
                stop_loss_price=buy_receipt.stop_loss_price,
                take_profit_price=buy_receipt.take_profit_price,
                prediction_prob=prob,
            )
            # Atomic write immediately after each order so failures never lose state
            self.save_positions(positions)
            available_usdt -= buy_receipt.notional_usd * (1.0 + TRADING_FEE_RATE)

        return receipts
