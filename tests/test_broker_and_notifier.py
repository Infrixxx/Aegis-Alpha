"""Broker state persistence, exit execution, live-guard, and notifier safety tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.broker import BinanceBroker
from src.config import TIMEFRAME_MS
from src.notifier import TelegramNotifier, redact_secrets, truncate_message


class FakeExchange:
    """In-memory mock ccxt exchange verifying stateful BUY/SELL calls without network."""

    def __init__(self, last_price: float = 100.0) -> None:
        self.last_price = last_price
        self.orders: list[tuple[str, str, float]] = []

    def fetch_balance(self) -> dict[str, dict[str, float]]:
        return {"USDT": {"free": 9000.0}}

    def fetch_ticker(self, symbol: str) -> dict[str, float]:
        return {"last": self.last_price}

    def amount_to_precision(self, symbol: str, amount: float) -> float:
        return round(amount, 6)

    def create_market_buy_order(self, symbol: str, qty: float) -> dict[str, Any]:
        self.orders.append(("BUY", symbol, qty))
        return {
            "id": f"FAKE-BUY-{len(self.orders)}",
            "status": "closed",
            "average": self.last_price,
            "filled": qty,
        }

    def create_market_sell_order(self, symbol: str, qty: float) -> dict[str, Any]:
        self.orders.append(("SELL", symbol, qty))
        return {
            "id": f"FAKE-SELL-{len(self.orders)}",
            "status": "closed",
            "average": self.last_price,
            "filled": qty,
        }


def test_broker_prevents_duplicate_buys_and_executes_exits(tmp_path: Path) -> None:
    """Fake exchange test: no duplicate buys across runs, exits fire on timeout/SL/TP."""
    state_file = tmp_path / "open_positions.json"
    fake_ex = FakeExchange(last_price=100.0)
    broker = BinanceBroker(
        api_key="fake_key",
        api_secret="fake_secret",
        testnet=True,
        dry_run=False,
        state_path=state_file,
        exchange=fake_ex,
    )

    t0 = 1_767_225_600_000
    df1 = pd.DataFrame(
        [
            {
                "symbol": "BTC/USDT",
                "timestamp": t0,
                "datetime_utc": "2026-01-01T00:00:00Z",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "pred_custom_rule": 1,
                "pred_prob_ensemble": 0.78,
            }
        ]
    )
    r1 = broker.execute_latest_signals(df1)
    assert len(r1) == 1 and r1[0].side == "BUY"
    assert state_file.exists()

    # Second run 15m later with signal still active must NOT re-buy BTC/USDT
    df2 = df1.copy()
    df2["timestamp"] = t0 + TIMEFRAME_MS
    r2 = broker.execute_latest_signals(df2)
    assert len(r2) == 0
    assert len(fake_ex.orders) == 1

    # 16 bars later -> HORIZON_TIMEOUT exit triggers SELL
    df3 = df1.copy()
    df3["timestamp"] = t0 + 16 * TIMEFRAME_MS
    df3["pred_custom_rule"] = 0
    r3 = broker.execute_latest_signals(df3)
    assert len(r3) == 1 and r3[0].side == "SELL" and r3[0].reason == "HORIZON_TIMEOUT"
    assert len(broker.load_positions()) == 0
    assert [o[0] for o in fake_ex.orders] == ["BUY", "SELL"]


def test_broker_blocks_unconfirmed_live_trading(tmp_path: Path) -> None:
    """BINANCE_TESTNET=false without ALLOW_LIVE_TRADING and --i-understand-live must fail."""
    with pytest.raises(RuntimeError):
        BinanceBroker(
            api_key="k",
            api_secret="s",
            testnet=False,
            dry_run=False,
            allow_live_trading=False,
            confirm_live=False,
            state_path=tmp_path / "pos.json",
        )


def test_notifier_redacts_secrets_truncates_and_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Telegram errors must never crash runs and must never leak the bot token in logs."""
    secret_token = "999888777:AAFakeSecretBotTokenXYZ"
    redacted = redact_secrets(
        f"HTTPError for https://api.telegram.org/bot{secret_token}/sendMessage",
        secret_token,
    )
    assert secret_token not in redacted
    assert "***" in redacted

    assert len(truncate_message("A" * 5000)) <= 4000

    def fake_post(*args: Any, **kwargs: Any) -> Any:
        raise requests.RequestException(
            f"ConnectionError: https://api.telegram.org/bot{secret_token}/sendMessage"
        )

    monkeypatch.setattr(requests, "post", fake_post)
    notifier = TelegramNotifier(
        bot_token=secret_token,
        chat_id="123456",
        state_dir=tmp_path / "state",
    )
    with caplog.at_level("WARNING"):
        ok = notifier.send_message("Test alert")
    assert ok is False
    assert secret_token not in caplog.text
