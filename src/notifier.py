"""Telegram alerting and console fallback notification module for Aegis Alpha.

Phase 5 module:
- Sends clean, ASCII-only (zero emojis) trade alerts, daily digests, freshness
  warnings, and rate-limited failure alerts via the Telegram Bot HTTP API.
- Redacts tokens and API secrets from all log messages before logging.
- Truncates messages safely below Telegram's 4096-character limit (max 4000 chars).
- Gracefully logs formatted alerts to the console if credentials are empty.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from src.config import (
    BINANCE_API_KEY,
    BINANCE_API_SECRET,
    REQUEST_TIMEOUT_SEC,
    STATE_DIR,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)

logger = logging.getLogger("aegis_alpha.notifier")

MAX_TELEGRAM_CHARS = 4000
DEFAULT_FAILURE_COOLDOWN_SEC = 3600


def redact_secrets(text: str, *secrets: str) -> str:
    """Replace any configured secret substrings in log or error strings with '***'."""
    cleaned = str(text)
    all_secrets = list(secrets) + [
        TELEGRAM_BOT_TOKEN,
        BINANCE_API_KEY,
        BINANCE_API_SECRET,
    ]
    for secret in all_secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "***")
    return cleaned


def truncate_message(text: str, max_chars: int = MAX_TELEGRAM_CHARS) -> str:
    """Truncate outgoing messages cleanly to fit Telegram API limits."""
    if len(text) <= max_chars:
        return text
    suffix = "\n... [truncated]"
    return text[: max_chars - len(suffix)] + suffix


class TelegramNotifier:
    """Notification dispatcher with Telegram Bot API support and console fallback."""

    def __init__(
        self,
        bot_token: str = TELEGRAM_BOT_TOKEN,
        chat_id: str = TELEGRAM_CHAT_ID,
        timeout: int = REQUEST_TIMEOUT_SEC,
        state_dir: Path = STATE_DIR,
    ) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.timeout = timeout
        self.state_dir = Path(state_dir)
        self.enabled = bool(self.bot_token and self.chat_id)

        if not self.enabled:
            logger.info(
                "TelegramNotifier running in CONSOLE FALLBACK mode "
                "(TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured)."
            )

    def send_message(self, text: str) -> bool:
        """Deliver a formatted text notification via Telegram or console fallback."""
        safe_text = truncate_message(redact_secrets(text, self.bot_token))
        if not self.enabled:
            print("\n--- [AEGIS ALPHA NOTIFICATION - CONSOLE FALLBACK] ---")
            print(safe_text)
            print("--- [END NOTIFICATION] ---\n")
            return True

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            logger.info("Sent Telegram notification to chat_id=%s.", self.chat_id)
            return True
        except requests.RequestException as exc:
            redacted_err = redact_secrets(str(exc), self.bot_token)
            logger.warning(
                "Telegram delivery failed (%s); falling back to console output.",
                redacted_err,
            )
            print("\n--- [AEGIS ALPHA NOTIFICATION - FALLBACK AFTER ERROR] ---")
            print(safe_text)
            print("--- [END NOTIFICATION] ---\n")
            return False

    def should_send_daily_digest(self, force: bool = False) -> bool:
        """Gate summary digests to at most once per UTC day unless forced."""
        if force:
            return True
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        marker = self.state_dir / "last_summary_date.txt"
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == today_utc:
            return False
        return True

    def mark_daily_digest_sent(self) -> None:
        """Record that today's UTC summary digest has been sent."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        (self.state_dir / "last_summary_date.txt").write_text(today_utc, encoding="utf-8")

    def notify_failure(
        self,
        context: str,
        exc: BaseException,
        cooldown_sec: int = DEFAULT_FAILURE_COOLDOWN_SEC,
    ) -> bool:
        """Send a rate-limited failure alert so persistent errors do not spam cron."""
        err_type = type(exc).__name__
        err_msg = redact_secrets(str(exc), self.bot_token)
        state_file = self.state_dir / "last_failure_alert.json"
        now_ts = time.time()

        if state_file.exists():
            try:
                prev = json.loads(state_file.read_text(encoding="utf-8"))
                if (
                    prev.get("error_type") == err_type
                    and (now_ts - float(prev.get("sent_at", 0.0))) < cooldown_sec
                ):
                    logger.info(
                        "Suppressing duplicate failure alert for %s (within %ds cooldown).",
                        err_type,
                        cooldown_sec,
                    )
                    return False
            except Exception:
                pass

        self.state_dir.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps({"error_type": err_type, "sent_at": now_ts}),
            encoding="utf-8",
        )
        msg = "\n".join(
            [
                "[AEGIS ALPHA FAILURE ALERT]",
                f"Context   : {context}",
                f"ErrorType : {err_type}",
                f"Details   : {err_msg[:600]}",
                f"UTC Time  : {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            ]
        )
        return self.send_message(msg)

    def notify_data_freshness_warning(self, stale_report: dict[str, dict[str, Any]]) -> bool:
        """Alert when latest stored candles exceed the freshness threshold."""
        if not stale_report:
            return False
        lines = ["[AEGIS ALPHA DATA FRESHNESS WARNING]"]
        for sym, info in sorted(stale_report.items()):
            lines.append(
                f"  {sym}: latest={info.get('latest_utc', 'NONE')} "
                f"(age={info.get('age_bars', 'N/A')} bars)"
            )
        return self.send_message("\n".join(lines))

    @staticmethod
    def format_trade_alert(receipt: Any) -> str:
        """Format a single trade order receipt (BUY or SELL) in clean ASCII."""
        lines = [
            f"[AEGIS ALPHA TRADE ALERT | {receipt.mode}]",
            f"Order ID    : {receipt.order_id}",
            f"Symbol      : {receipt.symbol}",
            f"Action      : {receipt.side} ({receipt.status})",
            f"Price       : ${receipt.price:,.4f}",
            f"Quantity    : {receipt.quantity:.6f}",
            f"Notional    : ${receipt.notional_usd:,.2f} (Est. Fee: ${receipt.estimated_fee_usd:.4f})",
        ]
        if getattr(receipt, "stop_loss_price", 0.0) > 0.0:
            lines.append(f"Stop-Loss   : ${receipt.stop_loss_price:,.4f} (-2.0%)")
        if getattr(receipt, "take_profit_price", 0.0) > 0.0:
            lines.append(f"Take-Profit : ${receipt.take_profit_price:,.4f} (+4.0%)")
        if getattr(receipt, "reason", ""):
            lines.append(f"Reason      : {receipt.reason}")
        lines.extend(
            [
                f"Model Prob  : {receipt.prediction_prob:.4f}",
                f"Timestamp   : {receipt.timestamp_utc}",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def format_portfolio_summary(
        exact_metrics: dict[str, Any],
        bench_metrics: dict[str, Any],
        run_mode: str,
    ) -> str:
        """Format backtest simulation metrics vs. BTC Buy-and-Hold in clean ASCII."""
        return "\n".join(
            [
                f"[AEGIS ALPHA BACKTEST DIGEST (SIMULATION ONLY) | MODE={run_mode.upper()}]",
                f"Strategy Final Equity : ${exact_metrics['final_equity']:,.2f} "
                f"(Total Return: {exact_metrics['total_return_pct']:+.2f}%)",
                f"Strategy CAGR / Sharpe: {exact_metrics['cagr_pct']:+.2f}% / {exact_metrics['sharpe_ratio']:.3f}",
                f"Strategy Max Drawdown : {exact_metrics['max_drawdown_pct']:.2f}%",
                f"Avg Exposure          : {exact_metrics.get('avg_exposure_pct', 0.0):.1f}%",
                f"Closed Trades / Win%  : {exact_metrics['total_trades']} / {exact_metrics['win_rate_pct']:.2f}%",
                f"BTC Buy-Hold Return   : {bench_metrics['total_return_pct']:+.2f}% "
                f"(Sharpe: {bench_metrics['sharpe_ratio']:.3f}, MaxDD: {bench_metrics['max_drawdown_pct']:.2f}%)",
            ]
        )

    def notify_trades(self, receipts: Sequence[Any]) -> int:
        """Send alerts for all executed or simulated orders."""
        sent = 0
        for receipt in receipts:
            if self.send_message(self.format_trade_alert(receipt)):
                sent += 1
        return sent

    def notify_portfolio_summary(
        self,
        exact_metrics: dict[str, Any],
        bench_metrics: dict[str, Any],
        run_mode: str,
        force: bool = False,
    ) -> bool:
        """Send formatted simulation digest once per UTC day unless forced."""
        if not self.should_send_daily_digest(force=force):
            logger.info("Skipping daily summary digest (already sent today UTC).")
            return False
        msg = self.format_portfolio_summary(
            exact_metrics=exact_metrics,
            bench_metrics=bench_metrics,
            run_mode=run_mode,
        )
        ok = self.send_message(msg)
        if ok:
            self.mark_daily_digest_sent()
        return ok
