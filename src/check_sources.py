"""Preflight connectivity, credential, freshness, and time-gap diagnostic tool.

Runs safe non-destructive checks across external APIs, environment secrets
(reporting presence only, never printing secret values), SQLite WAL storage,
candle freshness, and 15-minute bar completeness.

Usage:
    python -m src.check_sources
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import requests

from src.config import (
    BINANCE_API_KEY,
    BINANCE_API_SECRET,
    BINANCE_TESTNET,
    DB_PATH,
    FEAR_GREED_API_URL,
    LIVE_SIGNAL_MAX_AGE_BARS,
    REPORTS_DIR,
    REQUEST_TIMEOUT_SEC,
    SYMBOLS,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    USER_AGENT,
    configure_logging,
)
from src.data_fetcher import (
    audit_time_gaps,
    check_candle_freshness,
    get_db_connection,
    init_database,
)
from src.notifier import redact_secrets

logger = logging.getLogger("aegis_alpha.check_sources")


def _probe_binance_public(timeout: int = REQUEST_TIMEOUT_SEC) -> dict[str, Any]:
    url = "https://api.binance.com/api/v3/time"
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code == 451:
            return {
                "name": "binance_public_api",
                "status": "FAIL",
                "detail": "HTTP 451 region restriction detected; use --mode offline or a permitted region.",
            }
        resp.raise_for_status()
        server_time = resp.json().get("serverTime")
        return {
            "name": "binance_public_api",
            "status": "PASS",
            "detail": f"Reachable (serverTime={server_time}).",
        }
    except requests.RequestException as exc:
        return {
            "name": "binance_public_api",
            "status": "WARN",
            "detail": redact_secrets(str(exc)),
        }


def _probe_fear_greed_api(timeout: int = REQUEST_TIMEOUT_SEC) -> dict[str, Any]:
    try:
        resp = requests.get(
            FEAR_GREED_API_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        count = len(payload.get("data", []))
        status = "PASS" if count > 0 else "WARN"
        return {
            "name": "fear_greed_api",
            "status": status,
            "detail": f"Reachable ({count} daily records returned).",
        }
    except Exception as exc:
        return {
            "name": "fear_greed_api",
            "status": "WARN",
            "detail": redact_secrets(str(exc)),
        }


def _check_credentials() -> list[dict[str, Any]]:
    has_binance = bool(BINANCE_API_KEY and BINANCE_API_SECRET)
    has_telegram = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)
    return [
        {
            "name": "binance_credentials",
            "status": "PASS" if has_binance else "WARN",
            "detail": (
                f"Configured (BINANCE_TESTNET={BINANCE_TESTNET})."
                if has_binance
                else "Not configured; broker defaults safely to DRY_RUN."
            ),
        },
        {
            "name": "telegram_credentials",
            "status": "PASS" if has_telegram else "WARN",
            "detail": (
                "Configured."
                if has_telegram
                else "Not configured; notifier defaults safely to console fallback."
            ),
        },
    ]


def _check_sqlite_and_gaps(db_path: Path, symbols: Sequence[str]) -> list[dict[str, Any]]:
    resolved = Path(db_path)
    if not resolved.exists():
        return [
            {
                "name": "sqlite_database",
                "status": "WARN",
                "detail": f"Database not found at {resolved}; run 'python -m src.data_fetcher' or use --mode offline.",
            }
        ]

    conn = get_db_connection(resolved)
    try:
        init_database(conn)
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0])
        total_rows = int(conn.execute("SELECT COUNT(*) FROM ohlcv;").fetchone()[0])
        stale = check_candle_freshness(
            conn=conn, symbols=symbols, max_age_bars=LIVE_SIGNAL_MAX_AGE_BARS
        )
        gaps = audit_time_gaps(conn=conn, symbols=symbols)
    finally:
        conn.close()

    checks = [
        {
            "name": "sqlite_database",
            "status": "PASS" if total_rows > 0 and journal_mode.lower() == "wal" else "WARN",
            "detail": f"journal_mode={journal_mode}, ohlcv_rows={total_rows:,}",
        },
        {
            "name": "candle_freshness",
            "status": "PASS" if not stale else "WARN",
            "detail": "All monitored symbols within freshness window."
            if not stale
            else f"Stale symbols: {stale}",
        },
        {
            "name": "time_gap_audit",
            "status": "PASS"
            if all(info.get("gap_events", 0) == 0 for info in gaps.values())
            else "WARN",
            "detail": json.dumps(gaps),
        },
    ]
    return checks


def run_preflight_checks(
    db_path: Path = DB_PATH,
    symbols: Sequence[str] = SYMBOLS,
    skip_network: bool = False,
    output_path: Path | None = REPORTS_DIR / "preflight_report.json",
) -> dict[str, Any]:
    """Run all preflight source, credential, and database checks."""
    checks: list[dict[str, Any]] = []
    if not skip_network:
        checks.append(_probe_binance_public())
        checks.append(_probe_fear_greed_api())
    checks.extend(_check_credentials())
    checks.extend(_check_sqlite_and_gaps(db_path=db_path, symbols=symbols))

    overall = "PASS"
    if any(c["status"] == "FAIL" for c in checks):
        overall = "FAIL"
    elif any(c["status"] == "WARN" for c in checks):
        overall = "WARN"

    report = {"overall_status": overall, "checks": checks}
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_preflight_report(report: dict[str, Any]) -> str:
    """Format preflight checks into a clean ASCII table."""
    lines = [
        "==========================================================================",
        f"AEGIS ALPHA PREFLIGHT CHECK | OVERALL: {report['overall_status']}",
        "==========================================================================",
    ]
    for item in report["checks"]:
        lines.append(f"[{item['status']:<4}] {item['name']:<22} : {item['detail']}")
    lines.append("==========================================================================")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for preflight checks."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Run Aegis Alpha preflight checks.")
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument("--skip-network", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "preflight_report.json")
    args = parser.parse_args(argv)

    report = run_preflight_checks(
        db_path=args.db_path,
        skip_network=args.skip_network,
        output_path=args.output,
    )
    print(format_preflight_report(report))
    return 1 if report["overall_status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
