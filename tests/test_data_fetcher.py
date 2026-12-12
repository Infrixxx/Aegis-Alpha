"""Data ingestion cutoff, SQLite WAL, freshness, and time-gap audit tests."""

from __future__ import annotations

from pathlib import Path

from src.config import TIMEFRAME_MS
from src.data_fetcher import (
    _get_latest_closed_candle_open_ms,
    audit_time_gaps,
    check_candle_freshness,
    fetch_symbol_ohlcv_incremental,
    get_db_connection,
    init_database,
    parse_iso_to_ms,
)


def test_latest_closed_candle_cutoff() -> None:
    """_get_latest_closed_candle_open_ms excludes the currently forming candle."""
    # 2026-01-01T00:20:00Z -> current candle opened at 00:15, latest CLOSED opened at 00:00
    now_ms = parse_iso_to_ms("2026-01-01T00:20:00Z")
    expected = parse_iso_to_ms("2026-01-01T00:00:00Z")
    assert _get_latest_closed_candle_open_ms(TIMEFRAME_MS, now_ms=now_ms) == expected


def test_sqlite_wal_incremental_freshness_and_gap_audit(tmp_path: Path) -> None:
    """Verify WAL mode, composite PK, incremental resume, freshness, and gap audit."""
    db_path = tmp_path / "market.db"
    conn = get_db_connection(db_path)
    init_database(conn)
    assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"

    class MockExchange:
        def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]:
            t0 = parse_iso_to_ms("2026-01-01T00:00:00Z")
            out = []
            for i in range(6):
                # Skip i == 3 to create a 1-bar missing gap for gap audit verification
                if i == 3:
                    continue
                ts = t0 + i * TIMEFRAME_MS
                if ts >= since:
                    out.append([ts, 100.0, 101.0, 99.0, 100.5, 50.0])
            return out[:limit]

    ex = MockExchange()
    end_1 = parse_iso_to_ms("2026-01-01T00:30:00Z")
    n1 = fetch_symbol_ohlcv_incremental(
        conn, ex, "BTC/USDT", start_iso="2026-01-01T00:00:00Z", end_ms=end_1, limit=10
    )
    assert n1 == 3

    end_2 = parse_iso_to_ms("2026-01-01T01:15:00Z")
    n2 = fetch_symbol_ohlcv_incremental(
        conn, ex, "BTC/USDT", start_iso="2026-01-01T00:00:00Z", end_ms=end_2, limit=10
    )
    assert n2 == 2  # i=4 and i=5

    gaps = audit_time_gaps(conn, symbols=["BTC/USDT"])
    assert gaps["BTC/USDT"]["gap_events"] == 1
    assert gaps["BTC/USDT"]["missing_bars"] == 1

    # Freshness check: 10 bars later should flag BTC/USDT as stale (> 2 bars)
    stale = check_candle_freshness(
        conn,
        symbols=["BTC/USDT"],
        max_age_bars=2,
        now_ms=end_2 + 10 * TIMEFRAME_MS,
    )
    assert "BTC/USDT" in stale
    conn.close()
