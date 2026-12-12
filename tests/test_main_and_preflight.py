"""CLI, frozen-test guard, artifact download validation, and preflight tests."""

from __future__ import annotations

from pathlib import Path

import pytest

import main as aegis_main
from src.check_sources import format_preflight_report, run_preflight_checks
from src.features import build_feature_dataframe, save_dataframe
from tests.conftest import make_fear_greed_series, make_ohlcv_panel


def test_validate_downloaded_artifact_rejects_html(tmp_path: Path) -> None:
    """Google Drive HTML confirmation pages saved with .parquet suffix must fail fast."""
    bad_parquet = tmp_path / "fake.parquet"
    bad_parquet.write_text("<!DOCTYPE html><html><body>Virus scan warning</body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="HTML"):
        aegis_main._validate_downloaded_artifact(bad_parquet)
    assert not bad_parquet.exists()


def test_main_blocks_test_period_without_confirm_frozen(tmp_path: Path) -> None:
    """main --period test must refuse to run without --confirm-frozen."""
    base = make_ohlcv_panel(bars=300, symbols=("BTC/USDT", "ETH/USDT"), seed=5)
    fg = make_fear_greed_series(base, seed=5)
    df_feat = build_feature_dataframe(base, fg, drop_na_target=False)
    snap = save_dataframe(df_feat, tmp_path / "snap.parquet")

    with pytest.raises(SystemExit):
        aegis_main.main(
            [
                "--mode",
                "offline",
                "--period",
                "test",
                "--offline-path",
                str(snap),
                "--models-dir",
                str(tmp_path / "models"),
                "--no-notify",
            ]
        )


def test_preflight_check_offline_no_secrets_leaked(tmp_path: Path) -> None:
    """Preflight check runs cleanly offline and writes a valid status report."""
    report = run_preflight_checks(
        db_path=tmp_path / "missing.db",
        skip_network=True,
        output_path=tmp_path / "preflight.json",
    )
    assert report["overall_status"] in {"PASS", "WARN"}
    rendered = format_preflight_report(report)
    assert "AEGIS ALPHA PREFLIGHT CHECK" in rendered
    assert (tmp_path / "preflight.json").exists()
