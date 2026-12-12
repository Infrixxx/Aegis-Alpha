"""End-to-end CLI orchestrator for the Aegis Alpha algorithmic trading pipeline.

Supports three execution regimes:
- --mode offline : Loads pre-saved local SQLite DB or Parquet/CSV snapshot (with
                   optional Google Drive / HTTP download via --offline-url) for
                   fast, deterministic peer-review reproduction.
- --mode online  : Incrementally fetches live OHLCV and Crypto Fear & Greed data
                   into SQLite -> builds features (retaining latest unlabelled bars)
                   -> trains/loads models -> runs Vector + Exact simulations and
                   diagnostics -> scores latest closed candles for broker execution.
- --mode update  : Lightweight production cron mode: incremental API sync -> freshness
                   check -> score newest closed candles -> manage broker positions ->
                   send trade/warning/failure notifications (no full backtest spam).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

from src.broker import BinanceBroker
from src.config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_SLIPPAGE_BPS,
    LIVE_SIGNAL_MAX_AGE_BARS,
    MODELS_DIR,
    REPORTS_DIR,
    START_DATE_ISO,
    STATE_DIR,
    SYMBOLS,
    configure_logging,
    ensure_directories,
)
from src.data_fetcher import (
    check_candle_freshness,
    format_database_summary,
    get_db_connection,
    run_ingestion,
)
from src.features import (
    build_features_from_sqlite,
    load_dataframe,
    save_dataframe,
)
from src.notifier import TelegramNotifier, redact_secrets
from src.simulator import (
    compute_block_bootstrap_ci,
    compute_btc_benchmark,
    compute_equal_weight_basket_benchmark,
    compute_top_decile_metrics,
    compute_usdt_cash_benchmark,
    format_simulation_report,
    run_control_strategies,
    run_diagnostics,
    run_exact_simulation,
    run_slippage_sensitivity,
    run_vectorized_simulations,
)
from src.train import (
    LSTM_SEQ_LEN,
    chronological_split,
    predict_with_saved_models,
    train_all_models,
)

logger = logging.getLogger("aegis_alpha.main")

DEFAULT_OFFLINE_SNAPSHOT = DATA_DIR / "offline_snapshot.parquet"


def _verify_sha256(path: Path, expected_sha256: str | None) -> None:
    if not expected_sha256:
        return
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected_sha256.strip().lower():
        path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}."
        )


def _validate_downloaded_artifact(path: Path) -> None:
    """Fail fast if a download returned an HTML confirmation page instead of data."""
    if path.suffix.lower() == ".parquet":
        with open(path, "rb") as fh:
            magic = fh.read(4)
        if magic != b"PAR1":
            with open(path, "rb") as fh:
                head = fh.read(256).decode("utf-8", errors="ignore").lower()
            path.unlink(missing_ok=True)
            if "<html" in head or "<!doctype" in head:
                raise ValueError(
                    "Downloaded file is an HTML page (likely Google Drive confirmation gate) "
                    "rather than a Parquet file. Install 'gdown' or pass a direct binary URL."
                )
            raise ValueError(f"Downloaded file {path} is not a valid Parquet file (missing PAR1 header).")


def _download_offline_artifact(
    url: str,
    destination: Path,
    expected_sha256: str | None = None,
) -> Path:
    """Download a pre-saved offline dataset (supporting Google Drive via gdown)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading offline dataset from %s -> %s", url, destination)

    used_gdown = False
    if "drive.google.com" in url:
        try:
            import gdown  # type: ignore[import-untyped]

            gdown.download(url=url, output=str(destination), quiet=False, fuzzy=True)
            used_gdown = destination.exists() and destination.stat().st_size > 0
        except ImportError:
            logger.warning("gdown not installed; falling back to requests stream.")

    if not used_gdown:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(destination, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)

    _validate_downloaded_artifact(destination)
    _verify_sha256(destination, expected_sha256)
    logger.info("Offline dataset ready (%d bytes).", destination.stat().st_size)
    return destination


def _check_and_warn_freshness(
    db_path: Path,
    symbols: Sequence[str],
    notifier: TelegramNotifier | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify latest stored candles are fresh; optionally alert on stale data."""
    if not Path(db_path).exists():
        return {}
    conn = get_db_connection(db_path)
    try:
        stale = check_candle_freshness(
            conn=conn,
            symbols=symbols,
            max_age_bars=LIVE_SIGNAL_MAX_AGE_BARS,
        )
    finally:
        conn.close()

    if stale:
        logger.warning("Detected stale candle data: %s", stale)
        if notifier is not None:
            notifier.notify_data_freshness_warning(stale)
    return stale


def load_or_build_features(
    mode: str,
    db_path: Path,
    offline_path: Path,
    offline_url: str | None = None,
    offline_sha256: str | None = None,
    symbols: list[str] | None = None,
    start_date: str = START_DATE_ISO,
    export_offline_snapshot: bool = False,
    notifier: TelegramNotifier | None = None,
) -> pd.DataFrame:
    """Resolve feature DataFrame (retaining latest unlabelled bars for live scoring)."""
    ensure_directories()
    resolved_symbols = symbols or list(SYMBOLS)

    if mode in {"online", "update"}:
        logger.info("Running %s mode: incremental API sync into %s.", mode.upper(), db_path)
        ingestion_summary = run_ingestion(
            db_path=db_path,
            symbols=resolved_symbols,
            start_iso=start_date,
        )
        print(format_database_summary(ingestion_summary))
        _check_and_warn_freshness(db_path=db_path, symbols=resolved_symbols, notifier=notifier)

        df_features = build_features_from_sqlite(
            db_path=db_path,
            symbols=symbols,
            drop_na_target=False,
        )
        if export_offline_snapshot:
            saved_path = save_dataframe(df_features, offline_path)
            logger.info("Exported offline feature snapshot to %s.", saved_path)
        return df_features

    logger.info("Running OFFLINE mode for deterministic peer-review reproduction.")
    if offline_url and not offline_path.exists():
        _download_offline_artifact(offline_url, offline_path, expected_sha256=offline_sha256)

    if offline_path.exists():
        logger.info("Loading pre-computed offline snapshot from %s.", offline_path)
        return load_dataframe(offline_path)

    csv_fallback = offline_path.with_suffix(".csv")
    if csv_fallback.exists():
        logger.info("Loading pre-computed offline CSV snapshot from %s.", csv_fallback)
        return load_dataframe(csv_fallback)

    if db_path.exists():
        logger.info(
            "Offline snapshot %s not found; building features locally from SQLite DB %s.",
            offline_path,
            db_path,
        )
        df_features = build_features_from_sqlite(
            db_path=db_path,
            symbols=symbols,
            drop_na_target=False,
        )
        if export_offline_snapshot:
            save_dataframe(df_features, offline_path)
        return df_features

    raise FileNotFoundError(
        f"Offline mode could not find {offline_path} or {db_path}. "
        "Provide --offline-path / --offline-url or run '--mode online' once to populate SQLite."
    )


def _score_latest_live_bars(
    df_features: pd.DataFrame,
    models_dir: Path,
    lookback_bars: int = LSTM_SEQ_LEN + 8,
) -> pd.DataFrame:
    """Score the most recent bars per symbol (including unlabelled newest candles)."""
    recent_tail = (
        df_features.sort_values(["symbol", "timestamp"])
        .groupby("symbol", group_keys=False)
        .tail(lookback_bars)
        .reset_index(drop=True)
    )
    return predict_with_saved_models(recent_tail, models_dir=models_dir)


def run_pipeline(
    mode: str = "offline",
    period: str = "validation",
    confirm_frozen: bool = False,
    db_path: Path = DB_PATH,
    offline_path: Path = DEFAULT_OFFLINE_SNAPSHOT,
    offline_url: str | None = None,
    offline_sha256: str | None = None,
    models_dir: Path = MODELS_DIR,
    retrain: bool = False,
    skip_lstm: bool = False,
    tuning_method: str = "optuna",
    tuning_trials: int = 12,
    lstm_epochs: int = 6,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    execute_orders: bool = False,
    confirm_live: bool = False,
    notify: bool = True,
    force_summary_notify: bool = False,
    export_offline_snapshot: bool = False,
    symbols: list[str] | None = None,
    start_date: str = START_DATE_ISO,
) -> dict[str, Any]:
    """Execute the Aegis Alpha workflow for offline, online, or update mode."""
    ensure_directories()
    if mode != "update" and period == "test" and not confirm_frozen:
        raise SystemExit(
            "Refusing to evaluate the frozen 'test' period without --confirm-frozen. "
            "Use '--period validation' for development or review reports/test_protocol.md "
            "and pass '--period test --confirm-frozen'."
        )

    notifier = TelegramNotifier(state_dir=STATE_DIR) if notify else None

    df_features = load_or_build_features(
        mode=mode,
        db_path=db_path,
        offline_path=offline_path,
        offline_url=offline_url,
        offline_sha256=offline_sha256,
        symbols=symbols,
        start_date=start_date,
        export_offline_snapshot=export_offline_snapshot,
        notifier=notifier,
    )

    xgb_artifact = Path(models_dir) / "xgboost_tuned.joblib"

    if mode == "update":
        if not xgb_artifact.exists():
            raise FileNotFoundError(
                f"Cannot run '--mode update' without trained artifacts at {xgb_artifact}. "
                "Run '--mode online --train' first."
            )
        live_scored = _score_latest_live_bars(df_features=df_features, models_dir=models_dir)
        broker = BinanceBroker(dry_run=not execute_orders, confirm_live=confirm_live)
        order_receipts = broker.execute_latest_signals(live_scored)
        if notifier is not None and order_receipts:
            notifier.notify_trades(order_receipts)
        return {
            "mode": mode,
            "feature_rows": int(len(df_features)),
            "live_scored_rows": int(len(live_scored)),
            "orders": [r.to_dict() for r in order_receipts],
            "latest_predictions_df": live_scored,
        }

    if retrain or not xgb_artifact.exists():
        logger.info("Training multi-model suite (DT, RF, Tuned XGBoost, LSTM=%s).", not skip_lstm)
        train_result = train_all_models(
            df=df_features,
            models_dir=models_dir,
            tuning_method=tuning_method,
            tuning_trials=tuning_trials,
            train_lstm=not skip_lstm,
            lstm_epochs=lstm_epochs,
        )
        eval_df = (
            train_result["test_predictions"]
            if period == "test"
            else train_result["val_predictions"]
        )
        model_metrics = train_result["metrics"]
    else:
        logger.info("Loading persisted model artifacts from %s for %s evaluation.", models_dir, period)
        split = chronological_split(df_features)
        target_split = split.test if period == "test" else split.val
        eval_df = predict_with_saved_models(target_split, models_dir=models_dir)
        meta_path = Path(models_dir) / "model_metadata.json"
        model_metrics = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else {}
        )

    # Phase 4: Vectorized + Exact Iterative Simulations + Benchmarks + Controls + Uncertainty
    df_vec, vec_summary = run_vectorized_simulations(eval_df, slippage_bps=slippage_bps)
    trades_df, equity_df, exact_metrics = run_exact_simulation(
        df_vec, slippage_bps=slippage_bps
    )
    _, btc_metrics = compute_btc_benchmark(df_vec)
    _, basket_metrics = compute_equal_weight_basket_benchmark(df_vec)
    cash_metrics = compute_usdt_cash_benchmark(df_vec)
    slippage_table = run_slippage_sensitivity(df_vec)
    controls = run_control_strategies(df_vec, slippage_bps=slippage_bps)
    top_decile = compute_top_decile_metrics(df_vec)
    bootstrap_ci = compute_block_bootstrap_ci(df_vec, equity_df, n_boot=150)
    diagnostics = run_diagnostics(df_vec, trades_df)

    report_text = format_simulation_report(
        vec_summary, exact_metrics, btc_metrics, basket_metrics
    )
    print(report_text)

    sim_payload = {
        "mode": mode,
        "period": period,
        "vectorized_summary": vec_summary,
        "exact_metrics": exact_metrics,
        "benchmark_metrics": btc_metrics,
        "basket_benchmark_metrics": basket_metrics,
        "cash_benchmark_metrics": cash_metrics,
        "slippage_sensitivity": slippage_table,
        "control_strategies": controls,
        "top_decile_metrics": top_decile,
        "bootstrap_ci": bootstrap_ci,
        "diagnostics": diagnostics,
    }
    report_filename = f"simulation_report_{period}.json"
    for report_dir in (Path(models_dir), REPORTS_DIR):
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / report_filename).write_text(
            json.dumps(sim_payload, indent=2), encoding="utf-8"
        )
        (report_dir / "simulation_report.json").write_text(
            json.dumps(sim_payload, indent=2), encoding="utf-8"
        )
    logger.info("Saved simulation report to %s.", REPORTS_DIR / report_filename)

    # Phase 5: Score newest closed candles for live broker execution
    live_scored = _score_latest_live_bars(df_features=df_features, models_dir=models_dir)
    broker = BinanceBroker(dry_run=not execute_orders, confirm_live=confirm_live)
    order_receipts = broker.execute_latest_signals(live_scored)

    if notifier is not None:
        if order_receipts:
            notifier.notify_trades(order_receipts)
        notifier.notify_portfolio_summary(
            exact_metrics=exact_metrics,
            bench_metrics=btc_metrics,
            run_mode=f"{mode}:{period}",
            force=force_summary_notify or retrain,
        )

    return {
        "mode": mode,
        "period": period,
        "feature_rows": int(len(df_features)),
        "eval_rows": int(len(df_vec)),
        "model_metrics": model_metrics,
        "vectorized_summary": vec_summary,
        "exact_metrics": exact_metrics,
        "benchmark_metrics": btc_metrics,
        "basket_benchmark_metrics": basket_metrics,
        "cash_benchmark_metrics": cash_metrics,
        "slippage_sensitivity": slippage_table,
        "control_strategies": controls,
        "top_decile_metrics": top_decile,
        "bootstrap_ci": bootstrap_ci,
        "diagnostics": diagnostics,
        "orders": [r.to_dict() for r in order_receipts],
        "trades_df": trades_df,
        "equity_df": equity_df,
        "predictions_df": df_vec,
        "latest_predictions_df": live_scored,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aegis Alpha end-to-end algorithmic trading pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=["online", "offline", "update"],
        default="offline",
        help="Execution regime: 'offline' (local DB/Parquet), 'online' (full sync + sim), "
        "or 'update' (lightweight cron refresh + live signal scoring).",
    )
    parser.add_argument(
        "--period",
        choices=["validation", "test"],
        default="validation",
        help="Evaluation period for backtests (default: validation; test requires --confirm-frozen).",
    )
    parser.add_argument(
        "--confirm-frozen",
        action="store_true",
        help="Required acknowledgment to evaluate the frozen 2026 test period.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help=f"SQLite database path (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--offline-path",
        type=Path,
        default=DEFAULT_OFFLINE_SNAPSHOT,
        help=f"Offline Parquet/CSV snapshot path (default: {DEFAULT_OFFLINE_SNAPSHOT}).",
    )
    parser.add_argument(
        "--offline-url",
        type=str,
        default=None,
        help="Optional download URL (Google Drive or HTTP) for the offline snapshot.",
    )
    parser.add_argument(
        "--offline-sha256",
        type=str,
        default=None,
        help="Optional SHA-256 checksum to verify downloaded offline snapshot.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Directory for saved model artifacts (default: {MODELS_DIR}).",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Force retraining of all models even if artifacts already exist.",
    )
    parser.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Skip PyTorch LSTM training (useful on low-RAM CPU environments).",
    )
    parser.add_argument(
        "--tuning-method",
        choices=["optuna", "random_search"],
        default="optuna",
        help="Hyperparameter tuning strategy for XGBClassifier.",
    )
    parser.add_argument(
        "--tuning-trials",
        type=int,
        default=12,
        help="Number of Optuna trials or RandomizedSearchCV iterations (default: 12).",
    )
    parser.add_argument(
        "--lstm-epochs",
        type=int,
        default=6,
        help="Number of training epochs for the PyTorch LSTM classifier (default: 6).",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=DEFAULT_SLIPPAGE_BPS,
        help=f"Per-side execution slippage in basis points (default: {DEFAULT_SLIPPAGE_BPS}).",
    )
    parser.add_argument(
        "--execute-orders",
        action="store_true",
        help="Allow Binance Spot Testnet/Live order submission when API keys are set "
        "(otherwise always runs in DRY-RUN mode).",
    )
    parser.add_argument(
        "--i-understand-live",
        action="store_true",
        help="Explicit confirmation required together with ALLOW_LIVE_TRADING=true "
        "when BINANCE_TESTNET=false.",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Disable Telegram/console alert dispatch.",
    )
    parser.add_argument(
        "--force-summary-notify",
        action="store_true",
        help="Send portfolio digest even if one was already sent today UTC.",
    )
    parser.add_argument(
        "--export-offline-snapshot",
        action="store_true",
        help="Export engineered feature DataFrame to --offline-path for peer review.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional subset of trading pairs (default: all 5 configured pairs).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=START_DATE_ISO,
        help=f"Backfill start ISO date for --mode online (default: {START_DATE_ISO}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Aegis Alpha (returns 0 on success)."""
    configure_logging()
    args = _build_parser().parse_args(argv)
    try:
        run_pipeline(
            mode=args.mode,
            period=args.period,
            confirm_frozen=args.confirm_frozen,
            db_path=args.db_path,
            offline_path=args.offline_path,
            offline_url=args.offline_url,
            offline_sha256=args.offline_sha256,
            models_dir=args.models_dir,
            retrain=args.train,
            skip_lstm=args.skip_lstm,
            tuning_method=args.tuning_method,
            tuning_trials=args.tuning_trials,
            lstm_epochs=args.lstm_epochs,
            slippage_bps=args.slippage_bps,
            execute_orders=args.execute_orders,
            confirm_live=args.i_understand_live,
            notify=not args.no_notify,
            force_summary_notify=args.force_summary_notify,
            export_offline_snapshot=args.export_offline_snapshot,
            symbols=args.symbols,
            start_date=args.start_date,
        )
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        logger.error("Pipeline run failed: %s", redact_secrets(str(exc)))
        if not args.no_notify:
            try:
                TelegramNotifier(state_dir=STATE_DIR).notify_failure(
                    context=f"main.py --mode {args.mode}",
                    exc=exc,
                )
            except Exception:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
