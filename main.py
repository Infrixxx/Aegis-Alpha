"""End-to-end CLI orchestrator for the Aegis Alpha algorithmic trading pipeline.

Supports three execution regimes:
- --mode offline : Loads pre-saved local SQLite DB or Parquet/CSV snapshot (with
                   optional HTTP/Google Drive download via --offline-url) for fast,
                   deterministic peer-review reproduction without API downloads.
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
    compute_btc_benchmark,
    format_simulation_report,
    run_diagnostics,
    run_exact_simulation,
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


def _download_offline_artifact(url: str, destination: Path) -> Path:
    """Download a pre-saved offline dataset (e.g., from Google Drive direct link)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading offline dataset from %s -> %s", url, destination)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(destination, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    logger.info("Offline dataset downloaded (%d bytes).", destination.stat().st_size)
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

        # Retain latest unlabelled 16 bars so live signals use the newest closed candle
        df_features = build_features_from_sqlite(
            db_path=db_path,
            symbols=symbols,
            drop_na_target=False,
        )
        if export_offline_snapshot:
            saved_path = save_dataframe(df_features, offline_path)
            logger.info("Exported offline feature snapshot to %s.", saved_path)
        return df_features

    # OFFLINE mode
    logger.info("Running OFFLINE mode for deterministic peer-review reproduction.")
    if offline_url and not offline_path.exists():
        _download_offline_artifact(offline_url, offline_path)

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
    db_path: Path = DB_PATH,
    offline_path: Path = DEFAULT_OFFLINE_SNAPSHOT,
    offline_url: str | None = None,
    models_dir: Path = MODELS_DIR,
    retrain: bool = False,
    skip_lstm: bool = False,
    tuning_method: str = "optuna",
    tuning_trials: int = 12,
    lstm_epochs: int = 6,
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
    notifier = TelegramNotifier(state_dir=STATE_DIR) if notify else None

    df_features = load_or_build_features(
        mode=mode,
        db_path=db_path,
        offline_path=offline_path,
        offline_url=offline_url,
        symbols=symbols,
        start_date=start_date,
        export_offline_snapshot=export_offline_snapshot,
        notifier=notifier,
    )

    xgb_artifact = Path(models_dir) / "xgboost_tuned.joblib"

    # Lightweight cron mode (--mode update): score newest bars, execute broker, notify trades only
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
        eval_df = train_result["test_predictions"]
        model_metrics = train_result["metrics"]
    else:
        logger.info("Loading persisted model artifacts from %s for inference.", models_dir)
        split = chronological_split(df_features)
        eval_df = predict_with_saved_models(split.test, models_dir=models_dir)
        meta_path = Path(models_dir) / "model_metadata.json"
        model_metrics = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else {}
        )

    # Phase 4: Vectorized + Exact Iterative Simulations + Benchmark + Diagnostics
    df_vec, vec_summary = run_vectorized_simulations(eval_df)
    trades_df, equity_df, exact_metrics = run_exact_simulation(df_vec)
    _, bench_metrics = compute_btc_benchmark(df_vec)
    diagnostics = run_diagnostics(df_vec, trades_df)

    report_text = format_simulation_report(vec_summary, exact_metrics, bench_metrics)
    print(report_text)

    # Persist lightweight simulation and diagnostics report to reports/ and models/
    sim_payload = {
        "mode": mode,
        "vectorized_summary": vec_summary,
        "exact_metrics": exact_metrics,
        "benchmark_metrics": bench_metrics,
        "diagnostics": diagnostics,
    }
    for report_dir in (Path(models_dir), REPORTS_DIR):
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "simulation_report.json").write_text(
            json.dumps(sim_payload, indent=2), encoding="utf-8"
        )
    logger.info("Saved simulation and diagnostic report to %s.", REPORTS_DIR / "simulation_report.json")

    # Phase 5: Score newest closed candles (NOT stale labelled tail) for live broker execution
    live_scored = _score_latest_live_bars(df_features=df_features, models_dir=models_dir)
    broker = BinanceBroker(dry_run=not execute_orders, confirm_live=confirm_live)
    order_receipts = broker.execute_latest_signals(live_scored)

    if notifier is not None:
        if order_receipts:
            notifier.notify_trades(order_receipts)
        notifier.notify_portfolio_summary(
            exact_metrics=exact_metrics,
            bench_metrics=bench_metrics,
            run_mode=mode,
            force=force_summary_notify or retrain,
        )

    return {
        "mode": mode,
        "feature_rows": int(len(df_features)),
        "eval_rows": int(len(df_vec)),
        "model_metrics": model_metrics,
        "vectorized_summary": vec_summary,
        "exact_metrics": exact_metrics,
        "benchmark_metrics": bench_metrics,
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
        help="Optional direct download URL (e.g. Google Drive) for the offline snapshot.",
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
            db_path=args.db_path,
            offline_path=args.offline_path,
            offline_url=args.offline_url,
            models_dir=args.models_dir,
            retrain=args.train,
            skip_lstm=args.skip_lstm,
            tuning_method=args.tuning_method,
            tuning_trials=args.tuning_trials,
            lstm_epochs=args.lstm_epochs,
            execute_orders=args.execute_orders,
            confirm_live=args.i_understand_live,
            notify=not args.no_notify,
            force_summary_notify=args.force_summary_notify,
            export_offline_snapshot=args.export_offline_snapshot,
            symbols=args.symbols,
            start_date=args.start_date,
        )
        return 0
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
