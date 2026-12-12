"""Multi-model training, hyperparameter tuning, calibration, and decision rules.

Phase 3 module for Aegis Alpha:
- Chronological time-series split with 16-bar (4h) embargo before split boundaries
  (Train: 2020-2024, Validation: 2025, Test: 2026).
- Naive baselines: SymbolBaseRateBaseline and VolatilityOnlyBaseline.
- Linear baseline: Imputed + Standardized LogisticRegression (C in {0.01, 0.1, 1.0}).
- Lecture baselines: DecisionTreeClassifier, RandomForestClassifier.
- Advanced models: Hyperparameter-tuned XGBClassifier (Optuna or RandomizedSearchCV)
  and PyTorch LSTM sequence classifier operating on per-symbol sliding windows.
- Refits final test-period tabular models on Train + Validation using fixed
  hyperparameters and best validation iteration count.
- Platt probability calibration on Validation and monthly signal-rate drift audit.
- Standalone CLI execution via python -m src.train.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DATA_DIR,
    DB_PATH,
    EMBARGO_BARS,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_START_ISO,
    TIMEFRAME_MS,
    TRAIN_END_ISO,
    VAL_END_ISO,
    VAL_START_ISO,
    configure_logging,
    ensure_directories,
)
from src.features import (
    DUMMIES,
    FEATURE_COLS,
    NUMERIC,
    SYMBOL_DUMMIES,
    TARGET_COL,
    TO_PREDICT,
    build_features_from_sqlite,
    load_dataframe,
    save_dataframe,
)

logger = logging.getLogger("aegis_alpha.train")

RANDOM_STATE = 42
LSTM_SEQ_LEN = 16  # 16 * 15m = 4 hours of sequential market context
VOLATILITY_BASELINE_COLS = [
    "vol_1h",
    "vol_4h",
    "vol_24h",
    "atr_pct_14",
    "bb_bandwidth",
] + list(SYMBOL_DUMMIES)


@dataclass
class ChronologicalSplit:
    """Container holding strictly ordered Train, Validation, and Test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    split_mode: str
    embargo_bars: int = EMBARGO_BARS


class SymbolBaseRateBaseline:
    """Naive baseline predicting each symbol's training positive target frequency."""

    def __init__(self) -> None:
        self.symbol_rates: dict[str, float] = {}
        self.global_rate: float = 0.5

    def fit(self, df: pd.DataFrame, target_col: str = TARGET_COL) -> "SymbolBaseRateBaseline":
        self.global_rate = float(df[target_col].mean())
        self.symbol_rates = {
            str(sym): float(grp[target_col].mean())
            for sym, grp in df.groupby("symbol")
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.symbol_rates.get(str(sym), self.global_rate) for sym in df["symbol"]],
            dtype=float,
        )


def chronological_split(
    df: pd.DataFrame,
    train_end_iso: str = TRAIN_END_ISO,
    val_start_iso: str = VAL_START_ISO,
    val_end_iso: str = VAL_END_ISO,
    test_start_iso: str = TEST_START_ISO,
    embargo_bars: int = EMBARGO_BARS,
    timeframe_ms: int = TIMEFRAME_MS,
) -> ChronologicalSplit:
    """Split labelled dataset chronologically with an embargo before split boundaries.

    Drops embargo_bars * timeframe_ms (default 16 bars = 4h) prior to the
    Validation and Test boundaries so forward 4h labels in Train/Val never
    overlap into the next split.
    """
    labelled = df.dropna(subset=TO_PREDICT).copy()
    labelled[TARGET_COL] = labelled[TARGET_COL].astype(int)
    ordered = labelled.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    dt = pd.to_datetime(ordered["datetime"], utc=True)

    embargo_delta = pd.Timedelta(milliseconds=embargo_bars * timeframe_ms)
    train_end = pd.Timestamp(train_end_iso) - embargo_delta
    val_start = pd.Timestamp(val_start_iso)
    val_end = pd.Timestamp(val_end_iso) - embargo_delta
    test_start = pd.Timestamp(test_start_iso)

    train_df = ordered[dt <= train_end].copy()
    val_df = ordered[(dt >= val_start) & (dt <= val_end)].copy()
    test_df = ordered[dt >= test_start].copy()

    if len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0:
        logger.info(
            "Applied canonical chronological split (embargo=%d bars): train=%d, val=%d, test=%d.",
            embargo_bars,
            len(train_df),
            len(val_df),
            len(test_df),
        )
        return ChronologicalSplit(
            train=train_df,
            val=val_df,
            test=test_df,
            split_mode="canonical_2020_2024_train_2025_val_2026_test",
            embargo_bars=embargo_bars,
        )

    logger.warning(
        "Dataset span does not cover all canonical 2020-2026 windows; "
        "applying chronological 70/15/15 timestamp fallback split (embargo=%d bars).",
        embargo_bars,
    )
    unique_ts = np.sort(ordered["timestamp"].unique())
    if len(unique_ts) < 10:
        raise ValueError("Dataset has too few unique timestamps for chronological splitting.")

    idx_train = int(len(unique_ts) * 0.70)
    idx_val = int(len(unique_ts) * 0.85)
    ts_train_cutoff = unique_ts[max(idx_train - 1, 0)]
    ts_val_cutoff = unique_ts[max(idx_val - 1, idx_train)]
    embargo_ms = embargo_bars * timeframe_ms

    # Drop embargo window only if sufficient bars remain
    train_emb_cutoff = ts_train_cutoff - embargo_ms
    val_emb_cutoff = ts_val_cutoff - embargo_ms
    if (ordered["timestamp"] <= train_emb_cutoff).sum() >= 20:
        train_df = ordered[ordered["timestamp"] <= train_emb_cutoff].copy()
    else:
        train_df = ordered[ordered["timestamp"] <= ts_train_cutoff].copy()

    if ((ordered["timestamp"] > ts_train_cutoff) & (ordered["timestamp"] <= val_emb_cutoff)).sum() >= 10:
        val_df = ordered[
            (ordered["timestamp"] > ts_train_cutoff) & (ordered["timestamp"] <= val_emb_cutoff)
        ].copy()
    else:
        val_df = ordered[
            (ordered["timestamp"] > ts_train_cutoff) & (ordered["timestamp"] <= ts_val_cutoff)
        ].copy()

    test_df = ordered[ordered["timestamp"] > ts_val_cutoff].copy()

    return ChronologicalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        split_mode="fallback_chronological_70_15_15",
        embargo_bars=embargo_bars,
    )


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.50,
    high_prob_threshold: float = 0.65,
) -> dict[str, float]:
    """Compute binary classification metrics including base rate, lift, and Brier score."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_hat = (y_p >= threshold).astype(int)
    y_high = (y_p > high_prob_threshold).astype(int)

    base_rate = float(y_t.mean()) if len(y_t) > 0 else 0.0
    prec = float(precision_score(y_t, y_hat, zero_division=0))
    prec_065 = float(precision_score(y_t, y_high, zero_division=0))

    try:
        auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.5
    except ValueError:
        auc = 0.5

    return {
        "base_rate": round(base_rate, 5),
        "roc_auc": round(auc, 5),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 5) if len(y_t) > 0 else 0.0,
        "accuracy": round(float(accuracy_score(y_t, y_hat)), 5),
        "precision": round(prec, 5),
        "lift": round(prec / base_rate, 3) if base_rate > 0 else 0.0,
        "recall": round(float(recall_score(y_t, y_hat, zero_division=0)), 5),
        "f1": round(float(f1_score(y_t, y_hat, zero_division=0)), 5),
        "precision_at_065": round(prec_065, 5),
        "lift_at_065": round(prec_065 / base_rate, 3) if base_rate > 0 else 0.0,
        "signals_at_065": int(y_high.sum()),
    }


def evaluate_binary_signal(
    y_true: np.ndarray | pd.Series,
    signal: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Evaluate a discrete 0/1 trading rule signal against ground truth with lift."""
    y_t = np.asarray(y_true, dtype=int)
    sig = np.asarray(signal, dtype=int)
    base_rate = float(y_t.mean()) if len(y_t) > 0 else 0.0
    prec = float(precision_score(y_t, sig, zero_division=0))
    return {
        "signal_count": int(sig.sum()),
        "signal_rate": round(float(sig.mean()), 5),
        "base_rate": round(base_rate, 5),
        "precision": round(prec, 5),
        "lift": round(prec / base_rate, 3) if base_rate > 0 else 0.0,
        "recall": round(float(recall_score(y_t, sig, zero_division=0)), 5),
        "f1": round(float(f1_score(y_t, sig, zero_division=0)), 5),
    }


def train_volatility_only_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Naive Baseline: LogisticRegression using only volatility features + symbol dummies."""
    cols = [c for c in VOLATILITY_BASELINE_COLS if c in X_train.columns]
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.1,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(X_train[cols], y_train)
    return pipe


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
) -> tuple[Pipeline, float]:
    """Linear Baseline: SimpleImputer + StandardScaler + LogisticRegression."""
    best_c = float(c_grid[0])
    best_auc = -1.0
    best_pipe: Pipeline | None = None

    for c_val in c_grid:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=float(c_val),
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            prob = pipe.predict_proba(X_val)[:, 1]
            auc = float(roc_auc_score(y_val, prob))
        else:
            auc = 0.5
        if auc > best_auc:
            best_auc = auc
            best_c = float(c_val)
            best_pipe = pipe

    assert best_pipe is not None
    logger.info("Trained LogisticRegression linear baseline (best_C=%s, val_auc=%.5f).", best_c, best_auc)
    return best_pipe, best_c


def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> DecisionTreeClassifier:
    """Train Lecture Baseline 1: Depth-regularized DecisionTreeClassifier."""
    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=50,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Trained Baseline DecisionTreeClassifier (max_depth=10).")
    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 150,
) -> RandomForestClassifier:
    """Train Lecture Baseline 2: Bagged RandomForestClassifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Trained Baseline RandomForestClassifier (n_estimators=%d).", n_estimators)
    return model


def train_tuned_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    tuning_method: str = "optuna",
    n_trials: int = 12,
) -> tuple[Any, dict[str, Any], int]:
    """Train Advanced Model 1: Hyperparameter-tuned XGBClassifier.

    Returns (model, best_params, best_iteration).
    """
    from xgboost import XGBClassifier

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = float(neg_count / pos_count)

    best_params: dict[str, Any] = {
        "n_estimators": 350,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    }

    use_optuna = tuning_method == "optuna"
    if use_optuna:
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("optuna not installed; falling back to RandomizedSearchCV.")
            use_optuna = False

    if use_optuna and n_trials > 0:
        import optuna

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
                "min_child_weight": trial.suggest_int("min_child_weight", 5, 60),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            }
            clf = XGBClassifier(
                **params,
                scale_pos_weight=scale_pos_weight,
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                early_stopping_rounds=25,
            )
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            val_prob = clf.predict_proba(X_val)[:, 1]
            return float(roc_auc_score(y_val, val_prob)) if len(np.unique(y_val)) > 1 else 0.5

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_params.update(study.best_params)
        logger.info(
            "Optuna XGBoost tuning finished (%d trials): best val ROC-AUC=%.5f | params=%s",
            n_trials,
            study.best_value,
            best_params,
        )
    elif n_trials > 0:
        param_dist = {
            "n_estimators": [150, 250, 350, 450],
            "max_depth": [4, 5, 6, 7],
            "learning_rate": [0.02, 0.05, 0.08, 0.12],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "min_child_weight": [10, 25, 50],
            "reg_alpha": [0.0, 0.2, 1.0],
            "reg_lambda": [1.0, 2.5, 5.0],
        }
        base_xgb = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        tscv = TimeSeriesSplit(n_splits=3)
        search = RandomizedSearchCV(
            estimator=base_xgb,
            param_distributions=param_dist,
            n_iter=min(n_trials, 20),
            scoring="roc_auc",
            cv=tscv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_params.update(search.best_params_)
        logger.info(
            "RandomizedSearchCV XGBoost tuning finished: best CV ROC-AUC=%.5f | params=%s",
            search.best_score_,
            best_params,
        )

    val_model = XGBClassifier(
        **best_params,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        early_stopping_rounds=30,
    )
    val_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    best_iter = getattr(val_model, "best_iteration", None)
    effective_trees = int(best_iter + 1) if best_iter is not None else int(best_params["n_estimators"])
    effective_trees = max(effective_trees, 25)
    return val_model, best_params, effective_trees


def refit_xgboost_full(
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    best_params: dict[str, Any],
    n_estimators: int,
) -> Any:
    """Refit XGBoost on Train + Validation using fixed params and iteration count."""
    from xgboost import XGBClassifier

    pos_count = max(int((y_train_val == 1).sum()), 1)
    neg_count = max(int((y_train_val == 0).sum()), 1)
    scale_pos_weight = float(neg_count / pos_count)

    params = dict(best_params)
    params["n_estimators"] = int(n_estimators)

    model = XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_val, y_train_val, verbose=False)
    logger.info("Refitted XGBoost on Train+Val (%d rows, n_estimators=%d).", len(X_train_val), n_estimators)
    return model


def fit_platt_calibrator(
    raw_probs: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
) -> LogisticRegression:
    """Fit a 1D Platt scaling calibrator on validation predictions."""
    x = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(x / (1.0 - x)).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE)
    cal.fit(logits, np.asarray(y_true, dtype=int))
    return cal


def apply_platt_calibrator(
    calibrator: LogisticRegression,
    raw_probs: np.ndarray | pd.Series,
) -> np.ndarray:
    """Transform raw model scores into calibrated probabilities."""
    x = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(x / (1.0 - x)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def check_threshold_drift(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    signal_col: str = "pred_custom_rule",
) -> dict[str, Any]:
    """Audit monthly signal-rate drift between validation and test splits."""
    def _monthly_rates(df_in: pd.DataFrame) -> list[dict[str, Any]]:
        if df_in.empty:
            return []
        work = df_in[["datetime_utc", signal_col]].copy()
        work["year_month"] = pd.to_datetime(work["datetime_utc"], utc=True).dt.strftime("%Y-%m")
        rows: list[dict[str, Any]] = []
        for ym, grp in work.groupby("year_month", sort=True):
            rows.append(
                {
                    "year_month": str(ym),
                    "rows": int(len(grp)),
                    "signals": int(grp[signal_col].sum()),
                    "signal_rate": round(float(grp[signal_col].mean()), 5),
                }
            )
        return rows

    val_months = _monthly_rates(val_df)
    test_months = _monthly_rates(test_df)
    val_rates = [m["signal_rate"] for m in val_months]
    min_val_rate = min(val_rates) if val_rates else 0.0
    max_val_rate = max(val_rates) if val_rates else 1.0

    flagged_months: list[dict[str, Any]] = []
    for m in test_months:
        rate = m["signal_rate"]
        if (min_val_rate > 0 and rate < 0.5 * min_val_rate) or (
            max_val_rate > 0 and rate > 2.0 * max_val_rate
        ):
            flagged_months.append(m)

    return {
        "val_monthly_signal_rates": val_months,
        "test_monthly_signal_rates": test_months,
        "val_rate_range": [min_val_rate, max_val_rate],
        "flagged_drift_months": flagged_months,
    }


def _build_lstm_class() -> Any:
    """Lazily define PyTorch CryptoLSTMClassifier to keep module import lightweight."""
    import torch
    import torch.nn as nn

    class CryptoLSTMClassifier(nn.Module):
        """Multi-layer LSTM sequence classifier for 15m cryptocurrency feature windows."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 2,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.dropout_rate = dropout

            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            last_step = self.norm(out[:, -1, :])
            return self.head(last_step).squeeze(-1)

    return CryptoLSTMClassifier


def _prepare_symbol_sequences(
    df: pd.DataFrame,
    scaler: StandardScaler,
    feature_cols: list[str],
    seq_len: int = LSTM_SEQ_LEN,
    include_target: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Build sliding windows strictly inside each symbol without cross-asset bleed."""
    scaled_all = scaler.transform(df[feature_cols].to_numpy(dtype=np.float32))
    scaled_all = np.clip(scaled_all, -10.0, 10.0)

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []

    positions = np.arange(len(df))
    symbols = df["symbol"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    targets = (
        df[TARGET_COL].to_numpy(dtype=np.float32)
        if include_target and TARGET_COL in df.columns
        else None
    )

    for sym in np.unique(symbols):
        mask = np.where(symbols == sym)[0]
        order = mask[np.argsort(timestamps[mask])]
        if len(order) < seq_len:
            continue

        sym_x = scaled_all[order]
        windows = np.lib.stride_tricks.sliding_window_view(
            sym_x, window_shape=seq_len, axis=0
        )
        windows = np.transpose(windows, (0, 2, 1))
        end_positions = positions[order[seq_len - 1 :]]

        x_chunks.append(windows)
        pos_chunks.append(end_positions)
        if targets is not None:
            y_chunks.append(targets[order[seq_len - 1 :]])

    if not x_chunks:
        empty_x = np.zeros((0, seq_len, len(feature_cols)), dtype=np.float32)
        empty_y = np.zeros((0,), dtype=np.float32) if include_target else None
        return empty_x, empty_y, np.zeros((0,), dtype=np.int64)

    X_seq = np.concatenate(x_chunks, axis=0)
    pos_all = np.concatenate(pos_chunks, axis=0)
    y_seq = np.concatenate(y_chunks, axis=0) if targets is not None else None
    return X_seq, y_seq, pos_all


def predict_lstm_probabilities(
    model: Any,
    scaler: StandardScaler,
    df: pd.DataFrame,
    feature_cols: list[str] = NUMERIC,
    seq_len: int = LSTM_SEQ_LEN,
    batch_size: int = 1024,
    fallback_prob: float = 0.5,
) -> np.ndarray:
    """Run batched LSTM inference and align predictions back to DataFrame row order."""
    import torch

    probs = np.full(len(df), fallback_prob, dtype=np.float64)
    X_seq, _, row_positions = _prepare_symbol_sequences(
        df=df,
        scaler=scaler,
        feature_cols=feature_cols,
        seq_len=seq_len,
        include_target=False,
    )
    if len(X_seq) == 0:
        return probs

    device = next(model.parameters()).device
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(X_seq[start : start + batch_size], dtype=np.float32)
            ).to(device)
            logits = model(batch)
            batch_probs = torch.sigmoid(logits).cpu().numpy()
            preds.append(batch_probs)

    probs[row_positions] = np.concatenate(preds, axis=0)
    return probs


def train_pytorch_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str] = NUMERIC,
    seq_len: int = LSTM_SEQ_LEN,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
    epochs: int = 8,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    max_train_windows: int = 150000,
) -> tuple[Any, StandardScaler, dict[str, Any]]:
    """Train Advanced Model 2: PyTorch LSTM sequence classifier."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].to_numpy(dtype=np.float32))

    X_train_seq, y_train_seq, _ = _prepare_symbol_sequences(
        df=train_df, scaler=scaler, feature_cols=feature_cols, seq_len=seq_len, include_target=True
    )
    X_val_seq, y_val_seq, _ = _prepare_symbol_sequences(
        df=val_df, scaler=scaler, feature_cols=feature_cols, seq_len=seq_len, include_target=True
    )

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        raise ValueError("Insufficient sequence windows to train PyTorch LSTM.")

    if len(X_train_seq) > max_train_windows:
        logger.info(
            "Subsampling most recent %d LSTM training windows out of %d for training speed.",
            max_train_windows,
            len(X_train_seq),
        )
        X_train_seq = X_train_seq[-max_train_windows:]
        y_train_seq = y_train_seq[-max_train_windows:]

    train_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train_seq, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_train_seq, dtype=np.float32)),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    CryptoLSTMClassifier = _build_lstm_class()
    model = CryptoLSTMClassifier(
        input_dim=len(feature_cols),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    pos_rate = float(np.clip(y_train_seq.mean(), 1e-4, 1.0 - 1e-4))
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_auc = -1.0
    best_state_dict: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        val_probs = predict_lstm_probabilities(
            model=model,
            scaler=scaler,
            df=val_df,
            feature_cols=feature_cols,
            seq_len=seq_len,
        )
        val_auc = (
            float(roc_auc_score(val_df[TARGET_COL].to_numpy(), val_probs))
            if len(np.unique(val_df[TARGET_COL])) > 1
            else 0.5
        )
        avg_loss = running_loss / max(n_batches, 1)
        scheduler.step(val_auc)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), "val_auc": round(val_auc, 5)})
        logger.info(
            "LSTM Epoch %d/%d | train_loss=%.5f | val_roc_auc=%.5f | device=%s",
            epoch,
            epochs,
            avg_loss,
            val_auc,
            device,
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.to(torch.device("cpu"))

    lstm_config = {
        "input_dim": len(feature_cols),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "seq_len": seq_len,
        "feature_cols": list(feature_cols),
        "best_val_auc": round(best_val_auc, 5),
        "history": history,
    }
    return model, scaler, lstm_config


def apply_custom_decision_rules(
    df: pd.DataFrame,
    prob_col: str = "pred_prob_ensemble",
    baseline_prob_col: str = "pred_prob_xgb",
    baseline_threshold: float = 0.55,
    custom_prob_threshold: float = 0.65,
    max_fear_greed: float = 45.0,
    max_rsi: float = 70.0,
) -> pd.DataFrame:
    """Attach baseline and custom high-probability trading decision rules."""
    out = df.copy()
    base_col = baseline_prob_col if baseline_prob_col in out.columns else prob_col
    out["pred_baseline"] = (out[base_col] >= baseline_threshold).astype(int)

    prob_cond = out[prob_col] > custom_prob_threshold
    fg_cond = out["fg_value"] < max_fear_greed
    vol_cond = out["volatility_regime"] != "extreme"
    rsi_cond = out["rsi_14"] < max_rsi

    out["pred_custom_rule"] = (prob_cond & fg_cond & vol_cond & rsi_cond).astype(int)
    return out


def save_lstm_checkpoint(model: Any, lstm_config: dict[str, Any], path: Path) -> None:
    """Save PyTorch LSTM weights and architecture config."""
    import torch

    torch.save({"state_dict": model.state_dict(), "config": lstm_config}, path)


def load_lstm_checkpoint(path: Path) -> tuple[Any, dict[str, Any]]:
    """Restore PyTorch LSTM classifier from checkpoint."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    CryptoLSTMClassifier = _build_lstm_class()
    model = CryptoLSTMClassifier(
        input_dim=cfg["input_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg


def train_all_models(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    tuning_method: str = "optuna",
    tuning_trials: int = 12,
    train_lstm: bool = True,
    lstm_epochs: int = 6,
    rf_estimators: int = 150,
    refit_train_val: bool = True,
) -> dict[str, Any]:
    """Train baselines + advanced models, calibrate on validation, refit on train+val, and save."""
    ensure_directories()
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = chronological_split(df)
    X_train, y_train = split.train[FEATURE_COLS], split.train[TARGET_COL]
    X_val, y_val = split.val[FEATURE_COLS], split.val[TARGET_COL]
    X_test, y_test = split.test[FEATURE_COLS], split.test[TARGET_COL]

    # 1. Naive Baselines
    base_rate_model = SymbolBaseRateBaseline().fit(split.train)
    br_val_prob = base_rate_model.predict_proba(split.val)
    br_test_prob = base_rate_model.predict_proba(split.test)

    vol_cols = [c for c in VOLATILITY_BASELINE_COLS if c in X_train.columns]
    vol_model = train_volatility_only_baseline(X_train, y_train)
    vol_val_prob = vol_model.predict_proba(X_val[vol_cols])[:, 1]
    vol_test_prob = vol_model.predict_proba(X_test[vol_cols])[:, 1]

    # 2. Linear Baseline: LogisticRegression
    lr_model, lr_best_c = train_logistic_regression(X_train, y_train, X_val, y_val)
    lr_val_prob = lr_model.predict_proba(X_val)[:, 1]
    lr_test_prob = lr_model.predict_proba(X_test)[:, 1]

    # 3. Lecture Baselines: DecisionTree & RandomForest
    dt_model = train_decision_tree(X_train, y_train)
    dt_val_prob = dt_model.predict_proba(X_val)[:, 1]

    rf_model = train_random_forest(X_train, y_train, n_estimators=rf_estimators)
    rf_val_prob = rf_model.predict_proba(X_val)[:, 1]

    # 4. Advanced Model 1: Tuned XGBClassifier
    xgb_val_model, xgb_best_params, xgb_best_trees = train_tuned_xgboost(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        tuning_method=tuning_method,
        n_trials=tuning_trials,
    )
    xgb_val_prob = xgb_val_model.predict_proba(X_val)[:, 1]

    # 5. Advanced Model 2: Optional PyTorch LSTM
    lstm_trained = False
    lstm_cfg: dict[str, Any] = {}
    lstm_val_prob: np.ndarray | None = None
    lstm_test_prob: np.ndarray | None = None

    if train_lstm:
        try:
            lstm_model, lstm_scaler, lstm_cfg = train_pytorch_lstm(
                train_df=split.train,
                val_df=split.val,
                feature_cols=NUMERIC,
                seq_len=LSTM_SEQ_LEN,
                epochs=lstm_epochs,
            )
            lstm_val_prob = predict_lstm_probabilities(
                model=lstm_model,
                scaler=lstm_scaler,
                df=split.val,
                feature_cols=NUMERIC,
                seq_len=LSTM_SEQ_LEN,
            )
            lstm_test_prob = predict_lstm_probabilities(
                model=lstm_model,
                scaler=lstm_scaler,
                df=split.test,
                feature_cols=NUMERIC,
                seq_len=LSTM_SEQ_LEN,
            )
            save_lstm_checkpoint(lstm_model, lstm_cfg, out_dir / "lstm_classifier.pt")
            joblib.dump(lstm_scaler, out_dir / "lstm_scaler.joblib")
            lstm_trained = True
        except Exception as exc:
            logger.warning("PyTorch LSTM training skipped/failed (%s); using XGBoost ensemble.", exc)

    # 6. Refit final tabular models on Train + Validation for Test evaluation & production
    if refit_train_val:
        train_val_df = pd.concat([split.train, split.val], axis=0, ignore_index=True)
        X_tv, y_tv = train_val_df[FEATURE_COLS], train_val_df[TARGET_COL]

        dt_final = train_decision_tree(X_tv, y_tv)
        rf_final = train_random_forest(X_tv, y_tv, n_estimators=rf_estimators)
        lr_final, _ = train_logistic_regression(X_tv, y_tv, c_grid=(lr_best_c,))
        xgb_final = refit_xgboost_full(
            X_tv, y_tv, best_params=xgb_best_params, n_estimators=xgb_best_trees
        )
    else:
        dt_final = dt_model
        rf_final = rf_model
        lr_final = lr_model
        xgb_final = xgb_val_model

    dt_test_prob = dt_final.predict_proba(X_test)[:, 1]
    rf_test_prob = rf_final.predict_proba(X_test)[:, 1]
    lr_test_prob = lr_final.predict_proba(X_test)[:, 1]
    xgb_test_prob = xgb_final.predict_proba(X_test)[:, 1]

    joblib.dump(lr_final, out_dir / "logistic_regression.joblib")
    joblib.dump(dt_final, out_dir / "decision_tree.joblib")
    joblib.dump(rf_final, out_dir / "random_forest.joblib")
    joblib.dump(xgb_final, out_dir / "xgboost_tuned.joblib")

    val_preds = split.val.copy()
    test_preds = split.test.copy()

    val_preds["pred_prob_lr"] = lr_val_prob
    val_preds["pred_prob_dt"] = dt_val_prob
    val_preds["pred_prob_rf"] = rf_val_prob
    val_preds["pred_prob_xgb"] = xgb_val_prob

    test_preds["pred_prob_lr"] = lr_test_prob
    test_preds["pred_prob_dt"] = dt_test_prob
    test_preds["pred_prob_rf"] = rf_test_prob
    test_preds["pred_prob_xgb"] = xgb_test_prob

    if lstm_trained and lstm_val_prob is not None and lstm_test_prob is not None:
        val_preds["pred_prob_lstm"] = lstm_val_prob
        test_preds["pred_prob_lstm"] = lstm_test_prob
        val_preds["pred_prob_ensemble"] = 0.65 * xgb_val_prob + 0.35 * lstm_val_prob
        test_preds["pred_prob_ensemble"] = 0.65 * xgb_test_prob + 0.35 * lstm_test_prob
    else:
        val_preds["pred_prob_lstm"] = np.nan
        test_preds["pred_prob_lstm"] = np.nan
        val_preds["pred_prob_ensemble"] = xgb_val_prob
        test_preds["pred_prob_ensemble"] = xgb_test_prob

    # Fit Platt calibrator strictly on Validation predictions
    if len(np.unique(y_val)) > 1:
        calibrator = fit_platt_calibrator(val_preds["pred_prob_ensemble"], y_val)
        val_preds["pred_prob_calibrated"] = apply_platt_calibrator(
            calibrator, val_preds["pred_prob_ensemble"]
        )
        test_preds["pred_prob_calibrated"] = apply_platt_calibrator(
            calibrator, test_preds["pred_prob_ensemble"]
        )
        joblib.dump(calibrator, out_dir / "platt_calibrator.joblib")
    else:
        val_preds["pred_prob_calibrated"] = val_preds["pred_prob_ensemble"]
        test_preds["pred_prob_calibrated"] = test_preds["pred_prob_ensemble"]

    val_preds = apply_custom_decision_rules(val_preds)
    test_preds = apply_custom_decision_rules(test_preds)

    # Validation quantile cutoff matching top signal frequency (for drift monitoring)
    val_top_rate = max(float(val_preds["pred_custom_rule"].mean()), 1e-4)
    val_quantile_cutoff = float(val_preds["pred_prob_ensemble"].quantile(1.0 - val_top_rate))
    drift_report = check_threshold_drift(val_preds, test_preds, signal_col="pred_custom_rule")

    metrics: dict[str, Any] = {
        "split_mode": split.split_mode,
        "embargo_bars": split.embargo_bars,
        "refit_train_val": refit_train_val,
        "tuning_trials_attempted": tuning_trials,
        "row_counts": {
            "train": int(len(split.train)),
            "val": int(len(split.val)),
            "test": int(len(split.test)),
        },
        "validation": {
            "symbol_base_rate": evaluate_predictions(y_val, br_val_prob),
            "volatility_only": evaluate_predictions(y_val, vol_val_prob),
            "logistic_regression": evaluate_predictions(y_val, lr_val_prob),
            "decision_tree": evaluate_predictions(y_val, dt_val_prob),
            "random_forest": evaluate_predictions(y_val, rf_val_prob),
            "xgboost_tuned": evaluate_predictions(y_val, xgb_val_prob),
            "ensemble": evaluate_predictions(y_val, val_preds["pred_prob_ensemble"]),
            "ensemble_calibrated": evaluate_predictions(y_val, val_preds["pred_prob_calibrated"]),
            "rule_baseline": evaluate_binary_signal(y_val, val_preds["pred_baseline"]),
            "rule_custom": evaluate_binary_signal(y_val, val_preds["pred_custom_rule"]),
        },
        "test": {
            "symbol_base_rate": evaluate_predictions(y_test, br_test_prob),
            "volatility_only": evaluate_predictions(y_test, vol_test_prob),
            "logistic_regression": evaluate_predictions(y_test, lr_test_prob),
            "decision_tree": evaluate_predictions(y_test, dt_test_prob),
            "random_forest": evaluate_predictions(y_test, rf_test_prob),
            "xgboost_tuned": evaluate_predictions(y_test, xgb_test_prob),
            "ensemble": evaluate_predictions(y_test, test_preds["pred_prob_ensemble"]),
            "ensemble_calibrated": evaluate_predictions(y_test, test_preds["pred_prob_calibrated"]),
            "rule_baseline": evaluate_binary_signal(y_test, test_preds["pred_baseline"]),
            "rule_custom": evaluate_binary_signal(y_test, test_preds["pred_custom_rule"]),
        },
        "logistic_best_c": lr_best_c,
        "xgboost_best_params": xgb_best_params,
        "xgboost_best_trees": xgb_best_trees,
        "val_quantile_cutoff": round(val_quantile_cutoff, 5),
        "threshold_drift": drift_report,
        "lstm_trained": lstm_trained,
        "lstm_config": lstm_cfg,
        "feature_counts": {
            "TO_PREDICT": len(TO_PREDICT),
            "NUMERIC": len(NUMERIC),
            "DUMMIES": len(DUMMIES),
            "TOTAL": len(FEATURE_COLS),
        },
    }

    if lstm_trained and lstm_val_prob is not None and lstm_test_prob is not None:
        metrics["validation"]["lstm"] = evaluate_predictions(y_val, lstm_val_prob)
        metrics["test"]["lstm"] = evaluate_predictions(y_test, lstm_test_prob)

    for report_dir in (out_dir, REPORTS_DIR):
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "model_metadata.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )

    keep_cols = [
        c
        for c in [
            "symbol",
            "timestamp",
            "datetime_utc",
            "datetime",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "rsi_14",
            "atr_pct_14",
            "vol_24h",
            "ema_50_200_ratio",
            "vwap_ratio",
            "fg_value",
            "sentiment_regime",
            "volatility_regime",
            "next_open",
            "future_return_15m",
            "future_return_4h",
            TARGET_COL,
            "pred_prob_lr",
            "pred_prob_dt",
            "pred_prob_rf",
            "pred_prob_xgb",
            "pred_prob_lstm",
            "pred_prob_ensemble",
            "pred_prob_calibrated",
            "pred_baseline",
            "pred_custom_rule",
        ]
        if c in val_preds.columns
    ]
    val_preds_path = save_dataframe(val_preds[keep_cols], out_dir / "predictions_val.parquet")
    preds_path = save_dataframe(test_preds[keep_cols], out_dir / "predictions_test.parquet")
    logger.info(
        "Saved model metadata and predictions (val=%s, test=%s).",
        val_preds_path,
        preds_path,
    )

    return {
        "metrics": metrics,
        "val_predictions": val_preds,
        "test_predictions": test_preds,
        "val_predictions_path": str(val_preds_path),
        "predictions_path": str(preds_path),
    }


def predict_with_saved_models(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Load persisted model artifacts and generate predictions + custom decision rules."""
    out_dir = Path(models_dir)
    xgb_path = out_dir / "xgboost_tuned.joblib"
    if not xgb_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {xgb_path}. Run training first."
        )

    out = df.copy()
    X = out[FEATURE_COLS]

    xgb_model = joblib.load(xgb_path)
    out["pred_prob_xgb"] = xgb_model.predict_proba(X)[:, 1]

    for name, col in [
        ("logistic_regression.joblib", "pred_prob_lr"),
        ("decision_tree.joblib", "pred_prob_dt"),
        ("random_forest.joblib", "pred_prob_rf"),
    ]:
        p = out_dir / name
        if p.exists():
            out[col] = joblib.load(p).predict_proba(X)[:, 1]

    lstm_pt = out_dir / "lstm_classifier.pt"
    lstm_scaler_path = out_dir / "lstm_scaler.joblib"
    if lstm_pt.exists() and lstm_scaler_path.exists():
        try:
            lstm_model, lstm_cfg = load_lstm_checkpoint(lstm_pt)
            lstm_scaler = joblib.load(lstm_scaler_path)
            out["pred_prob_lstm"] = predict_lstm_probabilities(
                model=lstm_model,
                scaler=lstm_scaler,
                df=out,
                feature_cols=lstm_cfg.get("feature_cols", NUMERIC),
                seq_len=int(lstm_cfg.get("seq_len", LSTM_SEQ_LEN)),
            )
            out["pred_prob_ensemble"] = 0.65 * out["pred_prob_xgb"] + 0.35 * out["pred_prob_lstm"]
        except Exception as exc:
            logger.warning("Failed to run LSTM inference (%s); falling back to XGBoost.", exc)
            out["pred_prob_ensemble"] = out["pred_prob_xgb"]
    else:
        out["pred_prob_ensemble"] = out["pred_prob_xgb"]

    cal_path = out_dir / "platt_calibrator.joblib"
    if cal_path.exists():
        calibrator = joblib.load(cal_path)
        out["pred_prob_calibrated"] = apply_platt_calibrator(calibrator, out["pred_prob_ensemble"])
    else:
        out["pred_prob_calibrated"] = out["pred_prob_ensemble"]

    out = apply_custom_decision_rules(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI for Phase 3 multi-model training."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Train Aegis Alpha models.")
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument("--input-parquet", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--tuning-method", choices=["optuna", "random_search"], default="optuna")
    parser.add_argument("--tuning-trials", type=int, default=12)
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--lstm-epochs", type=int, default=6)
    args = parser.parse_args(argv)

    if args.input_parquet and Path(args.input_parquet).exists():
        df = load_dataframe(args.input_parquet)
    elif (DATA_DIR / "offline_snapshot.parquet").exists() and not Path(args.db_path).exists():
        df = load_dataframe(DATA_DIR / "offline_snapshot.parquet")
    else:
        df = build_features_from_sqlite(db_path=args.db_path, drop_na_target=False)

    res = train_all_models(
        df=df,
        models_dir=args.models_dir,
        tuning_method=args.tuning_method,
        tuning_trials=args.tuning_trials,
        train_lstm=not args.skip_lstm,
        lstm_epochs=args.lstm_epochs,
    )
    print(json.dumps(res["metrics"]["validation"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
