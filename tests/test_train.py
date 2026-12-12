"""Training split embargo, baselines, calibration, and decision rule tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import EMBARGO_BARS, TIMEFRAME_MS
from src.features import TARGET_COL, build_feature_dataframe
from src.train import (
    SymbolBaseRateBaseline,
    apply_custom_decision_rules,
    apply_platt_calibrator,
    chronological_split,
    evaluate_predictions,
    fit_platt_calibrator,
    train_logistic_regression,
    train_volatility_only_baseline,
)
from tests.conftest import make_fear_greed_series, make_ohlcv_panel


def test_chronological_split_embargo_removes_boundary_overlap() -> None:
    """Train/Val and Val/Test boundaries must preserve at least EMBARGO_BARS separation."""
    base = make_ohlcv_panel(bars=500, symbols=("BTC/USDT", "ETH/USDT"), seed=11)
    fg = make_fear_greed_series(base, seed=11)
    df = build_feature_dataframe(base, fg, drop_na_target=False)

    split = chronological_split(df, embargo_bars=EMBARGO_BARS)
    train_max = int(split.train["timestamp"].max())
    val_min = int(split.val["timestamp"].min())
    val_max = int(split.val["timestamp"].max())
    test_min = int(split.test["timestamp"].min())

    assert (val_min - train_max) >= EMBARGO_BARS * TIMEFRAME_MS
    assert (test_min - val_max) >= EMBARGO_BARS * TIMEFRAME_MS


def test_naive_linear_baselines_and_platt_calibration() -> None:
    """Verify SymbolBaseRate, VolatilityOnly, LogisticRegression, and Platt calibrator."""
    base = make_ohlcv_panel(bars=450, symbols=("BTC/USDT", "ETH/USDT"), seed=22)
    fg = make_fear_greed_series(base, seed=22)
    df = build_feature_dataframe(base, fg, drop_na_target=False)
    split = chronological_split(df)

    br = SymbolBaseRateBaseline().fit(split.train)
    br_probs = br.predict_proba(split.val)
    assert len(br_probs) == len(split.val)
    assert np.all((br_probs >= 0.0) & (br_probs <= 1.0))

    from src.train import VOLATILITY_BASELINE_COLS
    from src.features import FEATURE_COLS

    vol_cols = [c for c in VOLATILITY_BASELINE_COLS if c in split.train.columns]
    vol_clf = train_volatility_only_baseline(split.train[FEATURE_COLS], split.train[TARGET_COL])
    vol_probs = vol_clf.predict_proba(split.val[vol_cols])[:, 1]
    assert len(vol_probs) == len(split.val)

    lr_clf, best_c = train_logistic_regression(
        split.train[FEATURE_COLS], split.train[TARGET_COL],
        split.val[FEATURE_COLS], split.val[TARGET_COL],
    )
    assert best_c in (0.01, 0.1, 1.0)
    lr_probs = lr_clf.predict_proba(split.test[FEATURE_COLS])[:, 1]

    cal = fit_platt_calibrator(vol_probs, split.val[TARGET_COL])
    cal_probs = apply_platt_calibrator(cal, lr_probs)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))

    m = evaluate_predictions(split.test[TARGET_COL], cal_probs)
    assert "base_rate" in m and "lift" in m and "brier_score" in m


def test_custom_decision_rule_gates() -> None:
    """BUY triggers only when prob > 0.65, fg < 45, vol != extreme, and rsi < 70."""
    df = pd.DataFrame(
        [
            {"pred_prob_ensemble": 0.70, "pred_prob_xgb": 0.70, "fg_value": 30.0, "volatility_regime": "normal", "rsi_14": 45.0},
            {"pred_prob_ensemble": 0.60, "pred_prob_xgb": 0.60, "fg_value": 30.0, "volatility_regime": "normal", "rsi_14": 45.0},
            {"pred_prob_ensemble": 0.70, "pred_prob_xgb": 0.70, "fg_value": 55.0, "volatility_regime": "normal", "rsi_14": 45.0},
            {"pred_prob_ensemble": 0.70, "pred_prob_xgb": 0.70, "fg_value": 30.0, "volatility_regime": "extreme", "rsi_14": 45.0},
            {"pred_prob_ensemble": 0.70, "pred_prob_xgb": 0.70, "fg_value": 30.0, "volatility_regime": "normal", "rsi_14": 75.0},
        ]
    )
    out = apply_custom_decision_rules(df)
    assert out["pred_custom_rule"].tolist() == [1, 0, 0, 0, 0]
