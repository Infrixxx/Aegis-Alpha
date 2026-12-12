import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from src.features import load_dataframe, FEATURE_COLS

d = load_dataframe("data/offline_snapshot.parquet").dropna(subset=["future_return_4h"])
dt = pd.to_datetime(d["datetime"], utc=True)
gap = pd.Timedelta(hours=4)
tr = d[dt <= pd.Timestamp("2024-12-31T23:59:59Z") - gap].copy()
va = d[(dt >= pd.Timestamp("2025-01-01T00:00:00Z")) & (dt <= pd.Timestamp("2025-12-31T23:59:59Z") - gap)].copy()

for df in (tr, va):
    df["t_dir"] = (df["future_return_4h"] > 0).astype(int)
    excess = df["future_return_4h"] - df.groupby("timestamp")["future_return_4h"].transform("mean")
    df["excess"] = excess
    df["t_xs"] = (excess > 0).astype(int)

for target, ret_col in (("t_dir", "future_return_4h"), ("t_xs", "excess")):
    m = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.6, min_child_weight=50, tree_method="hist",
                      n_jobs=-1, random_state=42)
    m.fit(tr[FEATURE_COLS], tr[target])
    p = m.predict_proba(va[FEATURE_COLS])[:, 1]
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    tab = pd.DataFrame({"q": q.values, "ret": va[ret_col].values}).groupby("q")["ret"].agg(["mean", "size"]).round(5)
    print(f"\nTARGET {target}  val AUC = {roc_auc_score(va[target], p):.4f}  base rate = {va[target].mean():.4f}")
    print(f"mean {ret_col} by score decile (9 = top):")
    print(tab.to_string())
    print(f"top minus bottom decile: {tab['mean'].iloc[-1] - tab['mean'].iloc[0]:.5f}  (round-trip fee is 0.002)")