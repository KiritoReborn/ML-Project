"""Top-quartile price-band classification: thresholded regression vs direct classifiers.

    python -m src.evaluation.classification
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import METRICS, MODELS, RUN_MANIFEST, SEED, read_manifest
from src.evaluation.metrics import classification_metrics
from src.models.data import TRAIN_SAMPLE, feature_lists, load
from src.models.preprocessing import preprocessor
from src.models.zoo import xgb_device


def direct_classifiers() -> dict:
    """name -> (scale numeric features, estimator)."""
    return {
        "Logistic": (True, LogisticRegression(max_iter=2000, C=1.0)),
        "DecisionTree": (False, DecisionTreeClassifier(max_depth=15, min_samples_leaf=50, random_state=SEED)),
        "RandomForest": (False, RandomForestClassifier(n_estimators=300, max_features=0.3, min_samples_leaf=5,
                                                       max_samples=0.5, n_jobs=-1, random_state=SEED)),
        "XGBoost": (False, XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8,
                                         colsample_bytree=0.7, tree_method="hist", random_state=SEED,
                                         **xgb_device())),
        "LightGBM": (False, LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=127, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=SEED)),
    }


def main() -> None:
    run = read_manifest(RUN_MANIFEST)
    df = load("test", n_train=20_000 if run["quick"] else TRAIN_SAMPLE)
    feats = feature_lists()
    cols = sum(feats, [])
    fit = df[df["split"].isin(["train", "val"])]
    te = df[df["split"] == "test"]
    thr = float(np.quantile(fit["sale_price"], 0.75))  # fixed from the fitting period
    ytr = (fit["sale_price"] >= thr).astype(int).to_numpy()
    yte = (te["sale_price"] >= thr).astype(int).to_numpy()
    rows = []

    def record(name, approach, score, label):
        rows.append({"model": name, "approach": approach, "threshold_usd": thr,
                     "test_prevalence": yte.mean(), **classification_metrics(yte, score, label)})
        print(f"{approach:26s} {name:22s} F1={rows[-1]['F1']:.3f} PR-AUC={rows[-1]['PR_AUC']:.3f}")

    # saved regression models: positive if predicted price >= threshold
    for name in run["models"]:
        art = joblib.load(MODELS / f"{name}.joblib")
        p_log = art["pipeline"].predict(te[cols]) + np.log(art["smear"])
        record(name, "derived_from_regression", p_log, (np.exp(p_log) >= thr).astype(int))
    for name, (scale, clf) in direct_classifiers().items():
        pipe = Pipeline([("pre", preprocessor(*feats, scale=scale)), ("model", clf)]).fit(fit[cols], ytr)
        proba = pipe.predict_proba(te[cols])[:, 1]
        record(name, "direct_classifier", proba, (proba >= 0.5).astype(int))
    pd.DataFrame(rows).to_csv(METRICS / "classification_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
