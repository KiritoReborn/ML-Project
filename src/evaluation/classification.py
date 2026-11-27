"""Top-quartile price-band classification: thresholded regression vs direct classifiers.

    python -m src.evaluation.classification
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import METRICS, RUN_MANIFEST, SEED, read_manifest
from src.evaluation.metrics import classification_metrics
from src.models.benchmark import TEST_PREDICTIONS, model_size_mb
from src.models.data import feature_lists, load, training_sample_size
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
    run = read_manifest(RUN_MANIFEST, [TEST_PREDICTIONS])
    df = load("test", n_train=training_sample_size(run["quick"]))
    feats = feature_lists()
    cols = sum(feats, [])
    fit = df[df["split"].isin(["train", "val"])]
    te = df[df["split"] == "test"]
    thr = float(np.quantile(fit["sale_price"], 0.75))  # fixed from the fitting period
    ytr = (fit["sale_price"] >= thr).astype(int).to_numpy()
    yte = (te["sale_price"] >= thr).astype(int).to_numpy()
    rows, efficiency, errors = [], [], []
    segments = pd.DataFrame({"year": te.sale_year, "township": te.township_code,
                             "property_class": te["class"], "distressed": te.flag_distressed,
                             "price_segment": np.select(
                                 [te.sale_price >= te.sale_price.quantile(.95),
                                  te.sale_price <= te.sale_price.quantile(.05)],
                                 ["top 5%", "bottom 5%"], "middle 90%")}).reset_index(drop=True)

    def record(name, approach, score, label):
        rows.append({"model": name, "approach": approach, "threshold_usd": thr,
                     "test_prevalence": yte.mean(), **classification_metrics(yte, score, label)})
        labels = pd.DataFrame({"TP": (label == 1) & (yte == 1), "FP": (label == 1) & (yte == 0),
                               "TN": (label == 0) & (yte == 0), "FN": (label == 0) & (yte == 1)})
        for by in segments:
            counts = labels.groupby(segments[by], dropna=False).sum()
            counts["n"] = counts.sum(axis=1)
            counts["error_rate"] = (counts.FP + counts.FN) / counts.n
            errors.append(counts.rename_axis("segment").reset_index().assign(
                by=by, model=name, approach=approach))
        print(f"{approach:26s} {name:22s} F1={rows[-1]['F1']:.3f} PR-AUC={rows[-1]['PR_AUC']:.3f}")

    # Align the exact saved, smeared log predictions to the classifier test rows.
    prediction_cols = [f"pred_{name}" for name in run["models"]]
    predictions = pd.read_parquet(TEST_PREDICTIONS, columns=["sale_id", *prediction_cols])
    predictions = predictions.set_index("sale_id")
    if not predictions.index.is_unique:
        raise ValueError("Expected one saved regression prediction per sale ID.")
    predictions = predictions.loc[te["sale_id"]]
    for name in run["models"]:
        p_log = predictions[f"pred_{name}"].to_numpy()
        record(name, "derived_from_regression", p_log, (np.exp(p_log) >= thr).astype(int))
    for name, (scale, clf) in direct_classifiers().items():
        pipe = Pipeline([("pre", preprocessor(*feats, scale=scale)), ("model", clf)])
        Xfit, Xtest = fit[cols], te[cols]
        start = perf_counter()
        pipe.fit(Xfit, ytr)
        fit_s = perf_counter() - start
        start = perf_counter()
        proba = pipe.predict_proba(Xtest)[:, 1]
        efficiency.append({"model": name, "fit_s": fit_s,
                           "predict_ms_per_1k": (perf_counter() - start) * 1e6 / len(te),
                           "size_mb": model_size_mb(pipe)})
        record(name, "direct_classifier", proba, (proba >= 0.5).astype(int))
    pd.concat(errors).to_csv(METRICS / "classification_segment_errors.csv", index=False)
    pd.DataFrame(efficiency).to_csv(METRICS / "classification_efficiency.csv", index=False)
    pd.DataFrame(rows).to_csv(METRICS / "classification_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
