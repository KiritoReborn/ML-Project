"""Generalisation over time (walk-forward by year) and space (GroupKFold by township).

    python -m src.evaluation.generalisation --what walkforward,spatial
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.config import CFG, METRICS, QUICK, SEED
from src.evaluation.metrics import regression_metrics, smearing
from src.features.engineer import base_table, market_features
from src.models.baselines import MEDIAN_BASELINES, MedianBaseline, NeighbourhoodMedianBaseline
from src.models.data import TRAIN_SAMPLE, feature_lists, load, prepare, stratified_train_sample
from src.models.preprocessing import preprocessor

TRAIN_START, TRAIN_END = CFG["years"]["train"]
WALK_YEARS = range(TRAIN_START + 3, TRAIN_END + 1)


def _ridge(feats):
    return Pipeline([("pre", preprocessor(*feats, scale=True)), ("m", Ridge(alpha=10))])


def _lgbm(feats, n=1000):
    return Pipeline([("pre", preprocessor(*feats, scale=False)),
                     ("m", LGBMRegressor(n_estimators=n, learning_rate=0.05, num_leaves=127, subsample=0.8,
                                         subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                         random_state=SEED))])


def _score(model, A, B, cols) -> dict:
    model.fit(A[cols], A["y"].to_numpy())
    sm = 1.0 if isinstance(model, MEDIAN_BASELINES) else smearing(A["y"].to_numpy() - model.predict(A[cols]))
    return regression_metrics(B["y"].to_numpy(), model.predict(B[cols]), sm)


def walkforward(years=WALK_YEARS, n_train: int = TRAIN_SAMPLE) -> None:
    """Fit on earlier years and score on Y, within the development period."""
    years = tuple(years)
    if any(y not in WALK_YEARS for y in years):
        raise ValueError("Walk-forward scoring years must be within the development training period.")
    base = base_table(verbose=False)
    feats = feature_lists()
    cols = sum(feats, [])
    rows = []
    for Y in years:
        df = market_features(base, f"{Y - 1}-12-31")
        df = prepare(df[df["sale_year"].between(TRAIN_START, Y)].copy())
        df["split"] = np.where(df["sale_year"] < Y, "train", "test")
        tr, te = df.loc[stratified_train_sample(df, min(n_train, TRAIN_SAMPLE))], df[df["split"] == "test"]
        models = {
            "NbhdMedian": NeighbourhoodMedianBaseline(),
            "Ridge": _ridge(feats),
            "RandomForest": Pipeline([("pre", preprocessor(*feats, scale=False)),
                                      ("m", RandomForestRegressor(n_estimators=150, max_features=0.33,
                                                                  min_samples_leaf=5, max_samples=0.5,
                                                                  n_jobs=-1, random_state=SEED))]),
            "LightGBM": _lgbm(feats),
        }
        for name, m in models.items():
            r = _score(m, tr, te, cols)
            rows.append({"test_year": Y, "train_years": f"{TRAIN_START}-{Y - 1}", "model": name,
                         "fit_rows": len(tr), **r})
            print(f"walk-forward {Y} {name:14s} MAE={r['MAE']:,.0f} MedAPE={r['MedAPE']:.3f}")
        pd.DataFrame(rows).to_csv(METRICS / "walkforward.csv", index=False)


def spatial() -> None:
    """Held-out townships. Unseen areas have no local sales history, so also run without it."""
    df = load("val")
    tr = df[df["split"] == "train"]
    feats = feature_lists()
    nomkt = feature_lists(exclude_groups=("market_history",))
    rows = []
    for fold, (a, b) in enumerate(GroupKFold(n_splits=5).split(tr, groups=tr["township_code"])):
        A, B = tr.iloc[a], tr.iloc[b]
        for name, fs, m in [("CountyMedian", feats, MedianBaseline()),
                            ("Ridge", feats, _ridge(feats)),
                            ("LightGBM", feats, _lgbm(feats, 800)),
                            ("Ridge_no_local_history", nomkt, _ridge(nomkt)),
                            ("LightGBM_no_local_history", nomkt, _lgbm(nomkt, 800))]:
            r = _score(m, A, B, sum(fs, []))
            rows.append({"fold": fold, "held_out_townships": int(B["township_code"].nunique()),
                         "model": name, **r})
            print(f"spatial fold {fold} {name:26s} MAE={r['MAE']:,.0f}")
    pd.DataFrame(rows).to_csv(METRICS / "spatial_cv.csv", index=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="walkforward,spatial")
    jobs = {"walkforward": (lambda: walkforward([WALK_YEARS[-1]])) if QUICK else walkforward, "spatial": spatial}
    for w in ap.parse_args(argv).what.split(","):
        jobs[w]()


if __name__ == "__main__":
    main()
