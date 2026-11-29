"""Generalisation over time (walk-forward by year) and space (GroupKFold by township).

    python -m src.evaluation.generalisation --what walkforward,spatial,ridge_cv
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
from src.models.baselines import MEDIAN_BASELINES, RIDGE_ALPHAS, MedianBaseline, NeighbourhoodMedianBaseline
from src.models.data import TRAIN_SAMPLE, feature_lists, load, prepare, stratified_train_sample
from src.models.hybrid_history import HISTORY_COLUMNS, MarketHistory
from src.models.preprocessing import preprocessor

TRAIN_START, TRAIN_END = CFG["years"]["train"]
WALK_YEARS = range(TRAIN_START + 3, TRAIN_END + 1)


def _ridge(feats, alpha=10):
    return Pipeline([("pre", preprocessor(*feats, scale=True)), ("m", Ridge(alpha=alpha))])


def _lgbm(feats, n=1000):
    return Pipeline([("pre", preprocessor(*feats, scale=False)),
                     ("m", LGBMRegressor(n_estimators=n, learning_rate=0.05, num_leaves=127, subsample=0.8,
                                         subsample_freq=1, colsample_bytree=0.7, verbose=-1,
                                         random_state=SEED))])


def _score(model, A, B, cols) -> dict:
    model.fit(A[cols], A["y"].to_numpy())
    sm = 1.0 if isinstance(model, MEDIAN_BASELINES) else smearing(A["y"].to_numpy() - model.predict(A[cols]))
    return regression_metrics(B["y"].to_numpy(), model.predict(B[cols]), sm)


def _chronological_folds(years, n_train):
    """Each scoring year uses only earlier sales for fitting and price history."""
    years = tuple(years)
    if any(y not in WALK_YEARS for y in years):
        raise ValueError("Walk-forward scoring years must be within the development training period.")
    base = base_table(verbose=False)
    for year in years:
        df = market_features(base.loc[base["sale_year"] <= year], f"{year - 1}-12-31")
        df = prepare(df.loc[df["sale_year"] >= TRAIN_START].copy())
        df["split"] = np.where(df["sale_year"] < year, "train", "test")
        yield year, df.loc[stratified_train_sample(df, n_train)], df.loc[df["split"] == "test"]


def walkforward(years=WALK_YEARS, n_train: int = TRAIN_SAMPLE) -> None:
    """Fit on earlier years and score on Y, within the development period."""
    feats = feature_lists()
    cols = sum(feats, [])
    rows = []
    for Y, tr, te in _chronological_folds(years, min(n_train, TRAIN_SAMPLE)):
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


def ridge_cv() -> None:
    """Compare the benchmark Ridge alphas using the same five chronological folds."""
    feats = feature_lists()
    cols = sum(feats, [])
    rows = []
    for year, fit, hold in _chronological_folds(WALK_YEARS, TRAIN_SAMPLE):
        for alpha in RIDGE_ALPHAS:
            result = _score(_ridge(feats, alpha), fit, hold, cols)
            rows.append({"validation_year": year, "alpha": alpha, "fit_rows": len(fit), **result})
            print(f"Ridge {year} alpha={alpha:>3} MAE={result['MAE']:,.0f}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(METRICS / "ridge_cv.csv", index=False, lineterminator="\n")
    mean_mae = scores.groupby("alpha")["MAE"].mean().sort_values()
    print(mean_mae.rename("mean_fold_MAE").to_string(), flush=True)


def spatial_history(train, validation):
    """Purge held-out parcels before deriving histories for a geographic fold."""
    train = train.loc[~train["pin"].isin(validation["pin"])]
    history = MarketHistory(train[HISTORY_COLUMNS], f"{TRAIN_END + 1}-01-01")
    train = train.assign(**history.features(train))
    validation = validation.assign(**history.features(validation))
    return train, validation


def spatial() -> None:
    """Five held-out township folds, with transaction history rebuilt per fold."""
    df = load("val")
    development = df.loc[df["split"] == "train"]
    feats = feature_lists()
    nomkt = feature_lists(exclude_groups=("market_history",))
    rows = []
    splitter = GroupKFold(n_splits=5)
    for fold, (a, b) in enumerate(splitter.split(development, groups=development["township_code"])):
        fit, hold = spatial_history(development.iloc[a], development.iloc[b])
        for name, fs, model in [("CountyMedian", feats, MedianBaseline()),
                                ("Ridge", feats, _ridge(feats)),
                                ("LightGBM", feats, _lgbm(feats, 800)),
                                ("Ridge_no_local_history", nomkt, _ridge(nomkt)),
                                ("LightGBM_no_local_history", nomkt, _lgbm(nomkt, 800))]:
            result = _score(model, fit, hold, sum(fs, []))
            rows.append({"fold": fold, "held_out_townships": int(hold["township_code"].nunique()),
                         "fit_rows": len(fit), "cross_township_pins_purged": len(a) - len(fit),
                         "model": name, **result})
            print(f"spatial fold {fold} {name:26s} MAE={result['MAE']:,.0f}", flush=True)
    pd.DataFrame(rows).to_csv(METRICS / "spatial_cv.csv", index=False, lineterminator="\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="walkforward,spatial" if QUICK else "walkforward,spatial,ridge_cv")
    jobs = {
        "walkforward": (lambda: walkforward([WALK_YEARS[-1]])) if QUICK else walkforward,
        "spatial": spatial,
        "ridge_cv": ridge_cv,
    }
    for w in ap.parse_args(argv).what.split(","):
        jobs[w]()


if __name__ == "__main__":
    main()
