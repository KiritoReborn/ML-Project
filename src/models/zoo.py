"""Model definitions, hyper-parameter grids and pipeline construction."""
from __future__ import annotations

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import SEED, gpu_available
from src.models.baselines import MedianBaseline, NeighbourhoodMedianBaseline, core_preprocessor
from src.models.preprocessing import preprocessor

BASELINES = ("Median", "NbhdMedian", "OLS_core")


def xgb_device() -> dict:
    return {"device": "cuda"} if gpu_available() else {"n_jobs": -1}


def catboost_device() -> dict:
    return {"task_type": "GPU", "devices": "0"} if gpu_available() else {"thread_count": -1}


def zoo(quick: bool = False) -> dict:
    """name -> (preprocessing kind, scale, estimator factory, list of param dicts).

    kind: 'none' (estimator reads raw columns), 'core' (OLS on CORE features), 'full'.
    """
    q = quick
    return {
        "Median": ("none", None, lambda **k: MedianBaseline(), [{}]),
        "NbhdMedian": ("none", None, lambda **k: NeighbourhoodMedianBaseline(), [{}]),
        "OLS_core": ("core", None, lambda **k: LinearRegression(), [{}]),
        "Ridge": ("full", True, lambda **k: Ridge(**k), [{"alpha": a} for a in ([10] if q else [1, 10, 100])]),
        "Lasso": ("full", True, lambda **k: Lasso(max_iter=2000, tol=1e-3, selection="random",
                                                  random_state=SEED, **k),
                  [{"alpha": a} for a in ([0.001] if q else [0.0003, 0.002])]),
        "DecisionTree": ("full", False, lambda **k: DecisionTreeRegressor(random_state=SEED, **k),
                         [{"max_depth": d, "min_samples_leaf": leaf}
                          for d in ([12] if q else [12, 18]) for leaf in ([50] if q else [20, 80])]),
        "RandomForest": ("full", False, lambda **k: RandomForestRegressor(
                            n_jobs=-1, random_state=SEED, max_samples=0.5, **k),
                         [{"n_estimators": 50 if q else 200, "max_features": f, "min_samples_leaf": 3}
                          for f in ([0.33] if q else [0.2, 0.4])]),
        # the two sklearn boosters are single-threaded; feature subsampling keeps them tractable
        "AdaBoost": ("full", False, lambda **k: AdaBoostRegressor(
                        estimator=DecisionTreeRegressor(max_depth=k.pop("depth"), max_features=0.3,
                                                        random_state=SEED),
                        random_state=SEED, **k),
                     [{"n_estimators": 20 if q else 60, "learning_rate": 0.3, "depth": 8, "loss": "linear"}]),
        "GradientBoosting": ("full", False, lambda **k: GradientBoostingRegressor(
                                random_state=SEED, subsample=0.5, max_features=0.3, **k),
                             [{"n_estimators": 50 if q else 300, "max_depth": 6, "learning_rate": 0.1}]),
        "HistGradientBoosting": ("full", False, lambda **k: HistGradientBoostingRegressor(
                                    random_state=SEED, **k),
                                 [{"max_iter": 100 if q else 800, "learning_rate": 0.05, "max_leaf_nodes": leaf}
                                  for leaf in ([31] if q else [31, 127])]),
        "XGBoost": ("full", False, lambda **k: XGBRegressor(
                       tree_method="hist", random_state=SEED, subsample=0.8,
                       colsample_bytree=0.7, **xgb_device(), **k),
                    [{"n_estimators": 100 if q else 1200, "learning_rate": 0.05, "max_depth": d,
                      "min_child_weight": 5} for d in ([6] if q else [6, 9])]),
        "LightGBM": ("full", False, lambda **k: LGBMRegressor(
                        random_state=SEED, n_jobs=-1, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.7, verbose=-1, **k),
                     [{"n_estimators": 100 if q else 1500, "learning_rate": 0.05, "num_leaves": leaf,
                       "min_child_samples": 30} for leaf in ([63] if q else [63, 255])]),
        "CatBoost": ("full", False, lambda **k: CatBoostRegressor(
                        random_seed=SEED, verbose=0, allow_writing_files=False, **catboost_device(), **k),
                     [{"iterations": 100 if q else 1500, "learning_rate": 0.08, "depth": d}
                      for d in ([6] if q else [6, 8])]),
    }


def make_pipeline(kind: str, scale, est, feats, pca: float | None = None, imputer: str = "median"):
    num, cl, ch = feats
    if kind == "none":
        return est
    if kind == "core":
        return Pipeline([("pre", core_preprocessor()), ("model", est)])
    steps = [("pre", preprocessor(num, cl, ch, imputer=imputer, scale=scale or pca is not None))]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    steps.append(("model", est))
    return Pipeline(steps)


def build(name: str, params: dict, feats, quick: bool = False, **kw):
    """Pipeline for a named model with the given hyper-parameters."""
    kind, scale, factory, _ = zoo(quick)[name]
    return make_pipeline(kind, scale, factory(**dict(params)), feats, **kw)
