"""Model definitions, hyper-parameter grids and pipeline construction."""
from __future__ import annotations

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import SEED, gpu_available
from src.models.baselines import RIDGE_ALPHAS, MedianBaseline, NeighbourhoodMedianBaseline, core_preprocessor
from src.models.preprocessing import preprocessor

BASELINES = ("Median", "NbhdMedian", "OLS_core")


def xgb_device() -> dict:
    return {"device": "cuda"} if gpu_available() else {"n_jobs": -1}


def catboost_device() -> dict:
    return {"task_type": "GPU", "devices": "0"} if gpu_available() else {"thread_count": -1}


def _booster_grid(quick: bool, quick_params: dict, full_params: dict,
                  search_space: dict, trials: int) -> list[dict]:
    if quick:
        return [quick_params]
    # Keep the first setting from the previous benchmark as a reference.
    sampled = ParameterSampler(search_space, n_iter=trials - 1, random_state=SEED)
    return [full_params, *(full_params | params for params in sampled)]


def zoo(quick: bool = False) -> dict:
    """name -> (preprocessing kind, scale, estimator factory, list of param dicts).

    kind: 'none' (estimator reads raw columns), 'core' (OLS on CORE features), 'full'.
    """
    q = quick
    return {
        "Median": ("none", None, lambda **k: MedianBaseline(), [{}]),
        "NbhdMedian": ("none", None, lambda **k: NeighbourhoodMedianBaseline(), [{}]),
        "OLS_core": ("core", None, lambda **k: LinearRegression(), [{}]),
        "Ridge": ("full", True, lambda **k: Ridge(**k), [{"alpha": a} for a in ((10,) if q else RIDGE_ALPHAS)]),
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
                                    random_state=SEED, early_stopping=False, **k),
                                 _booster_grid(q, {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 31},
                                               {"max_iter": 800, "learning_rate": 0.05, "max_leaf_nodes": 31},
                                               {"learning_rate": [0.025, 0.075, 0.1], "max_leaf_nodes": [31, 63, 127],
                                                "min_samples_leaf": [20, 40, 80], "max_features": [0.65, 0.85, 1.0],
                                                "l2_regularization": [0.0, 0.1, 1.0]}, 5)
                                 + [{"loss": "absolute_error", "max_iter": 100 if q else 800,
                                     "learning_rate": 0.05, "max_leaf_nodes": 31 if q else 127}]),
        "XGBoost": ("full", False, lambda **k: XGBRegressor(
                       tree_method="hist", random_state=SEED, **xgb_device(),
                       **({"subsample": 0.8, "colsample_bytree": 0.7} | k)),
                    _booster_grid(q, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 6,
                                      "min_child_weight": 5},
                                  {"n_estimators": 1200, "learning_rate": 0.05, "max_depth": 6,
                                   "min_child_weight": 5},
                                  {"learning_rate": [0.025, 0.075, 0.1], "max_depth": [4, 5, 6, 7, 8],
                                   "min_child_weight": [3, 8, 16], "subsample": [0.65, 0.8, 1.0],
                                   "reg_lambda": [0.5, 1.0, 4.0]}, 5)
                    + [{"objective": "reg:absoluteerror", "n_estimators": 100 if q else 1200,
                        "learning_rate": 0.05, "max_depth": 6 if q else 8, "min_child_weight": 5}]),
        "LightGBM": ("full", False, lambda **k: LGBMRegressor(
                        random_state=SEED, n_jobs=-1, subsample_freq=1, verbose=-1,
                        **({"subsample": 0.8, "colsample_bytree": 0.7} | k)),
                     _booster_grid(q, {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 63,
                                       "min_child_samples": 30},
                                   {"n_estimators": 1500, "learning_rate": 0.05, "num_leaves": 63,
                                    "min_child_samples": 30},
                                   {"learning_rate": [0.025, 0.075, 0.1], "num_leaves": [31, 63, 95, 127],
                                    "min_child_samples": [20, 40, 80, 120], "subsample": [0.65, 0.8, 1.0],
                                    "reg_lambda": [0.0, 0.5, 2.0, 8.0]}, 9)
                     + [{"objective": "regression_l1", "n_estimators": 100 if q else 800,
                         "learning_rate": 0.05, "num_leaves": 63 if q else 127,
                         "min_child_samples": 30 if q else 20}]),
        "CatBoost": ("full", False, lambda **k: CatBoostRegressor(
                        random_seed=SEED, verbose=0, allow_writing_files=False, **catboost_device(), **k),
                     [{"iterations": 100 if q else 1500, "learning_rate": 0.08, "depth": d}
                      for d in ([6] if q else [6, 8])]
                     + [{"loss_function": "MAE", "iterations": 100 if q else 1500, "learning_rate": 0.08,
                         "depth": 6 if q else 8}]),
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
