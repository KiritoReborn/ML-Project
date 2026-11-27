"""Unit tests for metrics, baselines, preprocessing and pipeline wiring (no data files needed)."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from src.analysis.eda import morans_i
from src.evaluation.metrics import classification_metrics, ratio_metrics, regression_metrics, smearing
from src.features.data_dictionary import describe
from src.models.baselines import MedianBaseline, NeighbourhoodMedianBaseline
from src.models.preprocessing import preprocessor
from src.pipeline import DOWNLOAD, STAGES


def test_regression_metrics_perfect_prediction():
    y = np.log(np.array([100_000, 250_000, 400_000, 1_000_000] * 30, dtype=float))
    m = regression_metrics(y, y)
    assert m["MAE"] == pytest.approx(0)
    assert m["MedAPE"] == pytest.approx(0)
    assert m["R2"] == pytest.approx(1)
    assert m["within_10pct"] == 1.0


def test_ratio_diagnostics_use_smeared_dollars():
    actual = np.array([100_000, 200_000, 400_000])
    predicted = np.array([150_000, 250_000, 400_000])
    proxy = (actual + predicted / 1.25) / 2
    prb = np.polyfit(np.log2(proxy), [0.2, 0.0, -0.2], 1)[0]
    m = regression_metrics(np.log(actual), np.log(predicted / 2), smear=2)
    assert m["median_ratio"] == pytest.approx(1.25)
    assert m["COD"] == pytest.approx(40 / 3)
    assert m["PRD"] == pytest.approx(1.25 / (800 / 700))
    assert m["PRB"] == pytest.approx(prb)
    assert np.isnan(ratio_metrics(actual[:1], predicted[:1])["PRB"])


def test_booster_search_is_seeded_and_bounded():
    from src.models.zoo import zoo

    full, quick = zoo(), zoo(quick=True)
    repeat = zoo()
    absolute = {"LightGBM": ("objective", "regression_l1"), "XGBoost": ("objective", "reg:absoluteerror"),
                "HistGradientBoosting": ("loss", "absolute_error"), "CatBoost": ("loss_function", "MAE")}
    for name, count in [("LightGBM", 10), ("XGBoost", 6), ("HistGradientBoosting", 6), ("CatBoost", 3)]:
        _, _, factory, grid = full[name]
        assert len(grid) == len({tuple(sorted(params.items())) for params in grid}) == count
        assert grid == repeat[name][3]
        assert len(quick[name][3]) == 2
        key, value = absolute[name]
        assert any(p.get(key) == value for p in grid) and any(p.get(key) == value for p in quick[name][3])
        for params in grid:
            estimator = factory(**params)
            assert all(estimator.get_params()[key] == value for key, value in params.items())
    assert full["HistGradientBoosting"][2]().early_stopping is False


def test_smearing_corrects_log_bias():
    rng = np.random.default_rng(0)
    resid = rng.normal(0, 0.4, 200_000)
    # E[exp(e)] for normal errors is exp(sigma^2 / 2)
    assert smearing(resid) == pytest.approx(np.exp(0.4 ** 2 / 2), rel=0.01)


def test_classification_metrics_range():
    y = np.array([0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.4, 0.8, 0.7, 0.2, 0.3])
    m = classification_metrics(y, s, (s >= 0.5).astype(int))
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(2 / 3)
    assert 0 <= m["PR_AUC"] <= 1


def test_neighbourhood_baseline_backs_off():
    X = pd.DataFrame({"nbhd_med_logp_12m": [12.0, np.nan, np.nan],
                      "town_med_logp_12m": [11.0, 11.5, np.nan]})
    m = NeighbourhoodMedianBaseline().fit(X, np.array([10.0, 12.0, 13.0]))
    assert list(m.predict(X)) == [12.0, 11.5, 12.0]
    assert list(MedianBaseline().fit(X, np.array([1.0, 2.0, 9.0])).predict(X)) == [2.0] * 3


def test_preprocessor_without_imputation_keeps_nan():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", "x"], "c": ["p", "q", "q"]})
    Z = preprocessor(["a"], ["b"], ["c"], imputer="none", scale=False).fit_transform(X)
    assert np.isnan(Z[1, 0])
    Z = preprocessor(["a"], ["b"], ["c"], imputer="median", scale=False).fit_transform(X)
    assert Z[1, 0] == 2.0


def test_morans_i_detects_clustering():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 1, (400, 2))
    clustered = coords[:, 0] + rng.normal(0, 0.05, 400)
    I_c, p_c = morans_i(clustered, coords, n_perm=99)
    I_r, _ = morans_i(rng.normal(size=400), coords, n_perm=99)
    assert I_c > 0.5 and p_c <= 0.02
    assert abs(I_r) < 0.15


def test_data_dictionary_units():
    assert describe("prox_nearest_cta_stop_km", "amenity_distance", "numeric")[1] == "km"
    assert describe("char_bldg_sf", "building", "numeric")[1] == "sq ft"
    assert describe("macro_mortgage30", "macro", "numeric")[1] == "percent"


def test_pipeline_stages_point_to_real_modules():
    names = [n for n, _ in DOWNLOAD + STAGES]
    assert len(names) == len(set(names))
    for _, args in DOWNLOAD + STAGES:
        if args[0] != "pytest":
            assert importlib.util.find_spec(args[0]) is not None, args[0]


def test_every_model_fits_on_synthetic_data():
    from src.models.data import CORE
    from src.models.zoo import build, zoo
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({c: rng.normal(size=n) for c in CORE + ["nbhd_med_logp_12m", "town_med_logp_12m"]})
    X.loc[::7, "log_bldg_sf"] = np.nan
    X["class"] = rng.choice(["203", "205", "211"], n)
    X["nbhd"] = rng.choice([f"n{i}" for i in range(30)], n)
    y = 12 + 0.5 * X["log_bldg_sf"].fillna(0).to_numpy() + rng.normal(0, 0.1, n)
    feats = (CORE + ["nbhd_med_logp_12m", "town_med_logp_12m"], ["class"], ["nbhd"])
    for name, (_, _, _, grid) in zoo(quick=True).items():
        p = build(name, grid[0], feats, quick=True).fit(X, y).predict(X)
        assert p.shape == (n,) and np.isfinite(p).all(), name


def test_serving_uses_exact_window_and_freezes_at_final_cutoff():
    from src.inference.predict import _latest_stats
    t = pd.DataFrame({"nbhd": ["a", "a", "b"], "mi": [10, 12, 11], "nbhd_med_logp_12m": [12.0, 12.5, 11.0]})
    assert _latest_stats(t, "nbhd", "a", 12, "nbhd_")["nbhd_med_logp_12m"] == 12.5
    assert np.isnan(_latest_stats(t, "nbhd", "a", 11, "nbhd_")["nbhd_med_logp_12m"])
    # June 2023 is month 113 from January 2014. August's window ends in June.
    t.loc[len(t)] = ["a", 115, 13.5]
    assert _latest_stats(t, "nbhd", "a", 140, "nbhd_")["nbhd_med_logp_12m"] == 13.5
    assert np.isnan(_latest_stats(t, "nbhd", "b", 5, "nbhd_")["nbhd_med_logp_12m"])


def test_pipeline_dependencies_are_known_stages():
    from src.pipeline import NEEDS
    names = {n for n, _ in STAGES}
    for stage, deps in NEEDS.items():
        assert stage in names and set(deps) <= names
        assert all([n for n, _ in STAGES].index(d) < [n for n, _ in STAGES].index(stage) for d in deps)
