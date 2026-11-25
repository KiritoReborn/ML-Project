import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.analysis import discrepancy, eda, error_analysis, report_figures
from src import config
from src.data import build_dataset
from src.evaluation import generalisation
from src.features import engineer
from src.inference.predict import build_row
from src.models import benchmark, data
from src.models.baselines import MedianBaseline, NeighbourhoodMedianBaseline


def test_cpi_columns_are_removed_even_from_existing_joined_data(monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame({
        "macro_cpi": [100], "macro_cpi_chg12m": [5], "macro_fedfunds": [4],
        "pin_is_multiland": [False],
    }))
    for transform in ("clean_values", "property_features", "location_features", "temporal_features"):
        monkeypatch.setattr(engineer, transform, lambda _: None)
    assert list(engineer.base_table(verbose=False).filter(like="macro_")) == ["macro_fedfunds"]


def test_location_flags_preserve_unknowns():
    zoning = ["tax_tif_district_num", "tax_special_service_area_num",
              "econ_qualified_opportunity_zone_num", "econ_enterprise_zone_num",
              "econ_central_business_district_num"]
    df = pd.DataFrame({
        "lat": [42.0] * 3, "lon": [-88.0] * 3, "chicago_community_area_name": [None] * 3,
        "env_flood_fema_sfha": ["TRUE", False, None],
        "env_ohare_noise_contour_no_buffer_bool": [1, "false", "unknown"],
        **{c: [12, 0, None] for c in zoning},
    })
    engineer.location_features(df)
    for c in ["flood_fema_sfha", "ohare_noise_contour", *[f"in_{z[:-4]}" for z in zoning]]:
        assert df[c].iloc[:2].tolist() == [1, 0]
        assert pd.isna(df[c].iloc[2])


def test_calibration_is_chronologically_separate_from_validation_and_test():
    dates = pd.Series(pd.to_datetime(["2022-12-31", "2023-06-30 18:00", "2023-07-01", "2024-01-01"],
                                    format="mixed"))
    assert data.split_of(dates).tolist() == ["train", "val", "cal", "test"]
    assert data.VAL_END < dates.iloc[2]


def test_stratified_sample_has_a_hard_cap_and_represents_feasible_strata():
    df = pd.DataFrame({
        "split": "train", "sale_year": 2020, "township_code": ["a"] * 20 + ["b"] * 2,
        "is_multifamily": False, "sale_price": [100] * 12 + [200] * 10,
    })
    idx = data.stratified_train_sample(df, 5)
    assert len(idx) == 5
    assert set(df.loc[idx, "township_code"]) == {"a", "b"}
    assert len(data.stratified_train_sample(df, 1)) == 1
    assert data.TRAIN_SAMPLE == (20_000 if data.QUICK else 100_000)


@pytest.mark.parametrize("model", [MedianBaseline(), NeighbourhoodMedianBaseline()])
def test_median_benchmarks_do_not_smear(model):
    y = np.log([100_000, 100_000, 1_000_000])
    X = pd.DataFrame({"nbhd_med_logp_12m": np.nan, "town_med_logp_12m": np.nan}, index=range(3))
    metrics, pred = benchmark.fit_eval(model, X, y, X, y)
    assert metrics["smear"] == 1
    assert np.exp(pred).tolist() == pytest.approx([100_000] * 3)
    assert generalisation._score(model, X.assign(y=y), X.assign(y=y), list(X))["MAE"] == pytest.approx(300_000)


def test_walkforward_cannot_train_or_score_on_final_holdout():
    assert generalisation.WALK_YEARS[-1] < data.CFG["years"]["test"][0]
    with pytest.raises(ValueError, match="development"):
        generalisation.walkforward([2024])


def test_calibration_handles_tied_predictions_and_sparse_buckets():
    pred = np.repeat([10., 11., 12.], [40, 49, 11])
    residual = np.r_[np.linspace(-1, 1, 89), np.arange(10., 21.)]
    edges, lo, hi = discrepancy.residual_bands(pred, residual)
    assert len(edges) + 1 == len(lo) == len(hi)
    assert np.all(np.diff(edges) > 0)
    assert edges == [11., 12.]
    sparse = np.digitize(12., edges)
    assert lo[sparse] == pytest.approx(np.quantile(residual, .05))
    assert hi[sparse] == pytest.approx(np.quantile(residual, .95))
    assert discrepancy.residual_bands(np.ones(5), np.arange(5.))[0] == []


def test_price_reports_keep_all_rows_when_prices_tie():
    df = pd.DataFrame({
        "sale_price": [100] * 5, "sale_year": 2024, "township_code": "a", "sale_id": range(5),
        "char_bldg_sf": 1000, "lat": 42, "prox_lake_michigan_dist_ft": 10, "macro_mortgage30": 4,
    })
    stats = build_dataset.join_rates(df)
    assert stats.loc[stats.by == "price_decile", "n"].sum() == len(df)
    assert error_analysis.price_deciles(df.sale_price).notna().all()


def test_period_report_accepts_missing_drift_and_vif_accepts_sparse_rows():
    per = pd.DataFrame({"model": "Ridge", "MedAPE": [.1, .2, .3],
                        "split": ["train_insample", "val_2023", "test"]})
    assert list(report_figures.period_comparison(per)) == ["train_insample", "val_2023", "test"]
    assert eda.vif_table(pd.DataFrame({"x": [1., 2., 3.], "y": [4., None, None]})).empty


def test_manifest_rejects_partial_publication_and_replaced_files(tmp_path):
    marker = tmp_path / "run.json"
    model = tmp_path / "model.joblib"
    model.write_text("new model")
    with pytest.raises(RuntimeError, match="Incomplete or stale"):
        config.read_manifest(marker, [model])
    config.publish_manifest(marker, [model], models=["model"])
    assert config.read_manifest(marker, [model])["models"] == ["model"]
    model.write_text("replacement")
    with pytest.raises(RuntimeError, match="Incomplete or stale"):
        config.read_manifest(marker, [model])


def test_representative_model_is_chosen_by_validation():
    best = {"Ridge": {"MAE": 7}, "Median": {"MAE": 6},
            "DecisionTree": {"MAE": 8}, "RandomForest": {"MAE": 9}}
    assert benchmark.validation_winner(best) == "Ridge"
    assert benchmark.validation_winner(best, ["RandomForest", "DecisionTree"]) == "DecisionTree"


def test_calibration_and_test_predictions_match_the_saved_final_fit(monkeypatch, tmp_path):
    dates = pd.to_datetime(["2022-04-01", "2022-08-01", "2023-05-01", "2023-08-01",
                            "2023-12-01", "2024-05-01", "2025-05-01"])
    df = pd.DataFrame(0, index=range(len(dates)), columns=benchmark.PRED_COLS)
    df["sale_id"], df["sale_date"], df["sale_year"] = range(len(dates)), dates, dates.year
    df["split"] = data.split_of(df["sale_date"])
    df["x"] = np.arange(len(dates), dtype=float)
    df["y"] = [11.0, 12.0, 11.5, 14.0, 15.5, 12.1, 13.2]
    for attr in ["INTERIM", "METRICS", "MODELS", "PROCESSED"]:
        monkeypatch.setattr(benchmark, attr, tmp_path)
    for attr in ["RUN_MANIFEST", "TUNING_MANIFEST", "CAL_PREDICTIONS", "TEST_PREDICTIONS"]:
        monkeypatch.setattr(benchmark, attr, tmp_path / getattr(benchmark, attr).name)
    tuning_files = [tmp_path / f.name for f in benchmark.TUNING_FILES]
    monkeypatch.setattr(benchmark, "TUNING_FILES", tuning_files)
    for f in [*tuning_files, benchmark.TUNING_MANIFEST, *(tmp_path / name for name in
              ["joined.parquet", "feature_registry.csv", "model_table_val.parquet", "model_table_test.parquet"])]:
        f.touch()
    monkeypatch.setattr(benchmark, "load", lambda *args, **kwargs: df)
    monkeypatch.setattr(benchmark, "feature_lists", lambda: (["x"], [], []))
    monkeypatch.setattr(benchmark, "build", lambda *args, **kwargs: LinearRegression())
    monkeypatch.setattr(benchmark, "zoo", lambda _: {"Ridge": None})

    benchmark.stage_final(True, {"Ridge": {"params": {}, "MAE": 10}})
    served = joblib.load(tmp_path / "Ridge.joblib")
    expected_fit = df.iloc[:3]
    expected = LinearRegression().fit(expected_fit[["x"]], expected_fit["y"])
    assert served["pipeline"].coef_ == pytest.approx(expected.coef_)
    assert served["pipeline"].intercept_ == pytest.approx(expected.intercept_)
    for file, split, col in [(benchmark.CAL_PREDICTIONS, "cal", "pred"),
                             (benchmark.TEST_PREDICTIONS, "test", "pred_Ridge")]:
        rows = df[df["split"] == split]
        predictions = pd.read_parquet(file)
        assert predictions["sale_id"].tolist() == rows["sale_id"].tolist()
        assert predictions[col].to_numpy() == pytest.approx(
            served["pipeline"].predict(rows[["x"]]) + np.log(served["smear"]))
    run = config.read_manifest(benchmark.RUN_MANIFEST)
    assert (run["fit_rows"], run["calibration_rows"]) == (3, 2)


@pytest.mark.parametrize(("year", "price", "date", "error"), [
    (2025, None, None, "Year built"),
    (2000, 100_000, "2025-01-01", "Previous sale date"),
    (2000, 100_000, "2024-05-03", "Previous sale date"),
    (2000, 0, "2024-04-01", "Previous sale price"),
    (2000, -1, "2024-04-01", "Previous sale price"),
    (2000, 100_000, None, "Previous sale date"),
])
def test_shared_inference_rejects_invalid_dates_and_prices(year, price, date, error):
    with pytest.raises(ValueError, match=error):
        build_row("any", pd.Timestamp("2024-06-01"), 1000, 3000, year, 2, 4, 1, 1, "203",
                  prev_sale_price=price, prev_sale_date=pd.Timestamp(date) if date else None)
