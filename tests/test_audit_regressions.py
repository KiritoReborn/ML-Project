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
from src.inference import predict
from src.inference.predict import build_row
from src.models import benchmark, data, portable
from src.models.baselines import MedianBaseline, NeighbourhoodMedianBaseline


def test_cpi_columns_are_removed_even_from_existing_joined_data(monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame({
        "macro_cpi": [100], "macro_cpi_chg12m": [5], "macro_fedfunds": [4],
        "pin_is_multiland": [False],
    }))
    for transform in ("clean_values", "property_features", "location_features", "temporal_features"):
        monkeypatch.setattr(engineer, transform, lambda _: None)
    assert list(engineer.base_table(verbose=False).filter(like="macro_")) == ["macro_fedfunds"]


def test_sale_cleaning_removes_invalid_records_and_keeps_real_price_tails(monkeypatch):
    frame = pd.DataFrame({
        "pin": [" 1 ", "2", "3", "4", "5", "oops", "00000000000000", "6", "7"],
        "sale_date": pd.to_datetime(["2020-01-01", "2021-01-01"] + ["2024-01-01"] * 7),
        "sale_price": [300_000, 800_000, 45_000, 20_000_000, 10_000, 100_000, 100_000, np.inf, 10_000],
        "sale_filter_less_than_10k": ["false"] * 4 + [" TRUE "] + ["false"] * 4,
        "doc_no": range(9),
        "num_parcels_sale": 1,
        "is_multisale": False,
        "sale_filter_same_sale_within_365": False,
        "sale_filter_deed_type": False,
        "is_mydec_date": False,
        "mydec_deed_type": "Warranty Deed",
        "sale_type": "LAND AND BUILDING",
    })
    monkeypatch.setattr(pd, "read_parquet", lambda _: frame.copy())
    cleaned, _ = build_dataset.load_and_clean_sales()
    kept = cleaned.set_index("doc_no").sort_index()
    assert list(kept.index) == [0, 1, 2, 3, 8]
    assert kept.loc[0, "pin"] == "00000000000001"
    assert kept.flag_extreme_low.tolist() == [True, False, True, False, True]
    assert kept.flag_extreme_high.tolist() == [False, True, False, True, False]


def test_invalid_room_relationship_is_imputed_without_dropping_the_sale():
    data = {field: [lo, lo, lo] for field, (lo, _) in engineer.BOUNDS.items()}
    data.update(char_beds=[5., 3., 4.], char_rooms=[4., 6., np.nan], char_yrblt=2000,
                sale_year=2024, lat=42., lon=-88.)
    frame = pd.DataFrame(data)

    report = engineer.clean_values(frame)

    assert report["bedrooms_exceed_total_rooms"] == 1
    assert frame.loc[0, ["char_beds", "char_rooms"]].isna().all()
    assert frame.loc[1, ["char_beds", "char_rooms"]].tolist() == [3., 6.]
    assert frame.loc[2, "char_beds"] == 4.


def test_location_flags_preserve_unknowns():
    zoning = ["tax_tif_district_num", "tax_special_service_area_num",
              "econ_qualified_opportunity_zone_num", "econ_enterprise_zone_num",
              "econ_central_business_district_num"]
    # rows: member, non-member, parcel record not joined, year without the layer
    df = pd.DataFrame({
        "sale_date": pd.to_datetime(["2021-01-01"] * 3 + ["2016-01-01"]),
        "lat": [42.0, 42.0, None, 42.0], "lon": [-88.0] * 4, "chicago_community_area_name": [None] * 4,
        "env_flood_fema_sfha": ["TRUE", False, None, "unknown"],
        "env_ohare_noise_contour_no_buffer_bool": [1, "false", "unknown", None],
        **{c: ["12", None, None, None] for c in zoning},
    })
    engineer.location_features(df)
    for c in ["flood_fema_sfha", "ohare_noise_contour", *[f"in_{z[:-4]}" for z in zoning]]:
        assert df[c].iloc[:2].tolist() == [1, 0]
        assert df[c].iloc[2:].isna().all()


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


def test_derived_classifier_aligns_saved_predictions_to_sales(monkeypatch, tmp_path):
    from src.evaluation import classification

    rows = pd.DataFrame({
        "sale_id": ["t1", "v", "cheap", "expensive"], "split": ["train", "val", "test", "test"],
        "sale_price": [100, 200, 110, 250], "sale_year": [2022, 2023, 2024, 2024],
        "township_code": "1", "class": "203", "flag_distressed": False,
    })
    predictions = tmp_path / "predictions.parquet"
    pd.DataFrame({"sale_id": ["expensive", "drift", "cheap"], "pred_Ridge": np.log([220, 300, 110])}
                 ).to_parquet(predictions)

    def load(split, n_train):
        assert split == "test" and n_train == 100_000
        return rows

    monkeypatch.setattr(classification, "load", load)
    monkeypatch.setattr(classification, "read_manifest", lambda *a: {"quick": False, "models": ["Ridge"]})
    monkeypatch.setattr(classification, "feature_lists", lambda: ([], [], []))
    monkeypatch.setattr(classification, "direct_classifiers", dict)
    monkeypatch.setattr(classification, "TEST_PREDICTIONS", predictions)
    monkeypatch.setattr(classification, "METRICS", tmp_path)
    classification.main()
    result = pd.read_csv(tmp_path / "classification_benchmark.csv").iloc[0]
    assert result.threshold_usd == 175 and result.F1 == 1 and result.PR_AUC == 1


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
    (2000, 100_000, "2024-01-01", "history cutoff"),
    (2000, 0, "2024-04-01", "Previous sale price"),
    (2000, -1, "2024-04-01", "Previous sale price"),
    (2000, 100_000, None, "Previous sale date"),
])
def test_shared_inference_rejects_invalid_dates_and_prices(year, price, date, error):
    with pytest.raises(ValueError, match=error):
        build_row("any", pd.Timestamp("2024-06-01"), 1000, 3000, year, 2, 4, 1, 1, "203",
                  prev_sale_price=price, prev_sale_date=pd.Timestamp(date) if date else None)


def test_sparse_app_row_preserves_missingness_and_absent_registry_fields(monkeypatch):
    from src.inference import predict

    monkeypatch.setattr(predict, "feature_lists", lambda: (
        ["char_bldg_sf", "miss_char_bldg_sf", "age_at_sale", "unexpected_number"], ["class"], []))
    monkeypatch.setattr(predict, "store", lambda: {
        "profile": pd.DataFrame({"township_code": ["1"]}, index=["a"]),
        "nbhd_mkt": pd.DataFrame(columns=["nbhd", "mi", "nbhd_med_logp_12m"]),
        "town_mkt": pd.DataFrame(columns=["township_code", "mi"]),
        "macro": pd.DataFrame(),
    })
    x = build_row("a", pd.Timestamp("2025-06-01"), *[np.nan] * 7, "203")
    assert x.loc[0, "miss_char_bldg_sf"] == 1
    assert x.loc[0, ["char_bldg_sf", "age_at_sale", "unexpected_number"]].isna().all()


def test_artifact_fingerprint_survives_transfer_but_detects_same_size_edit(tmp_path):
    import os
    data = tmp_path / "data"
    marker = tmp_path / "manifest.json"
    data.write_bytes(b"abcd")
    config.publish_manifest(marker, [data])
    os.utime(data, (100000000, 100000000))
    config.read_manifest(marker, [data])
    data.write_bytes(b"efgh")
    with pytest.raises(RuntimeError):
        config.read_manifest(marker)


def test_parcel_quality_checks_use_adjacent_dated_records_and_both_conversion_directions():
    df = pd.DataFrame({"sale_year": [2020, 2018, 2019, 2020],
                       "sale_date": pd.to_datetime(["2020-01-01", "2018-01-01", "2019-01-01", "2020-03-01"]),
                       "pin": ["a", "a", "a", "b"], "char_bldg_sf": [1076, 1076, 100, 200],
                       "lat": [41.9, 41.8, 41.9, 41.8], "lon": [-87.6] * 4}, index=[9, 3, 7, 4])
    checks = engineer.parcel_consistency_checks(df).groupby("check")[["eligible", "flagged"]].sum()
    assert checks.loc["repeat_parcel_area_ratio_within_5pct_of_sqft_per_sqm"].tolist() == [2, 2]
    assert checks.loc["repeat_parcel_coordinate_shift_over_1km"].tolist() == [2, 1]


def test_manifest_accepts_line_ending_changes_but_not_content_changes(tmp_path):
    table = tmp_path / "metrics.csv"
    marker = tmp_path / "run.json"
    table.write_bytes(b"model,MAE\r\nRidge,1\r\n")
    config.publish_manifest(marker, [table])
    table.write_bytes(b"model,MAE\nRidge,1\n")
    config.read_manifest(marker, [table])
    table.write_bytes(b"model,MAE\nRidge,2\n")
    with pytest.raises(RuntimeError, match="Incomplete or stale"):
        config.read_manifest(marker, [table])


def test_comparables_respect_the_availability_lag(monkeypatch):
    sales = pd.DataFrame({"nbhd": ["n1"] * 3, "char_bldg_sf": [1000.0] * 3,
                          "sale_date": pd.to_datetime(["2025-05-15", "2025-02-15", "2022-01-01"])})
    monkeypatch.setattr(predict, "store", lambda: {"comps": sales})
    when = pd.Timestamp("2025-06-01")
    assert len(predict.comparables("n1", when, 1000)) == 1
    assert len(predict.comparables("n1", when, 1000, min_days=90)) == 1
    assert predict.comparables("n1", when, 1000, min_days=120).empty
    assert len(predict.comparables("n1", when, 1000, min_days=10)) == 2


def test_portable_load_matches_joblib_for_xgboost(tmp_path):
    from xgboost import XGBRegressor

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    model = XGBRegressor(n_estimators=20, max_depth=3).fit(x, x[:, 0] * 2 + rng.normal(size=200))
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": model}, path)
    restored = portable.load(path)["pipeline"]
    np.testing.assert_allclose(restored.predict(x), model.predict(x), rtol=1e-6)


def test_iqr_area_caps_learn_from_fit_and_update_dependent_features():
    from research_notes.preprocessing_study import cap_areas

    fields = dict(sale_year=2022, char_yrblt=1975, char_fbath=2, char_hbath=1,
                  char_rooms=5, char_beds=3)
    fit = pd.DataFrame({
        **fields, "class": "203", "char_bldg_sf": [1000., 1000., 1200., 1200.],
        "char_land_sf": [2000., 2200., 2400., 2600.],
    })
    hold = pd.DataFrame({
        **fields, "class": "203", "char_bldg_sf": [9000., 600., np.nan],
        "char_land_sf": [9000., 2000., np.nan], "sale_price": [600_000, 200_000, 150_000],
    })
    outcomes = cap_areas(fit, hold)

    assert outcomes == {"building_sf_upper": 1500., "land_sf_upper": 2900.,
                        "fit_rows_capped": 0, "validation_rows_capped": 2}
    assert hold["char_bldg_sf"].iloc[:2].tolist() == [1500., 700.]
    assert hold["char_land_sf"].iloc[:2].tolist() == [2900., 2000.]
    assert hold["sqft_per_room"].iloc[:2].tolist() == [300., 140.]
    assert np.isnan(hold["log_bldg_sf"].iloc[2])
    assert hold["sale_price"].tolist() == [600_000, 200_000, 150_000]
