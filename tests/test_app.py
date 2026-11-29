import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.inference import predict
from src.models import form_adjustment, hybrid
from src.models.hybrid_history import MarketHistory

interval_for = predict.interval_for


def missing_compact():
    raise RuntimeError("Compact artifacts missing")


@pytest.fixture
def app_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("RE_HYBRID_BUNDLE", str(tmp_path / "no-hybrid"))
    monkeypatch.setattr(config, "METRICS", tmp_path)
    monkeypatch.setattr(config, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(config, "FIGS", tmp_path)
    monkeypatch.setattr(config, "RUN_MANIFEST", tmp_path / "benchmark_run.json")
    config.RUN_MANIFEST.write_text('{"quick": true, "fit_rows": 20}', encoding="utf-8")
    monkeypatch.setattr(predict, "models", lambda: ({"DecisionTree": {}}, {"model": "DecisionTree"}))
    monkeypatch.setattr(predict, "compact_model", missing_compact)
    monkeypatch.setattr(predict, "store", lambda: {
        "profile": pd.DataFrame({"township_name": ["Example"], "n_recent_sales": [1],
                                 "municipality": ["Example"], "median_price_recent": [200_000]}, index=["n1"]),
        "comps": pd.DataFrame(),
        "nbhd_mkt": pd.DataFrame({"nbhd": ["n1"], "mi": [130], "nbhd_med_logp_12m": [12.0]}),
    })
    received = []

    def input_row(*args, **kwargs):
        if args[4] > args[1].year:
            raise ValueError("Year built must be on or before the valuation year.")
        received.append(args)
        return pd.DataFrame({"example": [1]})

    monkeypatch.setattr(predict, "build_row", input_row)
    monkeypatch.setattr(predict, "predict_all", lambda _: pd.DataFrame(
        {"model": ["DecisionTree"], "pred_log": [12.0], "pred_usd": [np.exp(12)]}))
    monkeypatch.setattr(predict, "interval_for", lambda _, interval=None: (
        (200_000, 400_000) if interval else (100_000, 200_000)))
    monkeypatch.setattr(predict, "comparables", lambda *args, **kwargs: pd.DataFrame())
    benchmark = pd.DataFrame({"model": ["DecisionTree"], "split": ["test"], **{c: [.1] for c in [
        "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "log_RMSE",
        "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "fit_s", "median_ratio", "COD", "PRD", "PRB",
    ]}})
    benchmark.to_csv(tmp_path / "benchmark_test.csv", index=False)
    return tmp_path, received, benchmark


SECTIONS = ["valuation", "model-comparison", "explanation", "comparable-sales", "price-gaps", "analyses", "methodology"]


def run_app():
    return AppTest.from_file(config.ROOT / "app" / "streamlit_app.py").run(timeout=30)


def view(app, index):
    """Open one app section and return its main-area elements."""
    app.query_params["page"] = SECTIONS[index]
    app.run(timeout=30)
    return app.main


@pytest.mark.parametrize("empty", [True, False])
def test_flag_explorer_handles_empty_or_single_class_data(app_artifacts, empty):
    tmp_path, received, _ = app_artifacts
    flags = pd.DataFrame({"flag": ["within expected range"], "township_code": ["1"], "sale_id": ["test"],
                          "lat": [42.], "lon": [-88.], "gap_pct": [0.], "actual_usd": [100_000], "pred_usd": [100_000]})
    (flags.iloc[:0] if empty else flags).to_parquet(tmp_path / "discrepancy_flags.parquet", index=False)

    app = run_app()
    assert not app.exception
    assert {"median_ratio", "COD", "PRD", "PRB"} <= set(view(app, 1).dataframe[0].value.columns)
    explorer = view(app, 4)
    if empty:
        assert "No test sales" in explorer.info[0].value
        app.checkbox[0].uncheck().run()
        assert not app.exception
        assert all(np.isnan(value) for value in received[-1][2:9])
        app.number_input(key="Building area (sqft)_False").set_value(2200).run()
        assert not app.exception
        assert received[-1][2] == 2200 and np.isnan(received[-1][3])
    else:
        assert explorer.multiselect[0].value == ["within expected range"]
        assert len(explorer.dataframe[0].value) == 1
        explorer.multiselect[0].set_value([])
        app.run()
        assert not app.exception
        assert "No test sales match" in view(app, 4).info[0].value


def test_app_stops_cleanly_when_artifacts_are_incomplete(monkeypatch, tmp_path):
    monkeypatch.setenv("RE_HYBRID_BUNDLE", str(tmp_path / "no-hybrid"))
    monkeypatch.setattr(predict, "RUN_MANIFEST", tmp_path / "absent.json")
    monkeypatch.setattr(predict, "compact_model", missing_compact)
    app = run_app()
    assert not app.exception
    assert "Incomplete or stale artifacts" in app.error[0].value


def test_invalid_property_history_leaves_reports_accessible(app_artifacts):
    app = run_app()
    assert view(app, 0).metric[0].value == "$162,755"
    assert any("Quick benchmark run" in caption.value for caption in app.caption)

    app.number_input(key="Year built_True").set_value(2026).run()
    assert not app.exception
    assert "Year built must be on or before the valuation year." in view(app, 0).error[0].value
    assert not view(app, 0).metric
    assert view(app, 1).dataframe[0].value["model"].tolist() == ["DecisionTree"]
    assert "Data" in view(app, 6).markdown[0].value

    app.number_input(key="Year built_True").set_value(2000).run()
    assert not app.exception
    assert view(app, 0).metric[0].value == "$162,755"


def test_compact_valuation_uses_its_own_range_coverage_and_flags(monkeypatch, app_artifacts):
    tmp_path, _, benchmark = app_artifacts
    coverage = tmp_path / "compact_interval_coverage.csv"
    pd.DataFrame({"split": ["test"], "group": ["all"], "by": ["overall"],
                  "coverage": [.87], "n": [100], "median_width_usd": [200_000]}).to_csv(coverage, index=False)
    benchmark.assign(model="CompactLightGBM").to_csv(tmp_path / "compact_comparison.csv", index=False)
    pd.DataFrame({"flag": ["sold above model value"], "township_code": ["1"], "sale_id": ["test"],
                  "lat": [np.nan], "lon": [np.nan], "gap_pct": [.75], "actual_usd": [525_000],
                  "pred_usd": [300_000]}).to_parquet(tmp_path / "compact_discrepancy_flags.parquet", index=False)
    monkeypatch.setattr(predict, "compact_model", lambda: (
        {"run": {"quick": True, "fit_rows": 20}, "coverage_path": coverage},
        {"model": "CompactLightGBM", "level": .9}), raising=False)
    monkeypatch.setattr(predict, "predict_compact", lambda _: {
        "model": "CompactLightGBM", "pred_log": np.log(300_000), "pred_usd": 300_000}, raising=False)

    app = run_app()
    assert not app.exception
    assert [m.value for m in view(app, 0).metric] == ["$300,000", "$200,000 – $400,000", "87.0%"]
    assert any("CompactLightGBM" in c.value for c in view(app, 0).caption)
    assert view(app, 4).multiselect[0].options == ["sold above model value"]
    assert view(app, 6).dataframe[0].value["coverage"].iloc[0] == .87

    def missing_benchmark():
        # a GPU-trained booster can fail this way while loading on a CPU-only machine
        raise OSError("Benchmark artifacts missing")

    monkeypatch.setattr(predict, "models", missing_benchmark)
    app = run_app()
    assert not app.exception
    assert view(app, 0).metric[0].value == "$300,000"
    comparison = view(app, 1)
    assert any("saved test results" in caption.value for caption in comparison.caption)
    assert set(comparison.dataframe[0].value["model"]) == {"DecisionTree", "CompactLightGBM"}
    assert len(comparison.get("plotly_chart")) == 1


def test_comparable_table_keeps_sales_without_map_coordinates(monkeypatch, app_artifacts):
    comparables = pd.DataFrame({
        "sale_date": pd.to_datetime(["2024-06-01"]), "sale_price": [180_000],
        "char_bldg_sf": [1_200], "char_yrblt": [1960], "char_beds": [3], "baths_total": [1.5],
        "class": ["203"], "lat": [np.nan], "lon": [np.nan],
    })
    monkeypatch.setattr(predict, "comparables", lambda *_, **__: comparables)

    app = run_app()
    assert not app.exception
    assert view(app, 3).dataframe[0].value["sale_price"].tolist() == [180_000]
    assert "coordinates" in view(app, 3).info[0].value


def test_maps_center_on_cook_county_and_round_flag_coordinates(monkeypatch, app_artifacts):
    tmp_path, _, _ = app_artifacts
    sale = pd.DataFrame({
        "sale_date": pd.to_datetime(["2024-06-01"]), "sale_price": [180_000],
        "char_bldg_sf": [1_200], "char_yrblt": [1960], "char_beds": [3], "baths_total": [1.5],
        "class": ["203"], "lat": [42.123], "lon": [-88.123],
    })
    monkeypatch.setattr(predict, "comparables", lambda *_, **__: sale)
    sale.assign(flag="sold below model value", township_code="1", sale_id="test", lat=42.123456,
                lon=-88.123456, gap_pct=-.4, actual_usd=180_000, pred_usd=300_000).to_parquet(
        tmp_path / "discrepancy_flags.parquet", index=False)

    app = run_app()
    assert not app.exception
    for tab, chart in ((3, 0), (4, 1)):
        spec = json.loads(view(app, tab).get("plotly_chart")[chart].proto.spec)
        assert spec["layout"]["map"]["center"] == {"lat": 42.123, "lon": -88.123}


@pytest.mark.skipif(not (config.MODELS / "compact_run.json").is_file(), reason="local compact bundle required")
def test_real_compact_serves_detailed_and_sparse_examples(monkeypatch, tmp_path):
    monkeypatch.setenv("RE_HYBRID_BUNDLE", str(tmp_path / "no-hybrid"))
    artifact, band = predict.compact_model()
    features = artifact["features"]
    assert len(set(features)) == artifact["run"]["n_features"] > 50
    app = AppTest.from_file(config.ROOT / "app" / "streamlit_app.py").run(timeout=150)
    for sparse in (False, True):
        if sparse:
            app.checkbox[0].uncheck().run(timeout=150)
        assert not app.exception and not view(app, 0).error
        assert any(band["model"] in c.value for c in view(app, 0).caption)
        assert view(app, 0).dataframe[0].value.index.tolist() == features
        estimate, interval, coverage = [metric.value for metric in view(app, 0).metric]
        low, high = [int(value.strip().replace("$", "").replace(",", "")) for value in interval.split(chr(8211))]
        assert 0 < low < int(estimate[1:].replace(",", "")) < high
        measured = pd.read_csv(artifact["coverage_path"]).query("split == 'test' and by == 'overall'")
        assert coverage == f"{measured.coverage.iloc[0]:.1%}"
        print(f"Real {'sparse' if sparse else 'detailed'} example {estimate}, {interval}, coverage {coverage}")


def test_hybrid_form_matches_direct_valuation_and_served_history(monkeypatch, app_artifacts):
    folder, _, _ = app_artifacts
    monkeypatch.setenv("RE_HYBRID_BUNDLE", str(folder))
    monkeypatch.setattr(predict, "interval_for", interval_for)
    records = pd.DataFrame({
        "sale_date": pd.to_datetime(["2024-06-01", "2024-09-01"]),
        "pin": ["01234567890123", "11234567890123"], "nbhd": ["n1", "n1"], "township_code": ["1", "1"],
        "sale_price": [290_000, 310_000], "char_bldg_sf": [1200, 1400],
        "lat": [42.1235, 42.125], "lon": [-88.1235, -88.125], "is_multifamily": [0, 0],
    })
    history = MarketHistory(records, "2026-11-25", lag_days=90)
    features = ["nbhd_med_logp_12m", "prev_logp", "char_bldg_sf", "lat", "lon"] + [f"extra{i}" for i in range(98)]
    model = {"members": [], "groups": (features, [], []),
             "freeze": None, "extra": "comp", "prior": np.log(200_000)}
    band = {"model": "Hybrid test", "level": .9, "pred_log_edges": [], "res_q05": [-.3], "res_q95": [.4]}
    report = pd.DataFrame({"period": ["test", "test"], "history": ["rolling", "fixed_June_2023"],
                           "coverage": [.86, .12], "median_width": [215_000, 10_000], "n": [2, 2],
                           "MedAPE": [.17, .8], "MAE": [50_000, 900_000],
                           "upper_miss_rate": [.08, .5], "lower_miss_rate": [.06, .38]})
    report.to_csv(folder / "evaluation.csv", index=False)
    records.drop(columns="pin").assign(period="test", prediction=[300_000, 400_000],
                                       lower=[230_000, 350_000], upper=[365_000, 480_000],
                                       flag=["within expected range", "sold below model value"],
                                       sale_id=["a", "b"]).to_parquet(folder / "predictions.parquet", index=False)
    joblib.dump(model, folder / "model.joblib")
    records.to_parquet(folder / "history.parquet", index=False)
    (folder / "interval.json").write_text(json.dumps(band), encoding="utf-8")
    files = ["evaluation.csv", "predictions.parquet", "model.joblib", "history.parquet", "interval.json"]
    config.publish_manifest(folder / "manifest.json", [folder / name for name in files],
                            version=1, smoke=False, candidate=band["model"], history_mode="rolling",
                            lag_days=90, snapshot="2026-11-25", feature_count=103, fit_rows=325_000)
    profile = predict.store()["profile"]
    profile["township_code"] = "1"
    profile["lat"], profile["lon"] = 42.125, -88.125
    store = {**predict.store(), "profile": profile}
    monkeypatch.setattr(predict, "store", lambda: store)

    def build(nbhd, ts, bldg, land, year, beds, rooms, fb, hb, pclass, overrides=None, **kwargs):
        return pd.DataFrame([{"nbhd": nbhd, "township_code": "1", "lat": 42.125, "lon": -88.125,
                              "char_bldg_sf": bldg, "is_multifamily": int(pclass in {"211", "212"}),
                              **(overrides or {})}])

    monkeypatch.setattr(predict, "build_row", build)
    app = run_app()
    pin = next(widget for widget in app.text_input if widget.label == "Parcel PIN")
    pin.set_value("123").run(timeout=30)
    assert "14 digits" in view(app, 0).error[0].value
    app.text_input[0].set_value("01-23-456-789-0123")
    next(widget for widget in app.number_input if widget.label == "Latitude").set_value(42.124).run(timeout=30)
    assert "both latitude and longitude" in view(app, 0).error[0].value
    next(widget for widget in app.number_input if widget.label == "Longitude").set_value(-88.124)
    app.run(timeout=30)
    for sparse in (False, True):
        if sparse:
            app.checkbox[0].uncheck().run(timeout=30)
        raw = build("n1", pd.Timestamp("2025-06-01"), np.nan if sparse else 1400, None, None, None, None,
                    None, None, "203").assign(sale_date=pd.Timestamp("2025-06-01"), pin="01234567890123",
                                               lat=42.124, lon=-88.124)
        expected = hybrid.predict_valuation(model, history, raw)[0]
        bin_index = np.digitize(np.log(expected), band["pred_log_edges"])
        low = expected * np.exp(band["res_q05"][bin_index])
        high = expected * np.exp(band["res_q95"][bin_index])
        assert not app.exception and not view(app, 0).error
        assert [m.value for m in view(app, 0).metric] == [
            f"${expected:,.0f}", f"${low:,.0f} – ${high:,.0f}", "86.0%",
        ]
        captions = " ".join(c.value for c in view(app, 0).caption)
        assert "103 original predictors" in captions and "90 days" in captions
        shown = view(app, 0).dataframe[0].value["value"].astype(float)
        assert shown["prev_logp"] == pytest.approx(np.log(290_000))
        assert shown["lat"] == 42.124 and shown["lon"] == -88.124
        if sparse:
            assert np.isnan(shown["char_bldg_sf"])
        else:
            assert shown["char_bldg_sf"] == 1400
    assert view(app, 4).dataframe[0].value["pred_usd"].tolist() == [400_000]
    assert view(app, 2).subheader[1].value == "Earlier model explanation · DecisionTree"


def test_smoke_bundle_uses_compact_or_benchmark_fallback(monkeypatch, app_artifacts):
    folder, _, _ = app_artifacts
    monkeypatch.setenv("RE_HYBRID_BUNDLE", str(folder))
    (folder / "evaluation.csv").write_text("period\ntest\n", encoding="utf-8")
    (folder / "predictions.parquet").touch()
    config.publish_manifest(folder / "manifest.json", [folder / "evaluation.csv", folder / "predictions.parquet"],
                            version=1, smoke=True, candidate="Smoke example")

    def unexpected_load(folder):
        pytest.fail("Smoke artifacts must be rejected before loading the model")

    monkeypatch.setattr(hybrid, "load_bundle", unexpected_load)
    app = run_app()
    assert not app.exception
    assert view(app, 0).metric[0].value == "$162,755"
    assert all("Smoke example" not in c.value for c in view(app, 0).caption)


def test_real_hybrid_matches_direct_valuation_in_detailed_and_sparse_modes():
    folder = Path(os.environ.get("RE_HYBRID_BUNDLE", config.ARTIFACTS / "hybrid-v1"))
    if not (folder / "manifest.json").exists():
        pytest.skip("verified full hybrid bundle required")
    model, history, band = hybrid.load_bundle(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    report = pd.read_csv(folder / "evaluation.csv")
    measured = report.loc[report.period.eq("test") & report.history.eq(manifest["history_mode"]), "coverage"].item()
    app = AppTest.from_file(config.ROOT / "app" / "streamlit_app.py").run(timeout=150)
    assert not app.exception and not view(app, 0).error
    assert any(band["model"] in c.value for c in view(app, 0).caption)
    count = manifest.get("original_feature_count", manifest["feature_count"])
    assert any(f"{count} original predictors" in c.value for c in view(app, 0).caption)
    if count != manifest["feature_count"]:
        assert any(f"{manifest['feature_count']} total predictors" in c.value for c in view(app, 0).caption)
    assert any(f"{manifest['lag_days']} days" in item.value for item in view(app, 0).caption)
    nbhd = app.sidebar.selectbox[1].value
    prop_class = app.sidebar.selectbox[2].value
    date = pd.Timestamp(app.sidebar.date_input[0].value)
    township = predict.store()["profile"].loc[nbhd, "township_code"]
    for sparse in (False, True):
        if sparse:
            app.checkbox[0].uncheck().run(timeout=150)
        suffix = str(not sparse)
        entered = [app.number_input(key=f"{label}_{suffix}").value for label in [
            "Building area (sqft)", "Land area (sqft)", "Year built", "Bedrooms", "Total rooms", "Full baths", "Half baths",
        ]]
        row = predict.build_row(nbhd, date, *(value if value is not None else np.nan for value in entered),
                                prop_class).assign(sale_date=date, township_code=township)
        expected = hybrid.predict_valuation(model, history, row)[0]
        low, high = predict.interval_for(np.log(expected), interval=band)
        assert not app.exception and not view(app, 0).error
        assert view(app, 0).dataframe[0].value.index.tolist() == sum(model["groups"], [])
        expected_metrics = [
            f"${expected:,.0f}", f"${low:,.0f} – ${high:,.0f}", f"{measured:.1%}",
        ]
        form = folder / "form"
        if not sparse and (form / "manifest.json").is_file():
            artifact, form_band, _ = form_adjustment.load(form, manifest["id"])
            inputs = hybrid.prepare_valuation(model, history, row)
            adjusted = form_adjustment.estimate(artifact, inputs, expected)[0]
            lo, hi = predict.interval_for(np.log(adjusted), interval=form_band)
            expected_metrics += [f"${adjusted:,.0f}", f"${lo:,.0f} - ${hi:,.0f}"]
        assert [m.value for m in view(app, 0).metric] == expected_metrics
        print(f"Hybrid {'sparse' if sparse else 'detailed'} estimate ${expected:,.0f}, "
              f"range ${low:,.0f} to ${high:,.0f}, measured coverage {measured:.1%}")
