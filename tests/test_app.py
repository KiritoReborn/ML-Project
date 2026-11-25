import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.inference import predict


@pytest.mark.parametrize("empty", [True, False])
def test_flag_explorer_handles_empty_or_single_class_data(monkeypatch, tmp_path, empty):
    monkeypatch.setattr(config, "METRICS", tmp_path)
    monkeypatch.setattr(config, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(config, "FIGS", tmp_path)
    monkeypatch.setattr(predict, "models", lambda: ({"DecisionTree": {}}, {"model": "DecisionTree"}))
    monkeypatch.setattr(predict, "store", lambda: {
        "profile": pd.DataFrame({"township_name": ["Example"], "n_recent_sales": [1],
                                 "municipality": ["Example"], "median_price_recent": [200_000]}, index=["n1"]),
        "comps": pd.DataFrame(),
        "nbhd_mkt": pd.DataFrame({"nbhd": ["n1"], "mi": [130], "nbhd_med_logp_12m": [12.0]}),
    })
    monkeypatch.setattr(predict, "build_row", lambda *args, **kwargs: pd.DataFrame({"example": [1]}))
    monkeypatch.setattr(predict, "predict_all", lambda _: pd.DataFrame(
        {"model": ["DecisionTree"], "pred_log": [12.0], "pred_usd": [np.exp(12)]}))
    monkeypatch.setattr(predict, "interval_for", lambda _: (100_000, 200_000))
    monkeypatch.setattr(predict, "comparables", lambda *args: pd.DataFrame())
    benchmark = pd.DataFrame({"model": ["DecisionTree"], "split": ["test"], **{c: [.1] for c in [
        "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "log_RMSE",
        "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "fit_s",
    ]}})
    benchmark.to_csv(tmp_path / "benchmark_test.csv", index=False)
    flags = pd.DataFrame({"flag": ["within expected range"], "township_code": ["1"], "sale_id": ["test"],
                          "lat": [42.], "lon": [-88.], "gap_pct": [0.], "actual_usd": [100_000], "pred_usd": [100_000]})
    (flags.iloc[:0] if empty else flags).to_parquet(tmp_path / "discrepancy_flags.parquet", index=False)

    app = AppTest.from_file(config.ROOT / "app" / "streamlit_app.py").run(timeout=30)
    assert not app.exception
    explorer = app.tabs[4]
    if empty:
        assert "No test sales" in explorer.info[0].value
    else:
        assert explorer.multiselect[0].value == ["within expected range"]
        assert len(explorer.dataframe[0].value) == 1
        explorer.multiselect[0].set_value([])
        app.run()
        assert not app.exception
        assert "No test sales match" in app.tabs[4].info[0].value


def test_app_stops_cleanly_when_artifacts_are_incomplete(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "RUN_MANIFEST", tmp_path / "absent.json")
    app = AppTest.from_file(config.ROOT / "app" / "streamlit_app.py").run()
    assert not app.exception
    assert "Incomplete or stale artifacts" in app.error[0].value
