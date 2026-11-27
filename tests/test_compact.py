import numpy as np
import pandas as pd
import pytest

from src.inference import predict
from src.models import compact


def test_selects_from_pooled_holdouts_and_applies_tiebreakers():
    scores = pd.DataFrame([
        {"candidate": name, "configuration": "large", "n_features": count, "eligible": eligible,
         "split": split, "n": n, "MAE": mae, "MedAPE": medape}
        for name, count, eligible, errors, medape in [
            ("reference", 50, False, [1, 1], .01),
            ("wide", 90, True, [20, 3], .20),
            ("narrow", 51, True, [20, 3], .20),
            ("best_small_fold", 60, True, [22, 1], .10),
        ]
        for split, n, mae in zip(["tune_2022", "val"], [30, 10], errors)
    ])
    shortlist = compact.development_order(scores)
    assert shortlist.candidate.tolist() == ["narrow", "wide", "best_small_fold"]
    assert shortlist.iloc[0].pooled_MAE == pytest.approx(15.75)


def test_ranking_requires_positive_held_out_signal_and_is_deterministic():
    folds = pd.DataFrame({"2020": [10, 5, -1, 5], "2021": [0, 5, 0, 5]},
                         index=["one_fold", "beta", "noise", "alpha"])
    ranking = compact.rank_features(folds, ["one_fold", "beta", "noise", "alpha"], 2)
    assert ranking.index[ranking.selected].tolist() == ["alpha", "beta"]
    with pytest.raises(ValueError, match="positive"):
        compact.rank_features(folds, ["one_fold", "beta", "noise", "alpha"], 4)


def test_compact_prediction_uses_artifact_schema_and_explicit_interval(monkeypatch):
    class Pipeline:
        def predict(self, frame):
            assert list(frame) == ["b", "a"]
            return np.array([np.log(100_000)])

    artifact = {"pipeline": Pipeline(), "smear": 1.2, "features": ["b", "a"]}
    interval = {"model": "CompactLightGBM", "pred_log_edges": [], "res_q05": [-.1], "res_q95": [.2]}
    monkeypatch.setattr(predict, "compact_model", lambda: (artifact, interval))
    result = predict.predict_compact(pd.DataFrame({"a": [1], "unused": [3], "b": [2]}))
    assert result["model"] == "CompactLightGBM"
    assert result["pred_usd"] == pytest.approx(120_000)
    assert predict.interval_for(result["pred_log"], interval=interval) == pytest.approx(
        (120_000 * np.exp(-.1), 120_000 * np.exp(.2)))


def test_serving_rejects_the_historical_50_predictor_bundle(monkeypatch):
    monkeypatch.setattr(predict, "read_manifest", lambda *_: {"n_features": 50})
    with pytest.raises(RuntimeError, match="more than 50"):
        predict.compact_model()


def test_fold_replays_history_from_raw_dates_and_excludes_held_out_sales():
    rows = pd.DataFrame({
        "sale_id": ["prior", "march", "june"], "sale_date": pd.to_datetime(
            ["2019-10-01", "2020-03-01", "2020-06-01"]),
        "sale_year": [2019, 2020, 2020], "split": ["train"] * 3,
        "sale_price": [100_000, 900_000, 800_000], "pin": ["parcel"] * 3,
        "nbhd": ["area"] * 3, "township_code": ["town"] * 3,
        "char_bldg_sf": [1000.0] * 3, "is_multifamily": [0] * 3,
        "time_index_months": [69.0, 74.0, 77.0], "nbhd_med_logp_12m": [999.0] * 3,
        "prev_logp": [999.0] * 3,
    })
    train, hold = compact.chronological_fold(rows, 2020, ["nbhd_med_logp_12m", "prev_logp"], 100)
    assert train.sale_id.tolist() == ["prior"]
    assert hold.sale_id.tolist() == ["march", "june"]
    for col in ["nbhd_med_logp_12m", "prev_logp"]:
        assert hold[col].to_numpy() == pytest.approx([np.log(100_000)] * 2)
