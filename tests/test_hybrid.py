import numpy as np
import pandas as pd
import pytest

from src.models.form_adjustment import combine
from src.models.hybrid import (EXCLUDED, calibration_interval, compare_reference, feature_groups,
                               paired_difference, prepare_valuation, selection_table)
from src.models.hybrid_history import MarketHistory


def test_history_proxy_freeze_and_exact_boundary():
    history = pd.DataFrame({
        "sale_date": pd.to_datetime(["2022-08-01", "2022-11-01", "2023-06-01"]),
        "pin": ["p"] * 3, "nbhd": ["N"] * 3, "township_code": ["T"] * 3,
        "sale_price": [100_000, 300_000, 900_000], "char_bldg_sf": [1000] * 3,
    })
    query = history.iloc[[2]].drop(columns="sale_price").copy()
    lookup = MarketHistory(history, "2023-09-01")
    dynamic = lookup.features(query)
    frozen = lookup.features(query, freeze="2022-12-31")
    assert dynamic.prev_logp.iloc[0] == np.log(300_000)
    assert frozen.prev_logp.iloc[0] == np.log(100_000)
    assert frozen.nbhd_med_logp_12m.iloc[0] == np.log(100_000)
    boundary = query.assign(sale_date=pd.Timestamp("2023-01-30"))
    assert lookup.features(boundary).prev_logp.iloc[0] == np.log(100_000)
    assert lookup.features(boundary.assign(sale_date=pd.Timestamp("2023-01-31"))).prev_logp.iloc[0] == np.log(300_000)
    future = lookup.features(query.assign(sale_date=pd.Timestamp("2050-01-01")))
    mature = lookup.features(query.assign(sale_date=pd.Timestamp("2023-09-01")))
    assert future.nbhd_med_logp_12m.iloc[0] == mature.nbhd_med_logp_12m.iloc[0]
    assert future.prev_logp.iloc[0] == mature.prev_logp.iloc[0]


def test_selection_uses_pooled_scores_and_excludes_small_baselines():
    rows = []
    for name, prediction, features in [("a", [100, 180, 180], 106), ("b", [150, 200, 200], 106),
                                       ("baseline", [100, 200, 200], 2)]:
        rows.append(pd.DataFrame(dict(candidate=name, prediction=prediction,
                                      sale_price=[100, 200, 200], features=features)))
    scores = selection_table(pd.concat(rows))
    assert list(scores.candidate) == ["a", "b", "baseline"]


def test_paired_delta_is_clustered_by_month():
    difference = paired_difference(
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01"])),
        np.array([10., 15., 20.]), np.array([5., 10., 15.]),
    )
    assert difference == {"delta_MAE": 5., "ci_low": 5., "ci_high": 5., "n": 3, "months": 2}


def test_frozen_calibration_centers_on_frozen_predictions():
    actual = np.linspace(150_000, 300_000, 320)
    rolling = calibration_interval(actual, actual, "blend", "rolling")
    frozen = calibration_interval(actual, actual * .8, "blend", "fixed_June_2023")

    assert frozen["history_mode"] == "fixed_June_2023"
    assert frozen["calibration_rows"] == len(actual)
    np.testing.assert_allclose(frozen["pred_log_edges"], np.asarray(rolling["pred_log_edges"]) + np.log(.8))
    np.testing.assert_allclose(frozen["res_q05"], -np.log(.8))
    np.testing.assert_allclose(frozen["res_q95"], -np.log(.8))


def test_form_price_gate_preserves_predictions_below_the_cutoff():
    base = np.array([150_000., 275_000., 450_000.])
    form = np.array([260_000., 300_000., 550_000.])
    np.testing.assert_array_equal(combine(base, form, 275_000., .5), [150_000., 287_500., 500_000.])


def test_inventory_excludes_all_audited_fields():
    fields = sum(feature_groups(), [])
    assert len(set(fields)) == len(fields) == 102
    assert EXCLUDED.isdisjoint(fields)
    assert not any(c.startswith(("macro_", "acs_")) for c in fields)


def test_v3_reference_aligns_by_sale_and_checks_actuals(tmp_path):
    values = pd.DataFrame({"sale_id": ["b", "a"], "period": ["test", "test"],
                           "sale_date": pd.to_datetime(["2024-02-01", "2024-01-01"]),
                           "sale_price": [200., 100.], "prediction": [190., 90.]})
    v3 = values.iloc[::-1].assign(y=lambda p: np.log(p.sale_price),
                                  pred_LightGBM=lambda p: np.log(p.sale_price - 5), split="test")
    out = tmp_path / "v3.parquet"
    v3.to_parquet(out)
    assert compare_reference(values, "v3", out)[0]["delta_MAE"] == pytest.approx(5.0)
    v3.assign(y=v3.y + 1).to_parquet(out)
    with pytest.raises(ValueError, match="unmatched"):
        compare_reference(values, "v3", out)


def test_serving_recomputes_temporal_fields_from_requested_date():
    past = pd.DataFrame({"sale_date": pd.to_datetime(["2021-01-01"]), "pin": ["p"], "nbhd": ["N"],
                         "township_code": ["T"], "sale_price": [100_000], "char_bldg_sf": [1_000]})
    past["sale_date"] = past.sale_date.astype("datetime64[us]")
    row = past.drop(columns="sale_price").assign(sale_date=pd.Timestamp("2025-02-01"), char_yrblt=2000,
                                                   sale_month=1, time_index_months=0, age_at_sale=0)
    lookup = MarketHistory(past, "2025-12-01")
    result = prepare_valuation({"freeze": None, "extra": ""}, lookup, row).iloc[0]
    assert result.sale_month == 2
    assert result.time_index_months == 11 * 12 + 1
    assert result.age_at_sale == 25
    assert result.has_prev_sale == 1


def test_blend_explanation_sums_to_served_price():
    from types import SimpleNamespace

    from src.models.hybrid import JOBS, explain_matrix, fit_member, predict_matrix

    rng = np.random.default_rng(0)
    num, low, high = feature_groups()
    n = 300
    frame = pd.DataFrame({name: rng.normal(size=n) for name in num})
    for name in low + high:
        frame[name] = rng.choice(["a", "b", "c"], size=n)
    frame["sale_price"] = np.exp(12 + frame[num[0]] * .3 + rng.normal(scale=.1, size=n))
    args = SimpleNamespace(smoke=True, threads=1, gpu=False)
    members = [fit_member(learner, frame, "", args, ())[0] for learner in JOBS["Cat_LGBM_XGB_blend"][0]]
    model = {"members": members, "groups": (num, low, high), "releases": (), "extra": ""}
    base, contributions, blend, served = explain_matrix(model, frame.iloc[[5]])
    assert np.isclose(served, np.log(predict_matrix(model, frame.iloc[[5]])[0]))
    assert np.isclose(base + contributions.sum() + blend, served)
    assert set(contributions.index) == set(num + low + high)
    assert abs(blend) < .05
