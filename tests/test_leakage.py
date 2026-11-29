"""Unit tests for the leakage guarantees claimed in docs/leakage_audit.md.

Run: .venv/Scripts/python.exe -m pytest -q
"""
import numpy as np
import pandas as pd

from src.data.build_dataset import asof_join
from src.features.engineer import market_features
from src.models.preprocessing import FrequencyEncoder


def _toy_sales():
    dates = pd.to_datetime(["2016-01-15", "2016-03-10", "2016-06-01", "2016-09-01", "2017-01-20", "2017-02-10"])
    df = pd.DataFrame({
        "sale_id": [f"s{i}" for i in range(6)],
        "pin": ["A", "B", "A", "C", "B", "D"],
        "nbhd": ["n1"] * 6, "township_code": ["t1"] * 6,
        "sale_date": dates, "sale_price": [100_000, 200_000, 150_000, 300_000, 250_000, 10_000_000],
        "char_bldg_sf": [1000.0] * 6,
    })
    df["sale_year"] = df.sale_date.dt.year
    df["time_index_months"] = (df.sale_year - 2014) * 12 + df.sale_date.dt.month - 1
    return df


def test_market_stats_exclude_own_same_month_and_future():
    df = _toy_sales()
    out = market_features(df, history_end="2030-12-31").set_index("sale_id")
    # s5 (Feb 2017, $10M) must not influence any statistic, including its own
    assert out.loc["s5", "nbhd_med_logp_12m"] < np.log(1_000_000)
    # s0 is the first sale: no history at all
    assert np.isnan(out.loc["s0", "nbhd_med_logp_12m"])
    # s1 (Mar 2016) window = months [m-13, m-2] -> only Jan 2016 sale (s0)
    assert np.isclose(out.loc["s1", "nbhd_med_logp_12m"], np.log(100_000))
    # s4 (Jan 2017) window ends Nov 2016 -> s0..s3, not s4/s5
    assert np.isclose(out.loc["s4", "nbhd_n_12m"], 4)


def test_history_end_truncates_history():
    df = _toy_sales()
    out = market_features(df, history_end="2016-05-31").set_index("sale_id")
    # history only s0, s1 -> Jan 2017 sale sees only those two
    assert out.loc["s4", "nbhd_n_12m"] == 2


def test_sales_after_cutoff_carry_the_last_window_forward():
    df = _toy_sales()
    df.loc[5, ["sale_date", "sale_year", "time_index_months"]] = [pd.Timestamp("2019-06-01"), 2019, 65]
    out = market_features(df, history_end="2016-05-31").set_index("sale_id")
    # long after the cut-off the window still ends at the cut-off, using only pre-cut-off sales
    assert out.loc["s5", "nbhd_n_12m"] == 2
    assert np.isclose(out.loc["s5", "nbhd_med_logp_12m"], np.log([100_000, 200_000]).mean())


def test_previous_sale_only_past():
    df = _toy_sales()
    out = market_features(df, history_end="2030-12-31").set_index("sale_id")
    assert np.isclose(out.loc["s2", "prev_logp"], np.log(100_000))   # A sold before
    assert np.isnan(out.loc["s0", "prev_logp"])                      # first sale of A
    assert np.isclose(out.loc["s4", "prev_logp"], np.log(200_000))   # B


def test_cutoff_with_no_recent_records_keeps_empty_window():
    df = _toy_sales()
    df.loc[5, ["sale_date", "sale_year", "time_index_months"]] = [pd.Timestamp("2020-01-01"), 2020, 72]
    out = market_features(df, history_end="2019-12-31").set_index("sale_id")
    assert np.isnan(out.loc["s5", "nbhd_med_logp_12m"])


def test_asof_join_never_uses_future_tax_year():
    left = pd.DataFrame({"pin": ["A", "B"], "sale_year": [2018, 2018], "sale_id": ["a", "b"]})
    right = pd.DataFrame({"pin": ["A", "A", "B"], "year": [2018, 2019, 2019], "sqft": [1000.0, 2000.0, 3000.0]})
    out = asof_join(left, right, "pin", max_back=1, label="c").set_index("sale_id")
    assert out.loc["a", "sqft"] == 1000.0          # same-year record
    assert np.isnan(out.loc["b", "sqft"])          # only a FUTURE record exists -> not used


def test_frequency_encoder_fit_on_train_only():
    enc = FrequencyEncoder().fit(pd.DataFrame({"z": ["x", "x", "y", "y"]}))
    out = enc.transform(pd.DataFrame({"z": ["x", "new"]}))
    assert out[0, 0] == 0.5 and out[1, 0] == 0.0


def test_spatial_history_purges_held_out_prices_and_cross_township_parcels():
    from src.evaluation.generalisation import spatial_history

    frame = _toy_sales().assign(lat=41.8, lon=-87.7, is_multifamily=0)
    frame.loc[[2, 3], "township_code"] = "held_out"
    train = frame.loc[[0, 1, 4, 5]]
    hold = frame.loc[[2, 3]]
    fit, validation = spatial_history(train, hold)
    changed_fit, changed_validation = spatial_history(train, hold.assign(sale_price=99_000_000))

    assert fit.index.tolist() == [1, 4, 5]  # Earlier sale of held-out parcel A is excluded.
    assert validation["prev_logp"].isna().all()
    assert validation["town_med_logp_12m"].isna().all()
    assert np.isclose(validation.loc[3, "nbhd_med_logp_12m"], np.log(200_000))
    assert np.isclose(fit.loc[4, "nbhd_med_logp_12m"], np.log(200_000))
    pd.testing.assert_frame_equal(fit, changed_fit)
    pd.testing.assert_frame_equal(validation.drop(columns="sale_price"),
                                  changed_validation.drop(columns="sale_price"))
