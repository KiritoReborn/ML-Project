import numpy as np
import pandas as pd
import pytest

from src.models.hybrid_history import PARCEL_COLUMNS, MarketHistory, hpi_offset


def sales(*rows):
    frame = pd.DataFrame(rows, columns=["sale_date", "pin", "sale_price"])
    return frame.assign(sale_date=pd.to_datetime(frame.sale_date), nbhd="N", township_code="T",
                        char_bldg_sf=1000.0, lat=41.8, lon=-87.7, is_multifamily=0)


def test_previous_sale_needs_proxy_availability_strictly_before_requested_day():
    # 2024-01-01 + 90 days = 2024-03-31 (leap year). Equality is not "strictly earlier".
    history = sales(("2024-01-01", "subject", 100_000))
    queries = sales(("2024-03-30", "subject", 999_999), ("2024-03-31", "subject", 999_999),
                    ("2024-04-01", "subject", 999_999), ("2024-04-01", "other", 999_999),
                    ("2024-01-01", "subject", 999_999)).drop(columns="sale_price")
    result = MarketHistory(history, "2025-01-01").features(queries)

    assert result.has_prev_sale.tolist() == [0, 0, 1, 0, 0]
    assert result.prev_logp.iloc[2] == pytest.approx(np.log(100_000))
    assert result.months_since_prev_sale.iloc[2] == pytest.approx(91 / 30.44)
    # Area windows use completed availability months: March availability counts from April.
    assert result.nbhd_med_logp_12m.isna().tolist() == [True, True, False, False, True]


def test_area_and_comparables_use_twelve_completed_availability_months():
    history = sales(("2022-09-30", "too-old", 900_000), ("2022-10-03", "one", 100_000),
                    ("2023-08-01", "two", 200_000), ("2023-09-30", "three", 300_000),
                    ("2023-10-04", "this-month", 900_000), ("2024-01-31", "future", 900_000))
    query = sales(("2024-01-31", "subject", 999_999)).drop(columns="sale_price")
    result = MarketHistory(history, "2025-01-01").features(query, comps=True).iloc[0]

    assert result.nbhd_n_12m == 3
    assert result.nbhd_med_logp_12m == pytest.approx(np.log(200_000))
    assert result.comp_n == 3
    assert result.comp_med_ppsf == pytest.approx(200)


def test_nearby_comparables_exclude_subject_even_when_prior_sale_is_eligible():
    history = sales(("2023-01-05", "one", 100_000), ("2023-01-06", "two", 200_000),
                    ("2023-01-07", "three", 300_000), ("2023-01-08", "subject", 900_000))
    query = sales(("2023-09-01", "subject", 999_999)).drop(columns="sale_price")
    result = MarketHistory(history, "2024-01-01").features(query, comps=True).iloc[0]

    assert result.prev_logp == pytest.approx(np.log(900_000))
    assert result.comp_n == 3
    assert result.comp_med_logp == pytest.approx(np.log(200_000))


def test_180_day_replay_respects_same_freeze_and_changes_eligible_history():
    history = sales(("2022-11-01", "subject", 100_000), ("2023-02-01", "subject", 200_000),
                    ("2023-05-01", "subject", 900_000))
    query = sales(("2024-01-01", "subject", 999_999)).drop(columns="sale_price")
    short = MarketHistory(history, "2024-02-01").features(query, freeze="2023-07-01").iloc[0]
    long = MarketHistory(history, "2024-02-01", lag_days=180).features(query, freeze="2023-07-01").iloc[0]

    assert short.prev_logp == pytest.approx(np.log(200_000))
    assert long.prev_logp == pytest.approx(np.log(100_000))
    assert short.nbhd_n_12m == 2
    assert long.nbhd_n_12m == 1


def test_hpi_offset_uses_following_month_and_carries_only_last_vintage():
    releases = (("2022-09-27", 188.96, "September issue"), ("2022-11-29", 186.87, "November issue"))
    dates = pd.Series(pd.to_datetime(["2022-11-30", "2022-12-01", "2025-10-01"]))

    assert hpi_offset(dates, releases) == pytest.approx(np.log([1.8896, 1.8687, 1.8687]))
    with pytest.raises(ValueError):
        hpi_offset(pd.Series(pd.to_datetime(["2022-09-30"])), releases)


def random_history(n=600, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "sale_date": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), unit="D"),
        "pin": rng.choice([f"p{i}" for i in range(150)], n), "sale_price": rng.uniform(5e4, 9e5, n).round(),
        "nbhd": rng.choice(["A", "B"], n), "township_code": "T", "char_bldg_sf": rng.uniform(600, 3000, n),
        "lat": 41.8 + rng.uniform(0, .02, n), "lon": -87.7 + rng.uniform(0, .02, n), "is_multifamily": 0})
    return frame


@pytest.mark.parametrize("lag", [90, 180])
@pytest.mark.parametrize("freeze", [None, "2022-03-15"])
def test_features_ignore_every_sale_not_yet_available(lag, freeze):
    """Changing or deleting sales unavailable at the query date (or freeze) never moves any feature."""
    history = random_history()
    queries = random_history(40, seed=1).drop(columns="sale_price").assign(
        sale_date=pd.to_datetime(["2022-06-10"] * 20 + ["2023-02-01"] * 20))
    base = MarketHistory(history, "2024-01-01", lag).features(queries, freeze=freeze, comps=True)
    for query_day in ("2022-06-10", "2023-02-01"):
        clock = min(pd.Timestamp(query_day), pd.Timestamp(freeze)) if freeze else pd.Timestamp(query_day)
        available = history.sale_date + pd.Timedelta(days=lag)
        rows = queries.sale_date.eq(query_day).to_numpy()
        # Day level: nothing available on or after the clock may affect any feature.
        later = history.assign(sale_price=history.sale_price.where(available.lt(clock), 1.0))
        same = MarketHistory(later, "2024-01-01", lag).features(queries, freeze=freeze, comps=True)
        pd.testing.assert_frame_equal(base[rows], same[rows])
        dropped = MarketHistory(history.loc[available.lt(clock)], "2024-01-01", lag)
        pd.testing.assert_frame_equal(base[rows], dropped.features(queries, freeze=freeze, comps=True)[rows])
        # Month level: area and comparable windows use completed availability months only.
        month = history.loc[available.lt(clock.replace(day=1))]
        area = MarketHistory(month, "2024-01-01", lag).features(queries, freeze=freeze, comps=True)
        columns = [c for c in base if c not in PARCEL_COLUMNS]
        pd.testing.assert_frame_equal(base.loc[rows, columns], area.loc[rows, columns])


def test_selected_inputs_exclude_ex_post_layers_and_recompute_history():
    from src.models.hybrid import EXCLUDED, feature_groups
    from src.models.hybrid_history import COMP_COLUMNS
    assert {"prox_num_foreclosure_in_half_mile_past_5_years", "prox_num_foreclosure_per_1000_pin_past_5_years",
            "prox_nearest_new_construction_km"} <= EXCLUDED
    used = set(sum(feature_groups(), []))
    assert len(used) == 106 - len(EXCLUDED) and not used & EXCLUDED
    assert not any(name.startswith(("macro_", "acs_")) for name in used)
    history = MarketHistory(random_history(), "2024-01-01").features(
        random_history(5, seed=2).drop(columns="sale_price"))
    inventory = pd.read_csv("reports/metrics/compact_features.csv")
    market = set(inventory.loc[inventory.group.eq("market_history"), "feature"]) & used
    assert len(market) == 20 and market <= set(history.columns)
    assert set(COMP_COLUMNS) <= set(sum(feature_groups("comp"), []))


def test_valuation_recomputes_date_inputs_for_requested_day():
    from src.models.hybrid import prepare_valuation
    row = random_history(1, seed=3).drop(columns="sale_price").assign(
        sale_date=pd.Timestamp("2025-08-15"), char_yrblt=1990.0, sale_month=1, time_index_months=0, age_at_sale=0)
    matrix = prepare_valuation({"freeze": None, "extra": ""}, MarketHistory(random_history(), "2024-01-01"), row)
    assert matrix[["sale_month", "time_index_months", "age_at_sale"]].iloc[0].tolist() == [8, 139, 35]
