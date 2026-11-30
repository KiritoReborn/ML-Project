"""Replay the served bundle on the report cohort and verify both history policies."""
import numpy as np
import pandas as pd

from src.config import ARTIFACTS, METRICS
from src.models import hybrid
from src.models.data import price_deciles


def main():
    folder = ARTIFACTS / "hybrid-v1"
    model, history, _ = hybrid.load_bundle(folder)
    sales = hybrid.read_prepared("2024-01-01", "2026-01-01")
    details = pd.read_parquet(hybrid.PREPARED, columns=["sale_id", "flag_distressed", "is_multifamily"])
    saved = pd.read_parquet(folder / "predictions.parquet").query("period == 'test'")
    sales["frozen"] = hybrid.predict_valuation(dict(model, freeze=hybrid.FIT_END), history, sales)
    sales = sales.drop(columns=["flag_distressed", "is_multifamily"], errors="ignore").merge(
        details, on="sale_id", validate="one_to_one", how="left")
    cohort = sales.merge(saved[["sale_id", "sale_price", "prediction"]], on=["sale_id", "sale_price"],
                         validate="one_to_one").rename(columns={"prediction": "rolling"})
    assert len(cohort) == len(sales) == len(saved)
    y = cohort.sale_price
    cohort["price_segment"] = np.select([y >= y.quantile(.99), y >= y.quantile(.95), y <= y.quantile(.05)],
                                        ["top 1% (luxury)", "top 1-5%", "bottom 5%"], "middle 90%")
    cohort["price_decile"] = price_deciles(y)
    cohort["age_band"] = pd.cut(cohort.age_at_sale, [-np.inf, 10, 30, 60, 90, np.inf],
                                labels=["0-10", "11-30", "31-60", "61-90", "90+"])
    cohort["sale_type"] = np.where(cohort.flag_distressed, "distress proxy (judicial/sheriff/special warranty)", "regular")
    cohort["property_type"] = np.where(cohort.is_multifamily.eq(1), "multi-family (2-6 units)", "single-family")
    fitting = pd.read_parquet(hybrid.PREPARED, columns=["pin", "sale_date"])
    cohort["seen_pin"] = cohort.pin.isin(fitting.loc[fitting.sale_date.lt(hybrid.FIT_END), "pin"])
    expected = pd.read_csv(METRICS / "served_blend_evaluation.csv").query("period == 'test'").set_index("history")
    rows = []
    for mode, policy in [("frozen", "fixed_June_2023"), ("rolling", "rolling")]:
        error = cohort[mode] - y
        cohort["abs_error"] = error.abs()
        cohort["ape"] = error.abs() / y
        cohort["above"] = error.gt(0)
        reference = expected.loc[policy]
        np.testing.assert_allclose([len(y), error.abs().mean(), cohort.ape.median()],
                                   [reference.n, reference.MAE, reference.MedAPE], rtol=1e-8)
        for by in ["price_segment", "price_decile", "sale_type", "property_type", "age_band", "sale_year", "seen_pin"]:
            result = cohort.groupby(by, observed=True, dropna=False).agg(
                n=("sale_id", "size"), MAE=("abs_error", "mean"), MedAPE=("ape", "median"),
                overpredicted=("above", "mean")).rename_axis("segment").reset_index()
            rows.append(result.assign(by=by, history=mode))
    pd.concat(rows, ignore_index=True).to_csv(METRICS / "served_segment_errors.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
