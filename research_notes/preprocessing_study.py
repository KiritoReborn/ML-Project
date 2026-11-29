"""Measure training-sale screening against fixed chronological evaluation cohorts."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_notes.final_candidate_study import fit_member, forecasts, metrics
from src.config import ARTIFACTS
from src.features import engineer
from src.models import hybrid
from src.models.data import stratified_train_sample

FOLDS = (
    ("2022Q4", "2022-10-01", "2023-01-01"),
    ("2023H1", "2023-01-01", "2023-07-01"),
)
COURT_OR_FORECLOSURE = {
    "Judicial Sale", "Sheriff's Deed", "Deed in lieu of Foreclosure",
    "Judge's Deed", "Selling Officer's Deed", "Court Officer's Deed",
}
POLICIES = ("current", "registry_flag", "court_or_foreclosure", "trim_price_tails", "verified_cleanup")
IQR_POLICY = "verified_cleanup_iqr"
AREA_COLUMNS = ["char_bldg_sf", "char_land_sf"]
SOURCE_COLUMNS = ["pin", "sale_date", "sale_filter_less_than_10k", "mydec_deed_type"]


def screen(frame, policy):
    nominal = frame.sale_filter_less_than_10k.fillna(False)
    if policy in {"registry_flag", "verified_cleanup", IQR_POLICY}:
        return ~nominal
    if policy == "court_or_foreclosure":
        return ~nominal & ~frame.mydec_deed_type.isin(COURT_OR_FORECLOSURE)
    return pd.Series(True, index=frame.index)


def cap_areas(train, valid):
    """Learn IQR fences from fitting measurements and apply them to both cohorts."""
    q1, q3 = train[AREA_COLUMNS].quantile([.25, .75]).to_numpy()
    spread = 1.5 * (q3 - q1)
    lower = pd.Series(q1 - spread, index=AREA_COLUMNS)
    upper = pd.Series(q3 + spread, index=AREA_COLUMNS)
    evidence = {"building_sf_upper": upper["char_bldg_sf"], "land_sf_upper": upper["char_land_sf"]}
    for cohort, frame in (("fit", train), ("validation", valid)):
        values = frame[AREA_COLUMNS]
        evidence[f"{cohort}_rows_capped"] = int(
            (values.lt(lower) | values.gt(upper)).any(axis="columns").sum()
        )
        frame[AREA_COLUMNS] = values.clip(lower=lower, upper=upper, axis="columns")
        engineer.property_features(frame)
    return evidence


def run(output, sample, threads, policies):
    groups = hybrid.feature_groups()
    sales, raw = hybrid.load_development()
    data = pd.read_parquet(hybrid.JOINED, columns=SOURCE_COLUMNS,
                           filters=[("sale_date", "<", pd.Timestamp(hybrid.FIT_END))])
    quality = data.set_index(["pin", "sale_date"])
    sales = sales.join(quality, on=["pin", "sale_date"], validate="one_to_one")
    raw = raw.join(quality, on=["pin", "sale_date"], validate="one_to_one")
    dates = sales.sale_date
    rows = []
    for period, start, end in FOLDS:
        known = sales.loc[(dates + pd.Timedelta(days=hybrid.LAG_DAYS)).lt(start)]
        sample_ids = stratified_train_sample(known.assign(split="train"), sample)
        fit = known.loc[sample_ids]
        hold = sales.loc[dates.between(start, end, inclusive="left")]
        lo, hi = known.sale_price.quantile([.005, .995])
        for policy in policies:
            t0 = perf_counter()
            if policy == "trim_price_tails":
                selected = fit.sale_price.between(lo, hi)
                history_rows = raw
            else:
                selected = screen(fit, policy)
                history_rows = raw.loc[screen(raw, policy)]
            history = hybrid.MarketHistory(history_rows, end)
            train = hybrid.attach_history(fit.loc[selected], history)
            valid = hybrid.attach_history(hold, history)
            evidence = {}
            if policy in {"verified_cleanup", IQR_POLICY}:
                for frame in (train, valid):
                    engineer.clean_values(frame)
                    engineer.property_features(frame)
            if policy == IQR_POLICY:
                evidence = cap_areas(train, valid)
            member = fit_member("lgbm_abs", train, groups, threads, 420)
            prediction = forecasts(valid, groups, [member])[:, 0]
            rows.append(dict(
                fold=period, policy=policy, initial_fit=len(fit), fitted=len(train),
                trimmed_low=lo if policy == "trim_price_tails" else np.nan,
                trimmed_high=hi if policy == "trim_price_tails" else np.nan,
                **evidence, **metrics(valid, prediction),
            ))
            print(period, policy, "fitted", len(train), "MAE", round(rows[-1]["MAE"]),
                  "cheap MedAPE", round(rows[-1]["cheap_MedAPE"] * 100, 2),
                  f"{perf_counter() - t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(output, index=False, lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "hybrid-v1" / "preprocessing-study.csv")
    parser.add_argument("--sample", type=int, default=65_000)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--policies", nargs="+", choices=(*POLICIES, IQR_POLICY), default=POLICIES)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        run(args.output, args.sample, args.threads, args.policies)


if __name__ == "__main__":
    main()
