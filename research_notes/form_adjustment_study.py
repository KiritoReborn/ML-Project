"""Train and check the basic-form adjustment against a verified hybrid bundle.

Run from the repository root: python -m research_notes.form_adjustment_study
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from src.config import ARTIFACTS, publish_manifest, read_manifest
from src.evaluation.metrics import regression_metrics
from src.features.engineer import LOOP, haversine_km
from src.inference import predict
from src.models import form_adjustment as adjustment
from src.models import hybrid

PERIODS = (
    ("development", "2023-07-01", "2023-11-01"),
    ("calibration", "2023-11-01", "2024-01-01"),
    ("test", "2024-01-01", "2026-01-01"),
    ("drift", "2026-01-01", "2027-01-01"),
)


def project(rows, profile, history, model):
    """Batch the basic form for retrospective runs without calling Streamlit per sale."""
    matrix = profile.reindex(rows.nbhd).set_axis(rows.index).reindex(columns=sum(model["groups"], []))
    for name in (*adjustment.MEASUREMENTS, "nbhd", "class", "sale_date"):
        matrix[name] = rows[name]
    matrix["township_code"] = profile.township_code.reindex(rows.nbhd).to_numpy()
    matrix["pin"] = None
    matrix["is_multifamily"] = rows["class"].astype(str).isin(("211", "212")).astype(int)
    matrix["baths_total"] = matrix.char_fbath + .5 * matrix.char_hbath
    matrix["bldg_to_land_ratio"] = matrix.char_bldg_sf / matrix.char_land_sf
    matrix["sqft_per_room"] = matrix.char_bldg_sf / matrix.char_rooms
    matrix["beds_per_room"] = matrix.char_beds / matrix.char_rooms
    matrix["baths_per_bed"] = matrix.baths_total / matrix.char_beds.replace(0, np.nan)
    matrix["dist_loop_km"] = haversine_km(matrix.lat, matrix.lon, *LOOP)
    for name in ("char_bldg_sf", "char_yrblt", "char_beds", "char_land_sf"):
        matrix[f"miss_{name}"] = 0
    return hybrid.prepare_valuation(model, history, matrix)


def check_form_parity(rows, profile, history, model):
    sample = rows.sample(40, random_state=42)
    exact = []
    for index, row in sample.iterrows():
        inputs = predict.build_row(row.nbhd, row.sale_date, *(row[c] for c in adjustment.MEASUREMENTS),
                                   str(row["class"]))
        exact.append(inputs.copy().assign(sale_date=row.sale_date, pin=None, nbhd=row.nbhd,
                                          township_code=profile.loc[row.nbhd, "township_code"]).set_axis([index]))
    existing = hybrid.prepare_valuation(model, history, pd.concat(exact))
    batch = project(sample, profile, history, model)
    np.testing.assert_allclose(hybrid.predict_matrix(model, existing), hybrid.predict_matrix(model, batch),
                               rtol=1e-12)


def score(actual, predictions):
    stats = regression_metrics(np.log(actual), np.log(predictions))
    cheap = actual <= np.quantile(actual, .05)
    stats["cheap_medape"] = float(np.median(np.abs(predictions[cheap] / actual[cheap] - 1)))
    return {key: stats[key] for key in ("MAE", "RMSE", "MedAPE", "cheap_medape", "top1_MedAPE", "R2", "n")}


def choose(development):
    actual, base, form = (development[name].to_numpy() for name in ("sale_price", "base", "form"))
    baseline = score(actual, base)
    eligible = [(baseline["MAE"], float("inf"), 0.)]
    for threshold in np.quantile(base, [.4, .5, .6, .7, .8, .9]):
        for weight in (.5, 1.):
            candidate = score(actual, adjustment.combine(base, form, threshold, weight))
            if (candidate["cheap_medape"] <= baseline["cheap_medape"] + .015
                    and candidate["RMSE"] <= baseline["RMSE"] * 1.015
                    and candidate["MedAPE"] <= baseline["MedAPE"] + .002):
                eligible.append((candidate["MAE"], float(threshold), weight))
    return min(eligible)[1:]


def fit(bundle, output, threads):
    run = read_manifest(bundle / "manifest.json")
    model, history, _ = hybrid.load_bundle(bundle)
    if len(model["members"]) != 3 or model["freeze"] is not None:
        raise ValueError("The form adjustment requires the rolling three-model hybrid.")
    profile = predict.store()["profile"]
    source = hybrid.read_prepared(hybrid.FIT_END)
    complete = source[list(adjustment.MEASUREMENTS)].notna().all(axis=1)
    source = source.loc[complete & source.nbhd.isin(profile.index)
                        & source.char_yrblt.le(source.sale_date.dt.year)
                        & source.char_rooms.ge(1) & source.char_beds.ge(0)
                        & source.char_beds.le(source.char_rooms)
                        & source.char_bldg_sf.gt(0) & source.char_land_sf.gt(0)]
    check_form_parity(source, profile, history, model)
    future = project(source, profile, history, model)

    training, _ = hybrid.load_development()
    fitting = hybrid.attach_history(hybrid.fit_rows(training, "200k", False).assign(pin=None), history)
    domains = {name: pd.Index(fitting[name].astype("string").fillna("missing").unique())
               for name in adjustment.CATEGORICAL}
    estimator = LGBMRegressor(objective="regression_l1", n_estimators=640, num_leaves=63, min_child_samples=40,
                              subsample=.8, subsample_freq=1, colsample_bytree=.8, learning_rate=.05,
                              verbosity=-1, random_state=42, force_col_wise=True, n_jobs=threads)
    estimator.fit(adjustment.features(fitting, domains), np.log(fitting.sale_price))
    form = np.maximum(np.exp(estimator.predict(adjustment.features(future, domains))), 10_000)
    base = hybrid.predict_matrix(model, future)
    replay = source[["sale_date", "sale_price"]].assign(base=base, form=form)
    cohorts = {name: replay.loc[replay.sale_date.between(start, end, inclusive="left")].copy()
               for name, start, end in PERIODS}
    cutoff, weight = choose(cohorts["development"])
    for cohort in cohorts.values():
        cohort["gated"] = adjustment.combine(cohort.base, cohort.form, cutoff, weight)
    metrics = pd.DataFrame(
        dict(split=label, candidate=name, **score(cohort.sale_price.to_numpy(), cohort[name].to_numpy()))
        for label, cohort in cohorts.items() for name in ("base", "form", "gated")
    )
    print(metrics.to_string(index=False), flush=True)
    checks = metrics.set_index(["split", "candidate"])
    for label in ("test", "drift"):
        improved, original = checks.loc[(label, "gated")], checks.loc[(label, "base")]
        if not weight or improved.MAE >= original.MAE or improved.cheap_medape > original.cheap_medape + .015:
            raise RuntimeError("The locked adjustment failed the later-period MAE or cheap-sale acceptance check.")

    cal, test = cohorts["calibration"], cohorts["test"]
    band = hybrid.calibration_interval(cal.sale_price, cal.gated, "Form-adjusted hybrid", "rolling")
    band["calibration_period"] = "November-December 2023"
    log_pred = np.log(test.gated)
    buckets = np.digitize(log_pred, band["pred_log_edges"])
    lo = np.exp(log_pred + np.asarray(band["res_q05"])[buckets])
    hi = np.exp(log_pred + np.asarray(band["res_q95"])[buckets])
    summary = dict(n=len(test), MAE=float(checks.loc[("test", "gated"), "MAE"]),
                   coverage=float(test.sale_price.between(lo, hi).mean()))
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(dict(estimator=estimator, domains=domains, cutoff=cutoff, weight=weight),
                output / "model.joblib", compress=3)
    hybrid.atomic_json(output / "interval.json", band)
    metrics.to_csv(output / "evaluation.csv", index=False)
    publish_manifest(output / "manifest.json", list(output.iterdir()), base_id=run["id"], test=summary)
    print(f"Published to {output}. Test coverage {summary['coverage']:.1%}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ARTIFACTS / "hybrid-v1")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        fit(args.bundle, args.out or args.bundle / "form", args.threads)


if __name__ == "__main__":
    main()
