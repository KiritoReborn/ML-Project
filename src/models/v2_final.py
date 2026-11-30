"""Refit the locked v2 blend on sales before July 2023 and score the later sales once.

    python -m src.models.v2_final RUN_DIR [RUN_DIR ...]

Member weights come from reports/metrics/v2_blend.json (chosen on development folds only).
A member's {job}__later.parquet is reused when a RUN_DIR already has it (GPU members from
Kaggle); otherwise it is trained here. July-December 2023 calibrates the ranges, 2024-25 is
the retrospective test and 2026 the drift check. The test period was examined by earlier
versions of this project, so it is not a fresh holdout.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS, METRICS, PROCESSED, ROOT
from src.evaluation.metrics import regression_metrics
from src.models import hybrid

OUT = ARTIFACTS / "valuation-v2"
DATA = PROCESSED / "v2"
PERIODS = {"calibration": ("2023-07-01", "2024-01-01"), "test": ("2024-01-01", "2026-01-01"),
           "drift_2026": ("2026-01-01", "2100-01-01")}


def trainer():
    spec = importlib.util.spec_from_file_location("v2_train", ROOT / "kaggle/v2_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def member_predictions(job_id, folders, jobs):
    """Saved later-period predictions for a job, training it now if no run has them."""
    for folder in [OUT / "members", *folders]:
        path = folder / f"{job_id}__later.parquet"
        if path.exists():
            return pd.read_parquet(path)
    train = trainer()
    job, encoders = dict(jobs[job_id], device="cpu"), {}
    sets = json.loads((DATA / "feature_sets.json").read_text())
    predictions, _ = train.run(job, "later", DATA, sets, encoders)
    predictions.to_parquet(OUT / "members" / f"{job_id}__later.parquet", index=False)
    encoder = encoders[job_id]
    joblib.dump({"job": job, "model": train.KEEP[job_id], "numeric": encoder.numeric,
                 "categorical": encoder.categorical, "levels": encoder.levels,
                 "smear": float(predictions.smear.iloc[0])}, OUT / "members" / f"{job_id}.joblib", compress=3)
    print(f"fitted {job_id}", flush=True)
    return predictions


def blend(parts, weights, view):
    total = None
    for member, weight in weights.items():
        job_id, back = member.split("|")
        p = parts[job_id]
        p = p[p["view"] == view].sort_values("sale_id")
        dollars = np.exp(p.log_prediction.to_numpy(float)) * (p.smear.to_numpy() if back == "smear" else 1.0)
        total = weight * dollars if total is None else total + weight * dollars
    base = p[["sale_id", "sale_date", "sale_price"]].reset_index(drop=True)
    return base.assign(prediction=total)


def within(frame, period):
    start, end = PERIODS[period]
    return frame[(frame.sale_date >= start) & (frame.sale_date < end)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--blend", type=Path, default=METRICS / "v2_blend.json")
    args = parser.parse_args(argv)
    (OUT / "members").mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.blend.read_text(encoding="utf-8"))
    weights = selection["weights"]
    jobs = {}
    for folder in args.folders:
        jobs.update({j["id"]: j for j in json.loads((folder / "jobs.json").read_text())})
    ids = list(dict.fromkeys(m.split("|")[0] for m in weights))
    parts = {job_id: member_predictions(job_id, args.folders, jobs) for job_id in ids}

    details = hybrid.read_prepared(hybrid.FIT_END)[
        ["sale_id", "pin", "nbhd", "township_code", "class", "lat", "lon", "char_bldg_sf", "sale_year"]]
    rows, saved, intervals = [], [], {}
    for view in ("frozen", "rolling"):  # frozen is the primary result
        table = blend(parts, weights, view)
        cal = within(table, "calibration")
        band = hybrid.calibration_interval(cal.sale_price.to_numpy(), cal.prediction.to_numpy(), "v2 blend", view)
        intervals[view] = band
        log = np.log(table.prediction.to_numpy())
        bucket = np.digitize(log, band["pred_log_edges"])
        table["lower"] = np.exp(log + np.asarray(band["res_q05"])[bucket])
        table["upper"] = np.exp(log + np.asarray(band["res_q95"])[bucket])
        for period in PERIODS:
            part = within(table, period)
            actual = part.sale_price.to_numpy()
            covered = part.sale_price.between(part.lower, part.upper)
            rows.append(dict(history=view, period=period,
                             **regression_metrics(np.log(actual), np.log(part.prediction.to_numpy())),
                             coverage=float(covered.mean()),
                             lower_miss_rate=float((part.sale_price < part.lower).mean()),
                             upper_miss_rate=float((part.sale_price > part.upper).mean()),
                             median_width=float((part.upper - part.lower).median())))
            saved.append(part.assign(history=view, period=period))
    evaluation = pd.DataFrame(rows)
    evaluation.to_csv(OUT / "evaluation.csv", index=False)
    predictions = pd.concat(saved, ignore_index=True).merge(details, on="sale_id", how="left", validate="many_to_one")
    predictions.to_parquet(OUT / "predictions.parquet", index=False)

    # month-clustered bootstrap against the previously served hybrid on the same sales
    old = pd.read_parquet(ARTIFACTS / "hybrid-v1/predictions.parquet")
    pairs = []
    for period in ("test", "drift_2026"):
        new = predictions.query("history == 'rolling' and period == @period")
        match = new.merge(old.query("period == @period")[["sale_id", "prediction"]], on="sale_id",
                          suffixes=("", "_old"), validate="one_to_one")
        if len(match) != len(new):
            raise ValueError("v2 and hybrid-v1 scored different sales")
        error = np.abs(match.prediction - match.sale_price)
        before = np.abs(match.prediction_old - match.sale_price)
        pairs.append(dict(period=period, history="rolling", hybrid_v1_MAE=float(before.mean()),
                          v2_MAE=float(error.mean()),
                          **hybrid.paired_difference(match.sale_date, error, before)))
    pd.DataFrame(pairs).to_csv(OUT / "paired_vs_hybrid_v1.csv", index=False)
    (OUT / "interval.json").write_text(json.dumps(intervals, indent=2), encoding="utf-8")
    (OUT / "blend.json").write_text(json.dumps(
        {**selection, "jobs": {i: jobs[i] for i in ids}, "fit_end": hybrid.FIT_END}, indent=2), encoding="utf-8")
    shown = ["history", "period", "n", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "coverage"]
    print(evaluation[[c for c in shown if c in evaluation]].to_string(index=False))
    print(pd.DataFrame(pairs).to_string(index=False))


if __name__ == "__main__":
    main()
