"""Improvement experiments on top of the locked hybrid.

Fits (member, variant) jobs on the hybrid's development folds, or on the final fit pool for the
2024-25 test and 2026 drift sales, and saves each job's dollar predictions so that variants and
blends can be compared afterwards without refitting.

    python research_notes/improve.py fit --out DIR --stage dev  --jobs lgbm_abs:base,lgbm_abs:rel
    python research_notes/improve.py fit --out DIR --stage test --jobs lgbm_abs:rel,xgb_sq:rel
    python research_notes/improve.py report --out DIR

Variants (combine with "+", e.g. rel+rot):
    base  the hybrid's own setup
    rel   target is log price minus the area's prior 12-month median log price
    rot   adds coordinates rotated by 15, 30, 45 and 60 degrees
    rw    recency weights, half-life of three years before the fold cutoff
    tuned the member's tuned settings from TUNED below
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import smearing  # noqa: E402
from src.models import hybrid  # noqa: E402
from src.models.hybrid_history import HISTORY_COLUMNS, LAG_DAYS, MarketHistory  # noqa: E402
from src.models.zoo import make_pipeline  # noqa: E402

ANGLES = (15, 30, 45, 60)
ROT = [f"rot{a}_{axis}" for a in ANGLES for axis in ("x", "y")]
HALF_LIFE_YEARS = 3.0
TUNED: dict[str, dict] = {}


def rotate(frame):
    lat, lon = frame.lat.astype(float), frame.lon.astype(float)
    x, y = (lon + 87.65) * np.cos(np.radians(41.85)), lat - 41.85
    out = {}
    for a in ANGLES:
        t = np.radians(a)
        out[f"rot{a}_x"] = x * np.cos(t) - y * np.sin(t)
        out[f"rot{a}_y"] = x * np.sin(t) + y * np.cos(t)
    return frame.assign(**out)


def area_offset(frame, prior):
    return frame.nbhd_med_logp_12m.fillna(frame.town_med_logp_12m).fillna(prior).to_numpy()


def groups_for(variant):
    num, low, high = hybrid.feature_groups()
    return (num + ROT if "rot" in variant else num), low, high


def fit_job(member, variant, train, views, cutoff, args):
    parts = set(variant.split("+"))
    groups = groups_for(parts)
    train = rotate(train) if "rot" in parts else train
    prior = float(np.median(np.log(train.sale_price)))
    offset = area_offset(train, prior) if "rel" in parts else 0.0
    target = np.log(train.sale_price.to_numpy()) - offset
    est = hybrid.estimator(member, False, args.threads, args.gpu)
    if "tuned" in parts and TUNED.get(member):
        est.set_params(**TUNED[member])
    pipe = make_pipeline("full", False, est, groups)
    fit_kwargs = {}
    if "rw" in parts:
        age = (pd.Timestamp(cutoff) - pd.to_datetime(train.sale_date)).dt.days / 365.25
        fit_kwargs["model__sample_weight"] = 0.5 ** (age.to_numpy() / HALF_LIFE_YEARS)
    t = perf_counter()
    x = hybrid.inputs(train, groups)
    pipe.fit(x, target, **fit_kwargs)
    if member.startswith("xgb") and args.gpu:
        pipe.named_steps["model"].set_params(device="cpu")
    smear = smearing(target - pipe.predict(x))
    out = {}
    for name, frame in views.items():
        frame = rotate(frame) if "rot" in parts else frame
        off = area_offset(frame, prior) if "rel" in parts else 0.0
        out[name] = np.exp(pipe.predict(hybrid.inputs(frame, groups)) + off) * smear
    return out, perf_counter() - t


def dev_folds(frame, history):
    for fold, start, end in hybrid.FOLDS:
        part = frame.loc[frame.sale_date.lt(end)]
        train = part.loc[(part.sale_date + pd.Timedelta(days=LAG_DAYS)).lt(start)]
        hold = part.loc[part.sale_date.ge(start)]
        h = MarketHistory(history.loc[history.sale_date.lt(end)], end, LAG_DAYS)
        yield fold, start, hybrid.attach_history(train, h), {"hold": hybrid.attach_history(hold, h)}


def test_fold(frame, history):
    fit = frame.loc[(frame.sale_date + pd.Timedelta(days=LAG_DAYS)).lt(hybrid.TEST_START)]
    later = hybrid.read_prepared(hybrid.FIT_END)
    h = MarketHistory(pd.concat([history, later[HISTORY_COLUMNS]], ignore_index=True), hybrid.SNAPSHOT)
    views = {"test": later.loc[later.sale_date.ge(hybrid.TEST_START) & later.sale_date.lt(hybrid.DRIFT_START)],
             "drift_2026": later.loc[later.sale_date.ge(hybrid.DRIFT_START)]}
    yield "final", hybrid.FIT_END, hybrid.attach_history(fit, h), {k: hybrid.attach_history(v, h)
                                                                   for k, v in views.items()}


def fit(args):
    frame, history = hybrid.load_development()
    jobs = [tuple(j.split(":")) for j in args.jobs.split(",")]
    folds = dev_folds(frame, history) if args.stage == "dev" else test_fold(frame, history)
    for fold, cutoff, train, views in folds:
        for name, v in views.items():
            path = args.out / f"{fold}__{name}__actual.parquet"
            if not path.exists():
                v[["sale_id", "sale_date", "sale_price"]].to_parquet(path, index=False)
        for member, variant in jobs:
            paths = {name: args.out / f"{fold}__{name}__{member}__{variant}.npy" for name in views}
            if all(p.exists() for p in paths.values()):
                continue
            preds, secs = fit_job(member, variant, train, views, cutoff, args)
            for name, p in preds.items():
                np.save(paths[name], p)
                actual = views[name].sale_price.to_numpy()
                print(f"{fold} {name} {member}:{variant} MAE ${np.abs(p - actual).mean():,.0f} "
                      f"MedAPE {np.median(np.abs(p / actual - 1)):.4f} ({secs:.0f}s)", flush=True)


SPACES = {
    "lgbm_abs": {"num_leaves": [63, 127, 255, 511], "min_child_samples": [10, 20, 40, 80],
                 "learning_rate": [.03, .05, .08], "colsample_bytree": [.5, .7, .9],
                 "subsample": [.7, .8, 1.0], "reg_lambda": [0.0, 1.0, 5.0]},
    "cat_abs": {"depth": [6, 8, 10], "learning_rate": [.05, .08, .12], "l2_leaf_reg": [1, 3, 10],
                "border_count": [128, 254], "iterations": [1500, 3000]},
    "xgb_sq": {"max_depth": [6, 8, 10], "min_child_weight": [1, 5, 20], "learning_rate": [.03, .05, .08],
               "colsample_bytree": [.5, .7, .9], "subsample": [.7, .8, 1.0], "reg_lambda": [1.0, 5.0]},
}
TREES = {"lgbm_abs": ("n_estimators", 80), "xgb_sq": ("n_estimators", 60)}  # trees = budget / learning rate


def tune(args):
    """Random search on the 2022 fold only; the 2023H1 fold stays unseen for the later check."""
    frame, history = hybrid.load_development()
    fold, cutoff, train, views = next(dev_folds(frame, history))
    actual = views["hold"].sale_price.to_numpy()
    rng = np.random.default_rng(args.seed)
    path = args.out / f"tune_{args.member}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for trial in range(len(rows), args.trials):
        space = SPACES[args.member]
        params = {k: (v[rng.integers(len(v))]) for k, v in space.items()}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        if args.member in TREES:
            key, budget = TREES[args.member]
            params[key] = int(round(budget / params["learning_rate"] / 50)) * 50
        TUNED[args.member] = params
        preds, secs = fit_job(args.member, "tuned", train, views, cutoff, args)
        mae_ = float(np.abs(preds["hold"] - actual).mean())
        rows.append(dict(trial=trial, MAE=mae_, seconds=secs, params=json.dumps(params)))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{args.member} trial {trial}: MAE ${mae_:,.0f} ({secs:.0f}s) {params}", flush=True)
    best = min(rows, key=lambda r: r["MAE"])
    tuned_path = args.out / "tuned.json"
    tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
    tuned[args.member] = json.loads(best["params"])
    tuned_path.write_text(json.dumps(tuned, indent=2))
    print(f"best {args.member}: ${best['MAE']:,.0f} {best['params']}", flush=True)


def report(args):
    preds = {}
    for path in sorted(args.out.glob("*.npy")):
        fold, name, member, variant = path.stem.split("__")
        preds.setdefault((fold, name), {})[f"{member}:{variant}"] = np.load(path)
    rows = []
    for (fold, name), jobs in preds.items():
        actual = pd.read_parquet(args.out / f"{fold}__{name}__actual.parquet").sale_price.to_numpy()
        candidates = dict(jobs)
        keys = sorted(jobs)
        for r in (2, 3):
            for combo in itertools.combinations(keys, r):
                candidates[" + ".join(combo)] = np.mean([jobs[k] for k in combo], axis=0)
        for label, p in candidates.items():
            rows.append(dict(fold=fold, period=name, candidate=label, n=len(actual),
                             MAE=float(np.abs(p - actual).mean()), MedAPE=float(np.median(np.abs(p / actual - 1))),
                             within_10pct=float(np.mean(np.abs(p / actual - 1) <= .1))))
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "report.csv", index=False)
    dev = table.loc[table.fold.isin(["2022", "2023H1"])]
    if len(dev):
        pooled = (dev.assign(w=dev.MAE * dev.n).groupby("candidate")[["w", "n"]].sum()
                  .assign(pooled_MAE=lambda d: d.w / d.n).pooled_MAE)
        wide = dev.pivot(index="candidate", columns="fold", values="MAE").join(pooled).sort_values("pooled_MAE")
        wide = wide.loc[wide.notna().all(axis=1)]
        print("DEVELOPMENT (pooled over both folds)")
        print(wide.round(0).head(args.top).to_string())
    final = table.loc[table.fold.eq("final")]
    if len(final):
        print("\nTEST / DRIFT")
        print(final.pivot(index="candidate", columns="period", values="MAE").sort_values("test").round(0)
              .head(args.top).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--stage", choices=["dev", "test"], required=True)
    f.add_argument("--jobs", required=True)
    f.add_argument("--threads", type=int, default=8)
    f.add_argument("--gpu", action="store_true")
    f.add_argument("--tuned", type=Path, help="JSON of tuned settings per member")
    t = sub.add_parser("tune")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--member", choices=list(SPACES), required=True)
    t.add_argument("--trials", type=int, default=20)
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--gpu", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "fit":
        if args.tuned:
            TUNED.update(json.loads(args.tuned.read_text()))
        fit(args)
    elif args.cmd == "tune":
        tune(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
