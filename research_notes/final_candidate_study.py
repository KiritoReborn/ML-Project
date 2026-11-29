"""Compare native CatBoost and cheaper-home corrections on chronological folds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from src.config import ARTIFACTS, SEED, read_manifest
from src.evaluation.metrics import smearing
from src.models import hybrid
from src.models.data import stratified_train_sample

FOLDS = (
    ("2021H1", "2021-01-01", "2021-07-01"),
    ("2021H2", "2021-07-01", "2022-01-01"),
    ("2022Q1", "2022-01-01", "2022-04-01"),
    ("2022Q4", "2022-10-01", "2023-01-01"),
    ("2023H1", "2023-01-01", "2023-07-01"),
)
ENCODED_MEMBERS = ("cat_abs_tuned", "lgbm_abs", "xgb_sq_tuned")
SIGNALS = ("char_bldg_sf", "char_land_sf", "age_at_sale", "is_multifamily",
           "nbhd_n_12m", "nbhd_med_logp_12m", "nbhd_med_ppsf_12m",
           "town_med_logp_12m", "town_med_ppsf_12m", "prev_logp",
           "months_since_prev_sale", "nbhd_growth_6m", "town_growth_6m")
CORRECTION_CUTOFFS = (160_000, 225_000, 300_000, 400_000)
REPORT_FOLDS = ("2022Q4", "2023H1")


def fit_member(name, frame, groups, threads, iterations=None, native=False):
    est = hybrid.estimator(name, False, threads, False)
    if iterations is not None:
        est.set_params(**{("iterations" if name.startswith("cat") else "n_estimators"): iterations})
    x = hybrid.inputs(frame, groups)
    y = np.log(frame.sale_price.to_numpy())
    if native:
        pipe = est.set_params(cat_features=groups[1] + groups[2])
    else:
        pipe = hybrid.make_pipeline("full", False, est, groups)
    pipe.fit(x, y)
    return pipe, smearing(y - pipe.predict(x))


def forecasts(frame, groups, members, offset=0):
    x = hybrid.inputs(frame, groups)
    return np.column_stack([np.exp(est.predict(x) + offset) * smear for est, smear in members])


def correction_features(frame, base):
    signal = frame.reindex(columns=SIGNALS).apply(pd.to_numeric, errors="coerce")
    signal["log_base"] = np.log(base)
    for col in ("nbhd_med_logp_12m", "town_med_logp_12m", "prev_logp"):
        signal[f"{col}_relative"] = signal[col] - signal.log_base
    return signal.replace([np.inf, -np.inf], np.nan)


def correct(base, offsets, cutoff, strength):
    # Fade out before the price threshold so the correction stays continuous there.
    low_price_weight = np.clip((cutoff - base) / (cutoff / 2), 0., 1.)
    return base * np.exp(strength * low_price_weight * np.clip(offsets, -.7, .1))


def correction_model(frame, policy, threads):
    base = frame[f"base_{policy}"].to_numpy()
    y = frame.sale_price.to_numpy()
    target = np.log(y / base)
    model = LGBMRegressor(objective="regression_l1", n_estimators=240, num_leaves=15,
                          min_child_samples=100, learning_rate=.04, reg_lambda=3,
                          random_state=SEED, n_jobs=threads, verbosity=-1, force_col_wise=True)
    model.fit(correction_features(frame, base), target,
              sample_weight=np.clip(np.sqrt(np.median(y) / y), .6, 2.4))
    return model


def metrics(frame, prediction):
    y = frame.sale_price.to_numpy()
    error = prediction - y
    ape = np.abs(error) / y
    cheap = y <= np.quantile(y, .05)
    high = y >= np.quantile(y, .99)
    return dict(n=len(y), MAE=float(np.mean(abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                R2=float(1 - np.sum(error**2) / np.sum((y - y.mean())**2)),
                MedAPE=float(np.median(ape)), cheap_MAE=float(np.mean(abs(error[cheap]))),
                cheap_MedAPE=float(np.median(ape[cheap])), cheap_over=float(np.mean(error[cheap] > 0)),
                top1_MAE=float(np.mean(abs(error[high]))), cheap_n=int(cheap.sum()))


def acceptable(candidate, base):
    return (candidate["MAE"] <= base["MAE"] * 1.0075
            and candidate["RMSE"] <= base["RMSE"] * 1.02
            and candidate["top1_MAE"] <= base["top1_MAE"] * 1.01
            and candidate["cheap_MedAPE"] <= base["cheap_MedAPE"] - .01)


def folds(output, threads, sample):
    config_path = output / "fold_config.json"
    config = {"sample": sample, "seed": SEED, "lag_days": hybrid.LAG_DAYS}
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Use a fresh output folder after changing the chronological fit settings.")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    sales, raw = hybrid.load_development()
    history = hybrid.MarketHistory(raw, hybrid.FIT_END)
    groups = hybrid.feature_groups()
    recent = hybrid.attach_history(sales, history)
    for label, start, end in FOLDS:
        path = output / f"{label}.parquet"
        if path.is_file():
            continue
        t = perf_counter()
        fit = recent.loc[(recent.sale_date + pd.Timedelta(days=hybrid.LAG_DAYS)).lt(start)]
        fit = fit.loc[stratified_train_sample(fit.assign(split="train"), sample)]
        hold = recent.loc[recent.sale_date.between(start, end, inclusive="left")]
        fixed = hybrid.attach_history(hold, history, freeze=start)
        members = [fit_member(name, fit, groups, threads, iterations)
                   for name, iterations in zip(ENCODED_MEMBERS, (650, 850, 700))]
        native = fit_member("cat_abs_tuned", fit, groups, threads, 650, native=True)
        result = hold.reindex(columns=["sale_id", "sale_date", "sale_price", *SIGNALS]).copy()
        for policy, views in (("rolling", hold), ("frozen", fixed)):
            predictions = forecasts(views, groups, [*members, native])
            for col in SIGNALS:
                if col in views:
                    result[f"{col}_{policy}"] = views[col]
            result[f"encoded_{policy}"] = predictions[:, 0]
            result[f"native_{policy}"] = predictions[:, 3]
            result[f"base_{policy}"] = predictions[:, :3].mean(axis=1)
            result[f"native_blend_{policy}"] = predictions[:, 1:].mean(axis=1)
        result["fold"] = label
        checkpoint = path.with_suffix(".parquet.tmp")
        result.to_parquet(checkpoint, index=False)
        checkpoint.replace(path)
        print(f"{label}: {len(fit):,} fit / {len(hold):,} scored in {perf_counter()-t:.1f}s", flush=True)

    path = output / "cold_townships.csv"
    if not path.is_file():
        start, end = FOLDS[-1][1:]
        training = sales.loc[(sales.sale_date + pd.Timedelta(days=hybrid.LAG_DAYS)).lt(start)]
        counts = training.township_code.value_counts()
        towns = counts.loc[counts.ge(1000)].sort_index().index[::5]
        reserve = sales.loc[sales.sale_date.between(start, end, inclusive="left") & sales.township_code.isin(towns)]
        training = training.loc[~training.township_code.isin(towns) & ~training.pin.isin(reserve.pin)]
        training = training.loc[stratified_train_sample(training.assign(split="train"), sample)]
        permitted = raw.loc[~raw.township_code.isin(towns) & ~raw.pin.isin(reserve.pin)]
        cold = hybrid.MarketHistory(permitted, start)
        train = hybrid.attach_history(training, cold)
        test = hybrid.attach_history(reserve, cold, freeze=start)
        runners = [fit_member("cat_abs_tuned", train, groups, threads, 650, native=mode)
                   for mode in (False, True)]
        paired = forecasts(test, groups, runners)
        pd.DataFrame([dict(model=name, towns=len(towns), fit_rows=len(train), **metrics(test, paired[:, i]))
                      for i, name in enumerate(("encoded", "native"))]).to_csv(path, index=False)
        print(f"Cold township check: {len(towns)} unseen townships, {len(test):,} sales", flush=True)


def policy_frame(frame, policy):
    available = [col for col in SIGNALS if f"{col}_{policy}" in frame]
    rename = {f"{col}_{policy}": col for col in available}
    return frame.drop(columns=available).rename(columns=rename)


def fit_correction(frame, policy, threads):
    train_end = pd.Timestamp("2022-01-01") - pd.Timedelta(days=hybrid.LAG_DAYS)
    train = frame.loc[frame.sale_date.lt(train_end)]
    model = correction_model(train, policy, threads)
    tune = frame.loc[frame.fold.eq("2022Q1")]
    base = tune[f"base_{policy}"].to_numpy()
    offsets = model.predict(correction_features(tune, base))
    baseline = metrics(tune, base)
    passing = []
    for cutoff in CORRECTION_CUTOFFS:
        for strength in (.25, .5, .75, 1.):
            result = metrics(tune, correct(base, offsets, cutoff, strength))
            if acceptable(result, baseline):
                passing.append((result["MAE"], cutoff, strength))
    _, cutoff, strength = min(passing, default=(baseline["MAE"], 0, 0.))
    return model, dict(cutoff=cutoff, strength=strength, correction_fit_rows=len(train))


def evidence(output, threads):
    oof = pd.concat([pd.read_parquet(output / f"{fold}.parquet") for fold, _, _ in FOLDS], ignore_index=True)
    rows, chosen = [], {}
    for policy in ("rolling", "frozen"):
        frame = policy_frame(oof, policy)
        correction, chosen[policy] = fit_correction(frame, policy, threads)
        cutoff, strength = (chosen[policy][name] for name in ("cutoff", "strength"))
        if strength:
            offsets = correction.predict(correction_features(frame, frame[f"base_{policy}"].to_numpy()))
            frame = frame.assign(offset=offsets)
        print(policy, chosen[policy], flush=True)
        for fold in ("2022Q1", *REPORT_FOLDS):
            x = frame.loc[frame.fold.eq(fold)]
            base = x[f"base_{policy}"].to_numpy()
            candidates = {name: x[f"{name}_{policy}"].to_numpy()
                          for name in ("base", "encoded", "native", "native_blend")}
            candidates["correction"] = correct(base, x.offset.to_numpy(), cutoff, strength) if strength else base
            for name, pred in candidates.items():
                rows.append(dict(policy=policy, fold=fold, model=name, **metrics(x, pred)))
        if strength:
            joblib.dump(correction, output / f"correction_{policy}.joblib")
    report = pd.DataFrame(rows)
    report.to_csv(output / "locked_folds.csv", index=False)
    (output / "settings.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(report[["policy", "fold", "model", "MAE", "RMSE", "cheap_MedAPE", "cheap_over", "top1_MAE"]]
          .round(4).to_string(index=False), flush=True)


def better_native(candidate, base):
    return (candidate["MAE"] < base["MAE"] and candidate["RMSE"] <= base["RMSE"] * 1.02
            and candidate["top1_MAE"] <= base["top1_MAE"] * 1.01
            and candidate["cheap_MedAPE"] <= base["cheap_MedAPE"] + .01)


def nominate(output):
    report = pd.read_csv(output / "locked_folds.csv").set_index(["policy", "fold", "model"])
    nominees = {}
    for policy in ("rolling", "frozen"):
        choices = []
        for name, guard in (("base", None), ("native_blend", better_native), ("correction", acceptable)):
            rows = [report.loc[(policy, fold, name)] for fold in REPORT_FOLDS]
            bases = [report.loc[(policy, fold, "base")] for fold in REPORT_FOLDS]
            if guard is None or all(guard(row, base) for row, base in zip(rows, bases)):
                choices.append((sum(row.MAE * row.n for row in rows) / sum(row.n for row in rows), name))
        nominees[policy] = min(choices)[1]
    (output / "nominees.json").write_text(json.dumps(nominees, indent=2), encoding="utf-8")
    print("Locked-fold nominees:", nominees, flush=True)
    return nominees


def fit_full_native(bundle, output, threads):
    sales, _ = hybrid.load_development()
    model, history, _ = hybrid.load_bundle(bundle)
    maturity = sales.sale_date + pd.Timedelta(days=hybrid.LAG_DAYS)
    fit = hybrid.prepare_valuation(model, history, sales.loc[maturity.lt(hybrid.TEST_START)])
    print(f"Native candidate: {len(fit):,} fitting sales through June 2023", flush=True)
    member = fit_member("cat_abs_tuned", fit, model["groups"], threads, native=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(member, output, compress=3)


def retrospective(output, bundle, native_path):
    from research_notes import form_adjustment_study
    from src.inference import predict
    from src.models import form_adjustment

    nominees = nominate(output)
    settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
    model, history, _ = hybrid.load_bundle(bundle)
    if len(model["members"]) != 3 or model["extra"] or model["releases"] or model["freeze"]:
        raise ValueError("Replay requires the verified rolling three-model blend without external offsets.")
    native = joblib.load(native_path)
    later = hybrid.read_prepared(hybrid.FIT_END)
    profile = predict.store()["profile"]
    manifest = read_manifest(bundle / "manifest.json")
    form_model, _, _ = form_adjustment.load(bundle / "form", manifest["id"])
    complete = later[list(form_adjustment.MEASUREMENTS)].notna().all(axis=1)
    forms = later.loc[complete & later.nbhd.isin(profile.index)
                      & later.char_yrblt.le(later.sale_date.dt.year)
                      & later.char_rooms.ge(1) & later.char_beds.ge(0)
                      & later.char_beds.le(later.char_rooms)
                      & later.char_bldg_sf.gt(0) & later.char_land_sf.gt(0)]
    saved = pd.read_parquet(bundle / "predictions.parquet", columns=["sale_id", "prediction"]).set_index("sale_id")
    rows = []
    for scenario in ("registry_rolling", "registry_frozen", "basic_form_rolling"):
        policy = scenario.rsplit("_", 1)[1]
        if scenario == "basic_form_rolling":
            view = form_adjustment_study.project(forms, profile, history, model).assign(sale_price=forms.sale_price)
        else:
            replay = dict(model, freeze=hybrid.FIT_END if policy == "frozen" else None)
            view = hybrid.prepare_valuation(replay, history, later)
        offset = hybrid.hpi(view, model["releases"])
        prediction = forecasts(view, model["groups"], [*model["members"], native], offset)
        base = prediction[:, :3].mean(axis=1)
        if scenario == "registry_rolling":
            observed = view.sale_date.ge(hybrid.TEST_START)
            np.testing.assert_allclose(base[observed], view.loc[observed, "sale_id"].map(saved.prediction), rtol=1e-10)
        candidates = {"base": base, "encoded": prediction[:, 0], "native": prediction[:, 3],
                      "native_blend": prediction[:, 1:].mean(axis=1)}
        rule = settings[policy]
        if rule["strength"]:
            correction = joblib.load(output / f"correction_{policy}.joblib")
            candidates["correction"] = correct(base, correction.predict(correction_features(view, base)),
                                                rule["cutoff"], rule["strength"])
        else:
            candidates["correction"] = base
        if scenario == "basic_form_rolling":
            form_features = form_adjustment.features(view, form_model["domains"])
            form = np.maximum(np.exp(form_model["estimator"].predict(form_features)), 10_000)
            candidates = {
                name: form_adjustment.combine(pred, form, form_model["cutoff"], form_model["weight"])
                for name, pred in candidates.items()
            }
        reference = candidates["base"]
        for label, (start, end) in {"2024–25": (hybrid.TEST_START, hybrid.DRIFT_START),
                                    "partial_2026": (hybrid.DRIFT_START, "2027-01-01")}.items():
            mask = view.sale_date.between(start, end, inclusive="left")
            for name, predictions in candidates.items():
                paired = hybrid.paired_difference(view.loc[mask, "sale_date"],
                                                   np.abs(predictions[mask] - view.loc[mask, "sale_price"]),
                                                   np.abs(reference[mask] - view.loc[mask, "sale_price"]))
                rows.append(dict(scenario=scenario, period=label, model=name,
                                 **metrics(view.loc[mask], predictions[mask]),
                                 delta_MAE=paired["delta_MAE"], ci_low=paired["ci_low"], ci_high=paired["ci_high"]))
        print(f"Retrospective replay complete: {scenario}", flush=True)
    replay = pd.DataFrame(rows)
    replay.to_csv(output / "retrospective.csv", index=False)
    score = replay.set_index(["scenario", "period", "model"])
    decisions = {}
    for policy, nominee in nominees.items():
        guard = {"native_blend": better_native, "correction": acceptable}.get(nominee)
        scenarios = [f"registry_{policy}"] + (["basic_form_rolling"] if policy == "rolling" else [])
        approved = guard is not None and all(
            guard(score.loc[(scenario, label, nominee)], score.loc[(scenario, label, "base")])
            for scenario in scenarios for label in ("2024–25", "partial_2026")
        )
        decisions[policy] = nominee if approved else "base"
    (output / "decision.json").write_text(json.dumps({"nominees": nominees, "selected": decisions}, indent=2),
                                          encoding="utf-8")
    print(replay[["scenario", "period", "model", "MAE", "RMSE", "cheap_MedAPE", "cheap_over", "top1_MAE"]]
          .round(4).to_string(index=False), flush=True)
    print("Final selection:", decisions, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "hybrid-v1" / "final-study")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--sample", type=int, default=100_000)
    parser.add_argument("--bundle", type=Path, default=ARTIFACTS / "hybrid-v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, metavar="NATIVE_MEMBER")
    mode.add_argument("--fit-native", type=Path, metavar="OUTPUT_MEMBER")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        if args.fit_native:
            fit_full_native(args.bundle, args.fit_native, args.threads)
        elif args.replay:
            retrospective(args.out, args.bundle, args.replay)
        else:
            folds(args.out, args.threads, args.sample)
            evidence(args.out, args.threads)


if __name__ == "__main__":
    main()
