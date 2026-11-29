"""Matched rolling development, locked refit and retrospective replay of later sales."""
from __future__ import annotations

import argparse
import io
import json
import runpy
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from src.analysis.discrepancy import residual_bands
from src.config import INTERIM, METRICS, PROCESSED, REPORTS, ROOT, SEED, _file_stamp, publish_manifest, read_manifest
from src.evaluation.metrics import regression_metrics, smearing
from src.models import portable
from src.models.data import stratified_train_sample
from src.models.hybrid_history import COMP_COLUMNS, HISTORY_COLUMNS, LAG_DAYS, MarketHistory, hpi_offset, month_number
from src.models.zoo import make_pipeline

FOLDS = [("2022", "2022-01-01", "2023-01-01"), ("2023H1", "2023-01-01", "2023-07-01")]
FIT_END = "2023-07-01"
TEST_START = "2024-01-01"
DRIFT_START = "2026-01-01"
SNAPSHOT = "2026-11-25"
LAGS = (LAG_DAYS, 180, 270)
FEATURE_FILE = METRICS / "compact_features.csv"
PROTOCOL = REPORTS / "hybrid_protocol.md"
STUDY_FILE = METRICS / "hybrid_improvement" / "development_blends.csv"
PREPARED = PROCESSED / "model_table_val.parquet"
JOINED = INTERIM / "joined.parquet"
HPI_FILE = ROOT / "src/data/hpi_releases.py"
EXCLUDED = {
    "prox_num_foreclosure_in_half_mile_past_5_years",
    "prox_num_foreclosure_per_1000_pin_past_5_years",
    "prox_nearest_new_construction_km",
    "prox_nearest_vacant_land_km",
}
BASE = "LGBM_abs_full_rolling"
# random search on the 2022 fold only (reports/hybrid_improvement.md); the tree counts match the defaults
TUNED = {
    "cat_abs": {"l2_leaf_reg": 10, "border_count": 254},
    "xgb_sq": {"max_depth": 8, "min_child_weight": 1, "colsample_bytree": .5, "subsample": 1.0, "reg_lambda": 5.0},
}
JOBS = {
    **{f"LGBM_abs_{size}_{history}": (("lgbm_abs",), size, history, "")
       for history in ("frozen", "rolling") for size in ("100k", "200k", "full")},
    "LGBM_teammate": (("lgbm_sq",), "full", "rolling", ""),
    "XGB_teammate": (("xgb_sq",), "full", "rolling", ""),
    "Cat_teammate": (("cat_sq",), "full", "rolling", ""),
    "XGB_abs": (("xgb_abs",), "full", "rolling", ""),
    "Cat_abs": (("cat_abs",), "full", "rolling", ""),
    "LGBM_XGB_blend": (("lgbm_abs", "xgb_sq"), "full", "rolling", ""),
    "Cat_LGBM_XGB_blend": (("cat_abs_tuned", "lgbm_abs", "xgb_sq_tuned"), "full", "rolling", ""),
    "LGBM_abs_HPI": (("lgbm_abs",), "full", "rolling", "hpi"),
    "LGBM_abs_comp": (("lgbm_abs",), "full", "rolling", "comp"),
    "AreaMedian": ((), "full", "rolling", "area"),
    "RepeatArea": ((), "full", "rolling", "repeat"),
}


def feature_groups(extra=""):
    inventory = pd.read_csv(FEATURE_FILE)
    selected = inventory.loc[inventory.selected & inventory.stable]
    if len(selected) != 106 or {"macro", "census"} & set(selected.group):
        raise ValueError("The early-data-only compact inventory is required")
    if not EXCLUDED.issubset(selected.feature):
        raise ValueError("Hybrid exclusions must match the archived compact inventory")
    selected = selected.loc[~selected.feature.isin(EXCLUDED)]
    numeric = selected.loc[selected.type.eq("numeric"), "feature"].tolist()
    low = selected.loc[selected.type.eq("categorical") & ~selected.high_cardinality, "feature"].tolist()
    high = selected.loc[selected.type.eq("categorical") & selected.high_cardinality, "feature"].tolist()
    return numeric + (COMP_COLUMNS if extra == "comp" else []), low, high


def inputs(frame, features):
    num, low, high = features
    frame = frame.reindex(columns=num + low + high).copy()
    for name in num:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    for name in low + high:
        frame[name] = frame[name].astype("string").fillna("missing").astype(str)
    return frame


def selection_table(predictions):
    scores = []
    for name, p in predictions.groupby("candidate", sort=False):
        result = regression_metrics(np.log(p.sale_price.to_numpy()), np.log(p.prediction.to_numpy()))
        count = int(p.features.iloc[0])
        added = int(p.added_features.iloc[0]) if "added_features" in p else 0
        original = count - added
        scores.append(dict(candidate=name, features=count, original_features=original, added_features=added,
                           eligible=original >= 51, **result))
    return pd.DataFrame(scores).sort_values(["eligible", "MAE", "MedAPE", "original_features", "candidate"],
                                            ascending=[False, True, True, True, True]).reset_index(drop=True)


def paired_difference(dates, errors, reference_errors):
    errors = np.asarray(errors) - np.asarray(reference_errors)
    months = pd.to_datetime(pd.Series(dates)).dt.to_period("M").to_numpy()
    cluster = pd.DataFrame({"month": months, "delta": errors}).groupby("month").delta.agg(["sum", "count"])
    n = len(cluster)
    sample = np.random.default_rng(SEED).integers(0, n, size=(3000, n))
    draws = cluster["sum"].to_numpy()[sample].sum(axis=1) / cluster["count"].to_numpy()[sample].sum(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return {"delta_MAE": float(errors.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n": len(errors), "months": n}


def estimator(name, smoke, threads, gpu):
    if name.startswith("lgbm"):
        absolute = name == "lgbm_abs"
        return LGBMRegressor(objective="regression_l1" if absolute else "regression",
                             n_estimators=8 if smoke else (1600 if absolute else 1500),
                             num_leaves=127 if absolute else 63, min_child_samples=20 if absolute else 30,
                             random_state=SEED, n_jobs=threads, verbose=-1, learning_rate=.05,
                             subsample=.8, subsample_freq=1, colsample_bytree=.7, force_col_wise=True)
    tuned = name.endswith("_tuned")
    name = name.removesuffix("_tuned")
    if name.startswith("xgb"):
        model = XGBRegressor(objective="reg:absoluteerror" if name == "xgb_abs" else "reg:squarederror",
                             device="cuda" if gpu else "cpu", n_jobs=threads, tree_method="hist",
                             n_estimators=8 if smoke else 1200, learning_rate=.05, max_depth=6,
                             min_child_weight=5, random_state=SEED, subsample=.8, colsample_bytree=.7)
    else:
        model = CatBoostRegressor(loss_function="MAE" if name == "cat_abs" else "RMSE",
                                  task_type="GPU" if gpu else "CPU", thread_count=threads,
                                  iterations=8 if smoke else 1500, learning_rate=.08, depth=6,
                                  random_seed=SEED, verbose=False, allow_writing_files=False)
    return model.set_params(**TUNED[name]) if tuned else model


def hpi(frame, releases):
    return hpi_offset(frame.sale_date, releases) if releases else np.zeros(len(frame))


def history_baseline(model, frame):
    area = frame.nbhd_med_logp_12m.fillna(frame.town_med_logp_12m).fillna(model["prior"])
    if model["extra"] == "repeat":
        weight = .65 * np.exp(-frame.months_since_prev_sale.fillna(np.inf) / 84)
        area = area + weight * (frame.prev_logp.fillna(area) - area)
    return np.exp(area.to_numpy())


def predict_matrix(model, frame):
    """Dollar predictions from a matrix whose history has already been looked up."""
    if not model["members"]:
        return history_baseline(model, frame)
    x = inputs(frame, model["groups"])
    offset = hpi(frame, model["releases"])
    return np.mean([np.exp(pipe.predict(x) + offset) * smear for pipe, smear in model["members"]], axis=0)


def tree_contributions(estimator, z):
    """Exact TreeSHAP values for one row from the library's own routine; the last entry is the bias."""
    if isinstance(estimator, LGBMRegressor):
        return np.asarray(estimator.predict(z, pred_contrib=True))[0]
    if isinstance(estimator, XGBRegressor):
        from xgboost import DMatrix
        return estimator.get_booster().predict(DMatrix(z), pred_contribs=True)[0]
    from catboost import Pool
    return np.asarray(estimator.get_feature_importance(Pool(z), type="ShapValues"))[0]


def explain_matrix(model, frame):
    """Per-input log-price contributions for the first row, summing exactly to the served log price.

    Member SHAP values are averaged, which explains the mean of the members' log predictions. The
    gap to the log of the served dollar average is returned as a separate blend term.
    """
    x = inputs(frame.iloc[:1], model["groups"])
    offset = float(hpi(frame.iloc[:1], model["releases"])[0])
    original = sorted(sum(model["groups"], []), key=len, reverse=True)
    values, bases = [], []
    for pipe, smear in model["members"]:
        pre = pipe.named_steps["pre"]
        z = pd.DataFrame(pre.transform(x), columns=pre.get_feature_names_out())
        row = tree_contributions(pipe.named_steps["model"], z)
        values.append(row[:-1])
        bases.append(float(row[-1]) + np.log(smear) + offset)
    # one-hot and frequency columns are summed back onto the input they were built from
    source = [next((f for f in original if name == f or name.startswith(f + "_")), name) for name in z.columns]
    contributions = pd.Series(np.mean(values, axis=0), index=source).groupby(level=0, sort=False).sum()
    base = float(np.mean(bases))
    served = float(np.log(predict_matrix(model, frame.iloc[:1])[0]))
    return base, contributions, served - base - float(contributions.sum()), served


def attach_history(frame, history, freeze=None, comps=False):
    dates = pd.to_datetime(frame.sale_date)
    built = pd.to_numeric(frame.get("char_yrblt", np.nan), errors="coerce")
    frame = frame.assign(sale_month=dates.dt.month, time_index_months=month_number(dates) - 2014 * 12,
                         age_at_sale=dates.dt.year - built)
    derived = history.features(frame, freeze=freeze, comps=comps)
    return pd.concat([frame.drop(columns=derived.columns, errors="ignore"), derived], axis=1)


def prepare_valuation(model, history, frame):
    """Build the final model matrix from original inputs and shared history."""
    return attach_history(frame, history, model["freeze"], model["extra"] == "comp")


def predict_valuation(model, history, frame):
    """Predict dollars for raw feature rows with sale_date and optional PIN."""
    return predict_matrix(model, prepare_valuation(model, history, frame))


def load_bundle(folder):
    path = Path(folder)
    files = [path / name for name in ("model.joblib", "history.parquet", "interval.json")]
    manifest = read_manifest(path / "manifest.json", files)
    if manifest["version"] != 1 or manifest["smoke"]:
        raise ValueError("A full version-1 hybrid bundle is required")
    model, history, interval = files
    return (portable.load(model), MarketHistory(pd.read_parquet(history), manifest["snapshot"], manifest["lag_days"]),
            json.loads(interval.read_text(encoding="utf-8")))


def load_development():
    frame = read_prepared(end=FIT_END)
    warmup_cols = [x for x in HISTORY_COLUMNS if x != "is_multifamily"]
    warmup = pd.read_parquet(JOINED, columns=warmup_cols + ["class"],
                             filters=[("sale_date", "<", pd.Timestamp("2015-01-01"))])
    warmup["is_multifamily"] = warmup["class"].astype(str).isin(["211", "212"]).astype(int)
    warmup["char_bldg_sf"] = warmup.char_bldg_sf.where(warmup.char_bldg_sf.between(300, 20_000))
    valid_geo = warmup.lat.between(41.45, 42.20) & warmup.lon.between(-88.30, -87.50)
    warmup.loc[~valid_geo, ["lat", "lon"]] = np.nan
    historical = pd.concat([warmup[HISTORY_COLUMNS], frame[HISTORY_COLUMNS]], ignore_index=True)
    return frame, historical


def read_prepared(start="2015-01-01", end=None):
    groups = feature_groups()
    filters = [("sale_date", ">=", pd.Timestamp(start))]
    if end:
        filters.append(("sale_date", "<", pd.Timestamp(end)))
    selected = sorted(set(sum(groups, []) + HISTORY_COLUMNS + ["sale_id", "sale_year"]))
    frame = pd.read_parquet(PREPARED, columns=selected, filters=filters)
    if frame.sale_id.isna().any() or not frame.sale_id.is_unique or not frame.sale_price.gt(0).all():
        raise ValueError("Prepared sales must be unique and have positive prices")
    return frame.sort_values(["sale_date", "sale_id"]).reset_index(drop=True)


def fit_rows(frame, size, smoke):
    n = {"100k": 100_000, "200k": 200_000, "full": len(frame)}[size]
    if smoke:
        n = min(n, {"100k": 400, "200k": 700, "full": 1_000}[size])
        return frame.sample(n, random_state=SEED).sort_index()
    if len(frame) == n:
        return frame
    sample = stratified_train_sample(frame.assign(split="train"), n)
    return frame.loc[sample]


def score(frame, predictions, start):
    prediction_seconds = perf_counter() - start
    return dict(**regression_metrics(np.log(frame.sale_price.to_numpy()), np.log(predictions)),
                predict_ms_per_1k=prediction_seconds * 1e6 / len(frame))


def fit_member(learner, fitting, extra, args, releases):
    start = perf_counter()
    groups = feature_groups(extra)
    offset = hpi(fitting, releases)
    target = np.log(fitting.sale_price.to_numpy()) - offset
    x = inputs(fitting, groups)
    pipe = make_pipeline("full", False, estimator(learner, args.smoke, args.threads, args.gpu), groups)
    pipe.fit(x, target)
    if learner.startswith("xgb") and args.gpu:
        pipe.named_steps["model"].set_params(device="cpu")
    elapsed = perf_counter() - start
    smear = smearing(target - pipe.predict(x))
    return (pipe, smear), elapsed


def fit_model(name, fitting, spec, args, releases, freeze, memory):
    learners, size, mode, extra = spec
    release_table = releases if extra == "hpi" else ()
    model = {"candidate": name, "members": [], "groups": feature_groups(extra), "extra": extra, "freeze": freeze,
             "prior": float(np.median(np.log(fitting.sale_price))), "releases": release_table}
    elapsed = 0.0
    for learner in learners:
        key = (learner, size, mode, extra)
        if key not in memory:
            memory[key] = fit_member(learner, fitting, extra, args, release_table)
        member, seconds = memory[key]
        model["members"].append(member)
        elapsed += seconds
    count = len(sum(model["groups"], [])) if learners else (2 if extra == "area" else 4)
    start = perf_counter()
    fit_score = score(fitting, predict_matrix(model, fitting), start)
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    added = len(COMP_COLUMNS) if extra == "comp" else 0
    meta = {"fit_s": elapsed, "fit_rows": len(fitting), "features": count, "model_bytes": buffer.tell(),
            "original_features": count - added, "added_features": added,
            "size": size, "history": mode, "learner": "+".join(learners) or extra}
    return model, meta, fit_score


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def candidate_result(args, name, spec, fold, fitting, eval_views, releases, freeze, memory):
    _, size, mode, extra = spec
    fitting = fitting[(size, extra == "comp")]
    eval_frame = eval_views[(mode, extra == "comp", LAG_DAYS)]
    model, meta, fit_score = fit_model(name, fitting, spec, args, releases, freeze if mode == "frozen" else None,
                                       memory)
    start = perf_counter()
    dollars = predict_matrix(model, eval_frame)
    hold_score = score(eval_frame, dollars, start)
    sensitivity = {f"prediction_{lag}": predict_matrix(model, eval_views[(mode, extra == "comp", lag)])
                   for lag in LAGS[1:]}
    predictions = eval_frame[["sale_id", "sale_date", "sale_price"]].assign(
        candidate=name, fold=fold, features=meta["features"], added_features=meta["added_features"],
        prediction=dollars, **sensitivity)
    rows = [dict(candidate=name, fold=fold, period=p, **meta, **m)
            for p, m in [("fit", fit_score), ("holdout", hold_score)]]
    rows[1]["MAE_fit_gap"] = hold_score["MAE"] - fit_score["MAE"]
    print(f"{fold} {name} {len(fitting):,} fit: holdout MAE ${hold_score['MAE']:,.0f}, {meta['fit_s']:.1f}s",
          flush=True)
    return rows, predictions


def development(args, sources, releases):
    all_metrics, preds, history_times = [], [], {}
    for fold, start, end in FOLDS:
        checkpoints = {name: args.out / "checkpoints" / f"{fold}_{name}.joblib" for name in JOBS}
        frame = sources.loc[sources.sale_date.lt(end)]
        train = frame.loc[(frame.sale_date + pd.Timedelta(days=LAG_DAYS)).lt(start)]
        hold = frame.loc[frame.sale_date.ge(start)]
        if args.smoke:
            hold = hold.sample(750, random_state=SEED).sort_index()
        memory = {}
        if not all(path.exists() for path in checkpoints.values()):
            hsrc = args.history.loc[args.history.sale_date.lt(end)]
            t = perf_counter()
            histories = {lag: MarketHistory(hsrc, end, lag) for lag in LAGS}
            fit_all = {comps: attach_history(train if not args.smoke else fit_rows(train, "full", True),
                                             histories[LAG_DAYS], comps=comps) for comps in (False, True)}
            train_views = {(size, comps): fit_rows(fit_all[comps], size, args.smoke)
                           for size in ("100k", "200k", "full") for comps in (False, True)}
            eval_views = {(mode, comps, lag): attach_history(hold, histories[lag],
                                                              start if mode == "frozen" else None, comps)
                          for mode in ("frozen", "rolling") for comps in (False, True) for lag in LAGS}
            del histories
            history_times[fold] = perf_counter() - t
        for name, spec in JOBS.items():
            path = checkpoints[name]
            if path.exists():
                rows, predictions = joblib.load(path)
            else:
                rows, predictions = candidate_result(args, name, spec, fold, train_views, eval_views, releases,
                                                     start, memory)
                tmp = path.with_suffix(".tmp")
                joblib.dump((rows, predictions), tmp, compress=1)
                tmp.replace(path)
            all_metrics.extend(rows)
            preds.append(predictions)
    predictions = pd.concat(preds, ignore_index=True)
    pd.DataFrame(all_metrics).to_csv(args.out / "development.csv", index=False)
    leaderboard = selection_table(predictions)
    leaderboard.to_csv(args.out / "leaderboard.csv", index=False)
    winner = leaderboard.iloc[0].candidate
    p = predictions.loc[predictions.candidate.eq(winner)]
    sensitivity = []
    for fold, cohort in p.groupby("fold"):
        actual = cohort.sale_price.to_numpy()
        b = np.abs(cohort.prediction.to_numpy() - actual)
        for lag in LAGS[1:]:
            a = np.abs(cohort[f"prediction_{lag}"].to_numpy() - actual)
            sensitivity.append(dict(fold=fold, lag_days=lag, primary_lag_days=LAG_DAYS,
                                    primary_MAE=float(b.mean()), sensitivity_MAE=float(a.mean()),
                                    **paired_difference(cohort.sale_date, a, b)))
    pd.DataFrame(sensitivity).to_csv(args.out / "lag_sensitivity.csv", index=False)
    errors = np.abs(p.set_index("sale_id").prediction - p.set_index("sale_id").sale_price)
    rivals = []
    for candidate, rows in predictions.groupby("candidate"):
        baseline = np.abs(rows.prediction - rows.sale_price)
        rivals.append(dict(candidate=candidate, **paired_difference(rows.sale_date, errors.loc[rows.sale_id],
                                                                     baseline)))
    pd.DataFrame(rivals).to_csv(args.out / "development_paired.csv", index=False)
    selection = {"candidate": winner, "development_MAE": float(leaderboard.iloc[0].MAE),
                 "features": int(leaderboard.iloc[0].features),
                 "original_features": int(leaderboard.iloc[0].original_features),
                 "added_features": int(leaderboard.iloc[0].added_features),
                 "spec": list(JOBS[winner]), "smoke": args.smoke,
                 "history_and_matrix_s": history_times}
    lock = args.out / "selection.json"
    if lock.exists():
        saved = json.loads(lock.read_text(encoding="utf-8"))
        if saved["candidate"] != winner or saved["development_MAE"] != selection["development_MAE"]:
            raise ValueError("Development results disagree with the existing selection lock")
        selection = saved
    else:
        atomic_json(lock, selection)
    print(f"LOCKED {winner} with {selection['features']} features, MAE ${selection['development_MAE']:,.0f}",
          flush=True)
    return selection


def study_selection(name, smoke):
    """Selection taken from the blend study instead of a fresh development run."""
    study = pd.read_csv(STUDY_FILE)
    label = " + ".join(f"{m.removesuffix('_tuned')}:{'tuned' if m.endswith('_tuned') else 'base'}"
                       for m in sorted(JOBS[name][0]))
    rows = study.loc[study.candidate.eq(label) & study.fold.isin([f for f, _, _ in FOLDS])]
    if len(rows) != len(FOLDS):
        raise ValueError(f"{STUDY_FILE.name} has no development score for {name}")
    count = len(sum(feature_groups(JOBS[name][3]), []))
    return {"candidate": name, "development_MAE": float((rows.MAE * rows.n).sum() / rows.n.sum()),
            "features": count, "original_features": count, "added_features": 0,
            "spec": list(JOBS[name]), "smoke": smoke, "source": STUDY_FILE.relative_to(ROOT).as_posix()}


def compare_reference(predictions, name, path):
    reference = pd.read_parquet(path)
    if name == "v3" and "pred_LightGBM" in reference:
        reference = reference.assign(sale_price=np.exp(reference.y), prediction=np.exp(reference.pred_LightGBM),
                                     period=reference.split.replace({"drift": "drift_2026"}))
    match = predictions.merge(reference[["sale_id", "period", "sale_price", "prediction"]],
                              on=["sale_id", "period"], how="outer", suffixes=("", "_ref"),
                              indicator=True, validate="one_to_one")
    if args_mismatch(match):
        raise ValueError(f"Reference {name} has unmatched sale IDs, cohorts or sale prices")
    deltas = []
    for period, cohort in match.groupby("period"):
        actual = cohort.sale_price.to_numpy()
        ref = cohort.prediction_ref.to_numpy()
        pred = cohort.prediction.to_numpy()
        if not np.isfinite(ref).all() or (ref <= 0).any():
            raise ValueError(f"Reference {name} must contain finite positive dollar predictions")
        deltas.append(dict(reference=name, period=period, reference_MAE=float(np.abs(ref - actual).mean()),
                           hybrid_MAE=float(np.abs(pred - actual).mean()),
                           **paired_difference(cohort.sale_date, np.abs(pred - actual), np.abs(ref - actual))))
    return deltas


def args_mismatch(match):
    return not (match._merge.eq("both").all()
                and np.allclose(match.sale_price, match.sale_price_ref, rtol=0, atol=1e-5))


def calibration_interval(sale_prices, predictions, candidate, history_mode):
    """Calibrate log residuals from the same history policy used at evaluation."""
    predicted_log = np.log(predictions)
    edges, lower, upper = residual_bands(predicted_log, np.log(sale_prices) - predicted_log)
    return {"model": candidate, "history_mode": history_mode, "level": .90,
            "pred_log_edges": edges, "res_q05": lower, "res_q95": upper,
            "calibration_rows": len(predictions), "calibration_period": "July-December 2023"}


def final_fit(args, train, releases, selection):
    name = selection["candidate"]
    spec = JOBS[name]
    _, size, mode, extra = spec
    comps = extra == "comp"
    fit = train.loc[(train.sale_date + pd.Timedelta(days=LAG_DAYS)).lt(TEST_START)]
    fit = fit_rows(fit, size, args.smoke)
    later = read_prepared(FIT_END)
    market = pd.concat([args.history, later[HISTORY_COLUMNS]], ignore_index=True)
    history = MarketHistory(market, SNAPSHOT)
    freeze = FIT_END if mode == "frozen" else None
    fit = attach_history(fit, history, comps=comps)
    model, meta, fit_score = fit_model(name, fit, spec, args, releases, freeze, {})

    cal = later.loc[later.sale_date.lt(TEST_START)]
    if args.smoke:
        cal = cal.sample(800, random_state=SEED)
    start = perf_counter()
    pcal = predict_valuation(model, history, cal)
    eval_rows = [dict(period="fit", **meta, **fit_score),
                 dict(period="cal", **meta, **score(cal, pcal, start))]
    actual_cal = cal.sale_price.to_numpy()
    interval = calibration_interval(actual_cal, pcal, name, mode)
    replays = [(mode, model, history)]
    if freeze is None:
        embargo = MarketHistory(market.loc[~market.sale_date.between(FIT_END, TEST_START, inclusive="left")],
                                SNAPSHOT)
        replays.extend([("fixed_June_2023", dict(model, freeze=FIT_END), history),
                        ("embargo_2023H2", model, embargo)])
    intervals = {mode: interval}
    for label, predictor, replay_history in replays[1:]:
        predictions = predict_valuation(predictor, replay_history, cal)
        intervals[label] = calibration_interval(actual_cal, predictions, name, label)
    results, frozen_deltas = [], []
    for period, cohort in [("test", later.loc[later.sale_date.ge(TEST_START) & later.sale_date.lt(DRIFT_START)]),
                           ("drift_2026", later.loc[later.sale_date.ge(DRIFT_START)])]:
        if args.smoke:
            cohort = cohort.sample(800, random_state=SEED)
        for label, predictor, replay_history in replays:
            start = perf_counter()
            pred = predict_valuation(predictor, replay_history, cohort)
            metrics = score(cohort, pred, start)
            pred_log = np.log(pred)
            band = intervals[label]
            bucket = np.digitize(pred_log, band["pred_log_edges"])
            lower = np.exp(pred_log + np.asarray(band["res_q05"])[bucket])
            upper = np.exp(pred_log + np.asarray(band["res_q95"])[bucket])
            actual = cohort.sale_price.to_numpy()
            below, above = actual < lower, actual > upper
            eval_rows.append(dict(period=period, **dict(meta, history=label), **metrics,
                                  MAE_fit_gap=metrics["MAE"] - fit_score["MAE"],
                                  coverage=float((~(below | above)).mean()), lower_miss_rate=float(below.mean()),
                                  upper_miss_rate=float(above.mean()), median_width=float(np.median(upper - lower))))
            if label == mode:
                primary = pred
                results.append(cohort[["sale_id", "sale_date", "sale_price", "nbhd", "township_code",
                                       "class", "lat", "lon", "char_bldg_sf", "age_at_sale"]].assign(
                    period=period, prediction=pred, lower=lower, upper=upper,
                    flag=np.select([above, below], ["sold above model value", "sold below model value"],
                                   default="within expected range")))
            else:
                frozen_deltas.append(dict(period=period, reference=label, reference_MAE=metrics["MAE"],
                                          hybrid_MAE=float(np.abs(primary - actual).mean()),
                                          **paired_difference(cohort.sale_date, np.abs(primary - actual),
                                                             np.abs(pred - actual))))
    predictions = pd.concat(results, ignore_index=True)
    pairs = frozen_deltas
    for name, path in args.reference:
        pairs.extend(compare_reference(predictions, name, path))
    pd.DataFrame(pairs, columns=["period", "reference", "reference_MAE", "hybrid_MAE",
                                "delta_MAE", "ci_low", "ci_high", "n", "months"]
                 ).to_csv(args.out / "paired.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(args.out / "evaluation.csv", index=False)
    predictions.to_parquet(args.out / "predictions.parquet", index=False)
    joblib.dump(model, args.out / "model.joblib", compress=3)
    market.to_parquet(args.out / "history.parquet", index=False)
    atomic_json(args.out / "interval.json", interval)
    atomic_json(args.out / "interval_histories.json", intervals)
    atomic_json(args.out / "features.json", dict(zip(("numeric", "categorical", "high_cardinality"),
                                                  model["groups"])))
    return {"fit_rows": meta["fit_rows"], "calibration_rows": len(cal), "history_mode": mode}


def parse_reference(spec):
    name, sep, path = spec.partition("=")
    if not name or not path or not sep:
        raise argparse.ArgumentTypeError("Reference must be NAME=PATH")
    return name, Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reference", action="append", type=parse_reference, default=[])
    parser.add_argument("--inventory", action="store_true", help="Enumerate original features by candidate")
    parser.add_argument("--candidate", choices=list(JOBS),
                        help="Skip development and refit this candidate, scored in the blend study")
    args = parser.parse_args(argv)
    if args.inventory:
        print(json.dumps({name: sum(feature_groups(extra), []) for name, (models, _, _, extra) in JOBS.items()
                          if models}, indent=2))
        return
    if args.out is None or args.threads < 1:
        parser.error("--out and positive --threads are required")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        parser.error("Completed runs are immutable. Choose a different --out directory.")
    paths = [PREPARED, JOINED, FEATURE_FILE, PROCESSED / "feature_registry.csv", HPI_FILE,
             PROTOCOL, Path(__file__), Path(__file__).with_name("hybrid_history.py"),
             ROOT / "src/features/engineer.py", ROOT / "src/models/preprocessing.py",
             ROOT / "src/models/data.py", ROOT / "src/models/zoo.py", ROOT / "src/evaluation/metrics.py",
             ROOT / "src/analysis/discrepancy.py", ROOT / "configs/config.yaml"]
    provenance = {"version": 1, "snapshot": SNAPSHOT, "lag_days": LAG_DAYS, "smoke": args.smoke,
                  "gpu": args.gpu, "threads": args.threads, "python": sys.version,
                  "packages": {name: version(name) for name in ("pandas", "numpy", "scipy", "scikit-learn",
                                                                "lightgbm", "xgboost", "catboost", "pyarrow",
                                                                "joblib")},
                  "inputs": {path.relative_to(ROOT).as_posix(): _file_stamp(path) for path in paths},
                  "references": {name: _file_stamp(path) for name, path in args.reference},
                  "candidate_override": args.candidate}
    if args.candidate:
        paths.append(STUDY_FILE)
        provenance["inputs"][STUDY_FILE.relative_to(ROOT).as_posix()] = _file_stamp(STUDY_FILE)
    identity = args.out / "run.json"
    if identity.exists() and json.loads(identity.read_text(encoding="utf-8")) != provenance:
        parser.error("Existing checkpoints have different inputs, code or options. Choose another --out directory.")
    elif not identity.exists():
        if any(args.out.iterdir()):
            parser.error("New output directory must be empty")
        atomic_json(identity, provenance)
    (args.out / "checkpoints").mkdir(exist_ok=True)
    releases = runpy.run_path(str(HPI_FILE))["RELEASES"]
    with threadpool_limits(limits=args.threads):
        frame, args.history = load_development()
        selection = study_selection(args.candidate, args.smoke) if args.candidate else development(args, frame,
                                                                                                  releases)
        final = final_fit(args, frame, releases, selection)
        files = [path for path in sorted(args.out.iterdir()) if path.is_file()]
        publish_manifest(args.out / "manifest.json", files, **provenance, **final,
                         candidate=selection["candidate"], feature_count=selection["features"],
                         original_feature_count=selection["original_features"],
                         added_feature_count=selection["added_features"])


if __name__ == "__main__":
    main()
