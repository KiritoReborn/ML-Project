"""Select and train the compact valuation model on prepared Cook County data.

Run with python -m src.models.compact.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance

from src.analysis.discrepancy import residual_bands
from src.config import INTERIM, METRICS, MODELS, PREDICTIONS, PROCESSED, QUICK, SEED, _file_stamp, publish_manifest
from src.evaluation.metrics import regression_metrics, smearing
from src.features.engineer import market_features
from src.models.baselines import NeighbourhoodMedianBaseline
from src.models.benchmark import PRED_COLS
from src.models.data import feature_lists, prepare, registry, split_of, stratified_train_sample, training_sample_size
from src.models.zoo import make_pipeline

MODEL_NAME = "CompactLightGBM"
MANIFEST = MODELS / "compact_run.json"
MODEL_FILE = MODELS / f"{MODEL_NAME}.joblib"
INTERVAL_FILE = MODELS / "compact_interval.json"
FEATURE_FILE = METRICS / "compact_features.csv"
RANKING_FILE = METRICS / "compact_ranking.csv"
DEVELOPMENT_FILE = METRICS / "compact_development.csv"
COMPARISON_FILE = METRICS / "compact_comparison.csv"
COVERAGE_FILE = METRICS / "compact_interval_coverage.csv"
FLAGS_FILE = PREDICTIONS / "compact_discrepancy_flags.parquet"
SELECTION_FILE = METRICS / "compact_selection.json"
ARCHIVE = METRICS / "compact_50"
REFERENCE_COUNT = 50
SIZE_GRID = (51, 60, 75, 90)
REFERENCE_NAME = "Top50Reference"
FULL_NAME = "FullLightGBM"
BASELINE_NAME = "NbhdMedian"
BASELINE_COLS = ["nbhd_med_logp_12m", "town_med_logp_12m"]
HISTORY_INPUTS = ["sale_id", "sale_date", "sale_price", "pin", "time_index_months", "char_bldg_sf",
                  "nbhd", "township_code"]
RANK_YEARS = (2020, 2021)
TUNING_YEAR = 2022

# The app can supply other building fields directly or from the neighbourhood profile.
UNAVAILABLE = {"char_frpl", "char_ncu", "n_cards", "pin_is_multiland"}
# Retain one representation of each axis among these near-equivalent transforms.
REDUNDANT = {"age_sq", "log_bldg_sf", "log_land_sf", "sale_year", "sale_quarter",
             "month_sin", "month_cos"}


def rank_features(scores, candidates, count):
    ranking = scores.loc[candidates].copy()
    ranking["positive_folds"] = ranking.gt(0).sum(axis=1)
    ranking["mean_delta_log_mae"] = scores.loc[candidates].mean(axis=1)
    ranking = ranking.rename_axis("feature").reset_index().sort_values(
        ["positive_folds", "mean_delta_log_mae", "feature"], ascending=[False, False, True]
    ).set_index("feature")
    eligible = ranking[ranking["mean_delta_log_mae"] > 0]
    if len(eligible) < count:
        raise ValueError(f"Only {len(eligible)} predictors have positive mean held-out importance. Need {count}.")
    ranking["selected"] = ranking.index.isin(eligible.head(count).index)
    return ranking


def subset(feats, cols):
    accepted = set(cols)
    return tuple([col for col in group if col in accepted] for group in feats)


def prepared(which, full_cols, filters=None):
    columns = sorted(set(full_cols + HISTORY_INPUTS + PRED_COLS) - {"split", "y"})
    frame = pd.read_parquet(PROCESSED / f"model_table_{which}.parquet", columns=columns, filters=filters)
    frame["split"] = split_of(frame["sale_date"])
    return prepare(frame)


def chronological_fold(development, year, history_cols, n_train):
    """Reuse point-in-time training features. Rebuild held-out history at this fold's cutoff."""
    retained = development[development.sale_year <= year]
    train = retained[retained.sale_year < year]
    train = train.loc[stratified_train_sample(train, n_train)]
    cutoff = f"{year - 1}-12-31"
    history = retained[HISTORY_INPUTS].astype({"time_index_months": int})
    replay = market_features(history, cutoff).set_index("sale_id")
    hold = retained[retained.sale_year == year].copy()
    hold[history_cols] = replay.loc[hold.sale_id, history_cols].to_numpy()
    return train, hold


def booster(params, feats):
    estimator = LGBMRegressor(random_state=SEED, n_jobs=6, verbose=-1, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, learning_rate=0.05,
                              force_col_wise=True, **params)
    return make_pipeline("full", False, estimator, feats)


def configurations(quick):
    return {
        "medium": dict(n_estimators=100 if quick else 350, num_leaves=63, min_child_samples=40,
                       objective="regression_l1"),
        "large": dict(n_estimators=180 if quick else 800, num_leaves=127, min_child_samples=20,
                      objective="regression_l1"),
        "long": dict(n_estimators=360 if quick else 1600, num_leaves=127, min_child_samples=20,
                     objective="regression_l1"),
        "squared": dict(n_estimators=180 if quick else 800, num_leaves=127, min_child_samples=20,
                        objective="regression"),
    }


def fit_and_score(pipeline, cols, train, cohorts):
    start = time.perf_counter()
    pipeline.fit(train[cols], train.y.to_numpy())
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    fitted = pipeline.predict(train[cols])
    train_predict_s = time.perf_counter() - start
    smear = 1.0 if isinstance(pipeline, NeighbourhoodMedianBaseline) else smearing(train.y.to_numpy() - fitted)
    scores = [{"split": "train_insample", **regression_metrics(train.y.to_numpy(), fitted, smear),
               "predict_ms_per_1k": train_predict_s * 1e6 / len(train)}]
    predictions = {}
    for split, cohort in cohorts.items():
        if cohort.empty:
            continue
        start = time.perf_counter()
        raw = pipeline.predict(cohort[cols])
        predict_s = time.perf_counter() - start
        scores.append({"split": split, **regression_metrics(cohort.y.to_numpy(), raw, smear),
                       "predict_ms_per_1k": predict_s * 1e6 / len(cohort)})
        predictions[split] = raw + np.log(smear)
    return [dict(row, fit_s=fit_s, smear=smear, fit_rows=len(train)) for row in scores], predictions, smear


def calibrate_and_flag(cohorts, predictions):
    cal = cohorts["cal"]
    pred = predictions["cal"]
    edges, lo, hi = residual_bands(pred, cal.y.to_numpy() - pred)
    interval = {"model": MODEL_NAME, "level": 0.90, "pred_log_edges": edges,
                "res_q05": lo, "res_q95": hi, "calibration_rows": len(cal),
                "calibration_period": "July–December 2023"}
    rows = []
    for split in ("test", "drift_2026"):
        if split not in predictions:
            continue
        part = cohorts[split][PRED_COLS].copy().assign(split=split)
        pred = predictions[split]
        d = np.digitize(pred, edges)
        low, high = pred + np.array(lo)[d], pred + np.array(hi)[d]
        part["upper_miss"] = part.y > high
        part["lower_miss"] = part.y < low
        part["covered"] = ~(part.upper_miss | part.lower_miss)
        part["width_usd"] = np.exp(high) - np.exp(low)
        part["relative_width"] = part.width_usd / np.exp(pred)
        part["overall"] = "all"
        part["predicted_price_bucket"] = d + 1
        part["property_type"] = np.where(part.is_multifamily == 1, "multi-family", "single-family")
        for by in ("overall", "sale_year", "township_code", "property_type", "predicted_price_bucket"):
            rows.append(part.groupby(["split", by]).agg(
                coverage=("covered", "mean"), n=("y", "size"), upper_miss_rate=("upper_miss", "mean"),
                lower_miss_rate=("lower_miss", "mean"), median_width_usd=("width_usd", "median"),
                median_relative_width=("relative_width", "median")
            ).reset_index().rename(columns={by: "group"}).assign(by=by))
        if split == "test":
            part["actual_usd"], part["pred_usd"] = np.exp(part.y).round(-2), np.exp(pred).round(-2)
            part["gap_pct"] = (part.actual_usd / part.pred_usd - 1).round(3)
            part["flag"] = np.select(
                [part.upper_miss, part.lower_miss], ["sold above model value", "sold below model value"],
                "within expected range")
            keep = ["sale_id", "sale_date", "township_code", "nbhd", "class", "lat", "lon", "char_bldg_sf",
                    "age_at_sale", "flag_distressed", "actual_usd", "pred_usd", "gap_pct", "flag"]
            part[keep].to_parquet(FLAGS_FILE, index=False)
    pd.concat(rows, ignore_index=True).to_csv(COVERAGE_FILE, index=False)
    INTERVAL_FILE.write_text(json.dumps(interval, indent=2), encoding="utf-8")


def screen_rank(development, full, candidates, history_cols, n_train, quick):
    provenance_file = ARCHIVE / "ranking_provenance.json"
    archived_ranking = ARCHIVE / RANKING_FILE.name
    if provenance_file.exists():
        provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
        if (provenance["quick"] == quick and provenance["seed"] == SEED
                and provenance["prepared_validation_sha256"] == _file_stamp(PROCESSED / "model_table_val.parquet")
                and provenance["feature_registry_sha256"] == _file_stamp(PROCESSED / "feature_registry.csv")
                and archived_ranking.exists() and provenance["ranking_sha256"] == _file_stamp(archived_ranking)):
            ranking = pd.read_csv(archived_ranking, index_col="feature")
            if set(ranking.index) == set(candidates):
                print("Verified and reused the 2020–21 screening ranking", flush=True)
                return ranking, provenance
    importance = {}
    for year in RANK_YEARS:
        print(f"Ranking on held-out {year} after fitting through {year - 1}", flush=True)
        train, hold = chronological_fold(development, year, history_cols, n_train)
        hold = hold.sample(n=min(len(hold), 1500 if quick else 4000), random_state=SEED)
        screen = booster(configurations(quick)["medium"], subset(full, candidates))
        screen.fit(train[candidates], train.y.to_numpy())
        with warnings.catch_warnings():
            # Every permutation transforms the same early-fold empty columns.
            warnings.filterwarnings("ignore", message="Skipping features without any observed values:")
            result = permutation_importance(screen, hold[candidates], hold.y.to_numpy(), n_repeats=2,
                                            scoring="neg_mean_absolute_error", random_state=SEED)
        importance[f"delta_log_mae_{year}"] = pd.Series(result.importances_mean, index=candidates)
    return rank_features(pd.DataFrame(importance), candidates, REFERENCE_COUNT), {"source": "recomputed"}


def stable_features(ranking, development, n_train):
    for year in (2020, 2021):
        earlier = development[development.sale_year <= year]
        fit = earlier.loc[stratified_train_sample(earlier, n_train)]
        for feature in ranking.index:
            observed = fit[feature].dropna()
            observed = observed[observed.ne("missing")] if not pd.api.types.is_numeric_dtype(observed) else observed
            ranking.loc[feature, f"observed_share_through_{year}"] = len(observed) / len(fit)
            ranking.loc[feature, f"distinct_through_{year}"] = observed.nunique()
    shares = ranking.filter(like="observed_share_").ge(.05).all(axis=1)
    varying = ranking.filter(like="distinct_through_").ge(2).all(axis=1)
    return shares & varying


def development_order(scores):
    eligible = scores[scores["eligible"] & scores["split"].isin(["tune_2022", "val"])].copy()
    eligible["total_absolute_error"] = eligible["MAE"] * eligible["n"]
    eligible["weighted_medape"] = eligible["MedAPE"] * eligible["n"]
    summary = eligible.groupby(["candidate", "configuration", "n_features"], as_index=False).agg(
        sales=("n", "sum"), folds=("split", "nunique"),
        total_absolute_error=("total_absolute_error", "sum"), weighted_medape=("weighted_medape", "sum"))
    if summary.empty or not summary.folds.eq(2).all():
        raise ValueError("Candidate selection requires both chronological holdouts.")
    return summary.assign(pooled_MAE=summary.total_absolute_error / summary.sales,
                          mean_fold_MedAPE=summary.weighted_medape / summary.sales).sort_values(
        ["pooled_MAE", "mean_fold_MedAPE", "n_features", "candidate", "configuration"], ignore_index=True)


def compare_on_development(jobs, variants, params, folds):
    def score(job):
        name, config, split = job
        feats, cols, eligible = variants[name]
        train, hold = folds[split]
        options = params[config]
        pipeline = booster(options, feats) if feats else NeighbourhoodMedianBaseline()
        scores, _, _ = fit_and_score(pipeline, cols, train, {split: hold})
        print(f"{name:18s} {config:8s} train MAE {scores[0]['MAE']:,.0f} | {split} MAE {scores[-1]['MAE']:,.0f}",
              flush=True)
        return [dict(row, model=name, candidate=name, development_fold=split, configuration=config,
                     eligible=eligible, n_features=len(cols), params=json.dumps(options)) for row in scores]

    with ThreadPoolExecutor(max_workers=2) as workers:
        return [row for result in workers.map(score, jobs) for row in result]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", default=QUICK)
    quick = parser.parse_args(argv).quick
    n_train = training_sample_size(quick)
    full = feature_lists()
    full_cols = sum(full, [])
    reg = registry().set_index("feature")
    history_cols = reg.index[reg.group == "market_history"].tolist()
    candidates = [col for col in full_cols if col not in UNAVAILABLE | REDUNDANT and reg.at[col, "group"] != "macro"]
    params = configurations(quick) | {"reference": {}}
    development = prepared("val", full_cols, filters=[("sale_date", "<", pd.Timestamp("2023-07-01"))])
    ranking, provenance = screen_rank(development, full, candidates, history_cols, n_train, quick)
    ranking = ranking.join(reg[["group", "type", "high_cardinality", "missing_pct"]]
                           .drop(columns=ranking.columns.intersection(reg.columns)))
    reference = pd.read_csv(ARCHIVE / FEATURE_FILE.name)["feature"].tolist()
    if len(set(reference)) != REFERENCE_COUNT or not set(reference).issubset(candidates):
        raise ValueError("The historical top-50 reference is incompatible with this registry.")
    ranking["stable"] = stable_features(ranking, development, n_train)
    stable = ranking.index[ranking.stable].tolist()
    if len(stable) < max(SIZE_GRID):
        raise ValueError(f"Found {len(stable)} stable predictors, fewer than the {max(SIZE_GRID)}-input candidate.")
    sizes = {f"Top{count}": stable[:count] for count in SIZE_GRID}
    stable_positive = ranking.index[ranking.stable & ranking.mean_delta_log_mae.gt(0)].tolist()
    for name, cols in (("StablePositive", stable_positive), ("AllStable", stable)):
        if cols not in sizes.values() and len(cols) > REFERENCE_COUNT:
            sizes[name] = cols
    variants = {name: (subset(full, cols), cols, True) for name, cols in sizes.items()}
    serveable = ranking.index.tolist()
    variants.update({
        "AllServeable": (subset(full, serveable), serveable, serveable == stable and "AllStable" not in sizes),
        REFERENCE_NAME: (subset(full, reference), reference, False),
        FULL_NAME: (full, full_cols, False),
        BASELINE_NAME: (None, BASELINE_COLS, False),
    })
    folds = {
        "tune_2022": chronological_fold(development, TUNING_YEAR, history_cols, n_train),
        "val": (development.loc[stratified_train_sample(development, n_train)],
                development[development.split == "val"]),
    }
    print(f"Comparing {len(variants)} feature sets on both folds with {len(stable)} stable predictors", flush=True)
    first_pass = [(name, "reference" if name == BASELINE_NAME else "large", split)
                  for name in variants for split in folds]
    tuning_rows = compare_on_development(first_pass, variants, params, folds)
    shortlist = development_order(pd.DataFrame(tuning_rows)).candidate.head(2)
    extra = [(name, config, split) for name in shortlist for config in ("long", "squared") for split in folds]
    tuning_rows.extend(compare_on_development(extra, variants, params, folds))
    order = development_order(pd.DataFrame(tuning_rows))
    winner = order.iloc[0]
    selected_feats, selected, _ = variants[winner.candidate]
    ranking["selected"] = ranking.index.isin(selected)
    rows = []
    final_choices = {
        **{name: (name, "reference" if name == BASELINE_NAME else "large", *variants[name][:2])
           for name in (REFERENCE_NAME, FULL_NAME, BASELINE_NAME)},
        MODEL_NAME: (winner.candidate, winner.configuration, selected_feats, selected),
    }
    for name, (candidate, config, _, _) in final_choices.items():
        val_row = next(row for row in tuning_rows if row["candidate"] == candidate
                       and row["configuration"] == config and row["split"] == "val")
        rows.append(dict(val_row, model=name))
    selection = {"winner": winner.candidate, "configuration": winner.configuration, "pooled_MAE": winner.pooled_MAE,
                 "n_features": len(selected), "screening": provenance, "seed": SEED, "quick": quick,
                 "eligible_order": order.to_dict("records")}
    pending_selection = SELECTION_FILE.with_stem("compact_selection_pending")
    pending_selection.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    pd.DataFrame(tuning_rows).to_csv(DEVELOPMENT_FILE.with_stem("compact_development_pending"), index=False)
    print(f"Locked {winner.candidate}/{winner.configuration} before loading the final table", flush=True)
    del development, folds

    print("Refitting through June 2023, then scoring calibration, test and drift", flush=True)
    final = prepared("test", full_cols)
    idx = stratified_train_sample(final, n_train).union(final.index[final.split == "val"])
    train = final.loc[idx]
    cohorts = {"cal": final[final.split == "cal"], "test": final[final.split == "test"],
               "drift_2026": final[final.split == "drift"]}
    for name, (candidate, config, feats, cols) in final_choices.items():
        options = params[config]
        pipeline = booster(options, feats) if feats else NeighbourhoodMedianBaseline()
        scores, predictions, smear = fit_and_score(pipeline, cols, train, cohorts)
        rows.extend(dict(row, model=name, candidate=candidate, configuration=config, n_features=len(cols),
                         params=json.dumps(options)) for row in scores)
        mae = next(row["MAE"] for row in scores if row["split"] == "test")
        print(f"{name:18s} test MAE {mae:,.0f}", flush=True)
        if name == MODEL_NAME:
            MANIFEST.unlink(missing_ok=True)
            joblib.dump({"pipeline": pipeline, "smear": smear, "features": cols, "params": options},
                        MODEL_FILE, compress=3)
            calibrate_and_flag(cohorts, predictions)
    ranking.to_csv(RANKING_FILE)
    ranking.loc[selected].to_csv(FEATURE_FILE)
    pending_selection.replace(SELECTION_FILE)
    DEVELOPMENT_FILE.with_stem("compact_development_pending").replace(DEVELOPMENT_FILE)
    pd.DataFrame(rows).to_csv(COMPARISON_FILE, index=False)
    publish_manifest(MANIFEST, [MODEL_FILE, INTERVAL_FILE, FEATURE_FILE, RANKING_FILE,
                               DEVELOPMENT_FILE, SELECTION_FILE, COMPARISON_FILE, COVERAGE_FILE, FLAGS_FILE,
                               PROCESSED / "model_table_val.parquet", PROCESSED / "model_table_test.parquet",
                               PROCESSED / "feature_registry.csv", INTERIM / "joined.parquet"],
                     production=MODEL_NAME, quick=quick, fit_rows=len(train), calibration_rows=len(cohorts["cal"]),
                     n_features=len(selected), candidate=winner.candidate, configuration=winner.configuration,
                     development_MAE=winner.pooled_MAE, params=params[winner.configuration])


if __name__ == "__main__":
    main()
