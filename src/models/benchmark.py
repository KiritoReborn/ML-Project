"""Train and evaluate every model on the same splits.

    tune  : fit on train (2015-22), score on Jan-Jun 2023, keep best params per model
    impute: median vs iterative imputation vs LightGBM native NaN handling
    pca   : PCA fitted on train, with vs without comparison
    final : refit on sampled train plus Jan-Jun 2023, score on calibration/test/drift, save models

    python -m src.models.benchmark [--quick] [--stages tune,impute,pca,final]
"""
from __future__ import annotations

import argparse
import io
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import (INTERIM, METRICS, MODELS, PREDICTIONS, PROCESSED, QUICK, RUN_MANIFEST, SEED,
                        TUNING_MANIFEST, publish_manifest, read_manifest)
from src.evaluation.metrics import regression_metrics, smearing
from src.models.baselines import MEDIAN_BASELINES
from src.models.data import TRAIN_SAMPLE, feature_lists, load
from src.models.preprocessing import preprocessor
from src.models.zoo import BASELINES, build, zoo

PRED_COLS = ["sale_id", "sale_date", "sale_year", "split", "y", "township_code", "nbhd", "class",
             "is_multifamily", "flag_distressed", "flag_extreme_low", "flag_extreme_high",
             "char_bldg_sf", "age_at_sale", "dist_loop_km", "lat", "lon"]
PCA_MODELS = ["Ridge", "DecisionTree", "RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
TUNING_FILES = [METRICS / "best_params.json", METRICS / "benchmark_val.csv"]
CAL_PREDICTIONS = PREDICTIONS / "predictions_calibration.parquet"
TEST_PREDICTIONS = PREDICTIONS / "predictions_test.parquet"


def validation_winner(best, candidates=None):
    if candidates is None:
        candidates = [name for name in best if name not in BASELINES]
    return min((name for name in candidates if name in best), key=lambda name: (best[name]["MAE"], name))


def model_size_mb(obj) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.tell() / 1e6


def fit_eval(pipe, Xtr, ytr, Xev, yev):
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    smear = 1.0 if isinstance(pipe, MEDIAN_BASELINES) else smearing(ytr - pipe.predict(Xtr))
    t0 = time.perf_counter()
    p = pipe.predict(Xev)
    t_pred = time.perf_counter() - t0
    m = regression_metrics(yev, p, smear)
    m.update(fit_s=t_fit, predict_ms_per_1k=1e6 * t_pred / len(Xev), smear=smear)
    return m, p


def train_val(quick: bool):
    df = load("val", n_train=20_000 if quick else TRAIN_SAMPLE)
    feats = feature_lists()
    cols = sum(feats, [])
    return df[df["split"] == "train"], df[df["split"] == "val"], feats, cols


def stage_tune(quick: bool) -> dict:
    TUNING_MANIFEST.unlink(missing_ok=True)
    RUN_MANIFEST.unlink(missing_ok=True)
    tr, va, feats, cols = train_val(quick)
    print(f"train {len(tr):,}  val {len(va):,}  features {len(cols)}")
    rows, best = [], {}
    for name, (_, _, _, grid) in zoo(quick).items():
        for params in grid:
            pipe = build(name, params, feats, quick)
            m, _ = fit_eval(pipe, tr[cols], tr["y"].to_numpy(), va[cols], va["y"].to_numpy())
            rows.append({"model": name, "params": json.dumps(params), **m})
            print(f"{name:22s} {json.dumps(params):70s} val MAE={m['MAE']:>10,.0f} "
                  f"MedAPE={m['MedAPE']:.3f} R2={m['R2']:.3f} ({m['fit_s']:.0f}s)")
            if name not in best or m["MAE"] < best[name]["MAE"]:
                best[name] = {"params": params, "MAE": m["MAE"]}
        pd.DataFrame(rows).to_csv(METRICS / "benchmark_val.csv", index=False)
    (METRICS / "best_params.json").write_text(json.dumps(best, indent=2))
    publish_manifest(TUNING_MANIFEST, [*TUNING_FILES, PROCESSED / "model_table_val.parquet",
                                     PROCESSED / "feature_registry.csv", INTERIM / "joined.parquet"],
                     quick=quick)
    return best


def stage_imputation(quick: bool) -> None:
    tr, va, feats, cols = train_val(quick)
    lgbm = lambda: LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,  # noqa: E731
                                 verbose=-1, random_state=SEED)
    runs = [(imp, name, est, scale)
            for imp in ["median", "iterative"]
            for name, est, scale in [("Ridge", Ridge(alpha=10), True), ("LightGBM", lgbm(), False)]]
    runs.append(("none (native NaN)", "LightGBM", lgbm(), False))
    rows = []
    for imp, name, est, scale in runs:
        pre = preprocessor(*feats, imputer="none" if imp.startswith("none") else imp, scale=scale)
        m, _ = fit_eval(Pipeline([("pre", pre), ("model", est)]),
                        tr[cols], tr["y"].to_numpy(), va[cols], va["y"].to_numpy())
        rows.append({"imputer": imp, "model": name, **m})
        print(f"imputer={imp:18s} {name:10s} val MAE {m['MAE']:,.0f}")
    pd.DataFrame(rows).to_csv(METRICS / "imputation_comparison.csv", index=False)


def stage_pca(quick: bool, best: dict) -> None:
    """PCA fitted on training rows only."""
    tr, va, feats, cols = train_val(quick)
    Z = preprocessor(*feats, scale=True).fit_transform(tr[cols])
    pca = PCA(random_state=SEED).fit(Z)
    ev = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                       "explained_variance_ratio": pca.explained_variance_ratio_,
                       "cumulative": np.cumsum(pca.explained_variance_ratio_)})
    ev.to_csv(METRICS / "pca_variance.csv", index=False)
    n90, n95, n99 = (int(np.searchsorted(ev["cumulative"], t) + 1) for t in (0.90, 0.95, 0.99))
    print(f"PCA: {Z.shape[1]} inputs; components for 90/95/99% variance: {n90}/{n95}/{n99}")
    rows = []
    for name in PCA_MODELS:
        for pca_var in [None, 0.95]:
            pipe = build(name, best[name]["params"], feats, quick, pca=pca_var)
            m, _ = fit_eval(pipe, tr[cols], tr["y"].to_numpy(), va[cols], va["y"].to_numpy())
            ncomp = pipe.named_steps["pca"].n_components_ if pca_var else Z.shape[1]
            rows.append({"model": name, "pca": "PCA(95%)" if pca_var else "none", "n_inputs": ncomp, **m})
            print(f"{name:22s} pca={pca_var} -> val MAE {m['MAE']:,.0f}")
    pd.DataFrame(rows).to_csv(METRICS / "pca_comparison.csv", index=False)


def stage_final(quick: bool, best: dict) -> None:
    RUN_MANIFEST.unlink(missing_ok=True)
    df = load("test", n_train=20_000 if quick else TRAIN_SAMPLE)
    feats = feature_lists()
    cols = sum(feats, [])
    fit_rows = df[df["split"].isin(["train", "val"])]
    cal = df[df["split"] == "cal"]
    ev, dr = df[df["split"] == "test"], df[df["split"] == "drift"]
    prod = validation_winner(best)
    if cal.empty:
        raise ValueError("No July–December 2023 sales available for interval calibration.")
    preds = df.loc[df["split"].isin(["test", "drift"]), PRED_COLS].copy()
    rows, eff = [], []
    names = list(zoo(quick))
    for name in names:
        params = best[name]["params"]
        pipe = build(name, params, feats, quick)
        m, p = fit_eval(pipe, fit_rows[cols], fit_rows["y"].to_numpy(), ev[cols], ev["y"].to_numpy())
        rows.append({"model": name, "split": "test", "params": json.dumps(params), "fit_rows": len(fit_rows), **m})
        preds.loc[preds["split"] == "test", f"pred_{name}"] = p + np.log(m["smear"])
        if name == prod:
            cal.assign(pred=pipe.predict(cal[cols]) + np.log(m["smear"]))[
                ["sale_id", "sale_date", "y", "pred"]].to_parquet(CAL_PREDICTIONS, index=False)
        if len(dr):
            pdrift = pipe.predict(dr[cols])
            rows.append({"model": name, "split": "drift_2026",
                         **regression_metrics(dr["y"].to_numpy(), pdrift, m["smear"])})
            preds.loc[preds["split"] == "drift", f"pred_{name}"] = pdrift + np.log(m["smear"])
        # in-sample error, to compare against later periods
        rows.append({"model": name, "split": "train_insample",
                     **regression_metrics(fit_rows["y"].to_numpy(), pipe.predict(fit_rows[cols]), m["smear"])})
        size = model_size_mb(pipe)
        eff.append({"model": name, "fit_s": m["fit_s"], "predict_ms_per_1k": m["predict_ms_per_1k"],
                    "size_mb": size, "test_MAE": m["MAE"], "test_MedAPE": m["MedAPE"]})
        joblib.dump({"pipeline": pipe, "smear": m["smear"], "features": cols, "params": params},
                    MODELS / f"{name}.joblib", compress=3)
        print(f"FINAL {name:22s} test MAE={m['MAE']:>10,.0f} MedAPE={m['MedAPE']:.3f} "
              f"R2={m['R2']:.3f} size={size:.1f}MB")
    pd.DataFrame(rows).to_csv(METRICS / "benchmark_test.csv", index=False)
    pd.DataFrame(eff).to_csv(METRICS / "efficiency.csv", index=False)
    preds.to_parquet(TEST_PREDICTIONS, index=False)
    publish_manifest(RUN_MANIFEST, [
        TUNING_MANIFEST, *TUNING_FILES, INTERIM / "joined.parquet", PROCESSED / "feature_registry.csv",
        PROCESSED / "model_table_val.parquet", PROCESSED / "model_table_test.parquet",
        METRICS / "benchmark_test.csv", METRICS / "efficiency.csv", TEST_PREDICTIONS, CAL_PREDICTIONS,
        *(MODELS / f"{name}.joblib" for name in names),
    ], models=names, production=prod, quick=quick, fit_rows=len(fit_rows), calibration_rows=len(cal))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", default="tune,impute,pca,final")
    a = ap.parse_args(argv)
    a.quick = a.quick or QUICK
    stages = a.stages.split(",")
    if "tune" in stages:
        best = stage_tune(a.quick)
    else:
        if read_manifest(TUNING_MANIFEST, TUNING_FILES)["quick"] != a.quick:
            raise RuntimeError("Tuning used a different quick setting. Rerun tune or match its setting.")
        best = json.loads((METRICS / "best_params.json").read_text())
    if "impute" in stages:
        stage_imputation(a.quick)
    if "pca" in stages:
        stage_pca(a.quick, best)
    if "final" in stages:
        stage_final(a.quick, best)


if __name__ == "__main__":
    main()
