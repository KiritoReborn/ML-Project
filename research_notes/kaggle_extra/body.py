"""Extra method trials on development years only (sales up to 2022). Test years are never scored.

Two folds: history cut-off end-2020 scored on 2021-22, and end-2019 scored on 2020-21.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
PROJ = Path("/tmp/project")


def find(name):
    return next(INPUT.rglob(name))


with zipfile.ZipFile(find("project.bundle")) as z:
    z.extractall(PROJ)
for src, dst in [("joined.parquet", "data/interim"), ("fred.parquet", "data/raw/macro")]:
    (PROJ / dst).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(find(src), PROJ / dst / src)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(PROJ / "requirements.txt")], check=True)
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from src.features import engineer as E
from src.models.data import feature_lists, prepare, stratified_train_sample
from src.models.preprocessing import preprocessor

SEED = 42


def lgbm(**kw):
    base = dict(n_estimators=800, learning_rate=0.05, num_leaves=127, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, random_state=SEED, verbose=-1, n_jobs=-1)
    return LGBMRegressor(**{**base, **kw})


def xgb(**kw):
    return XGBRegressor(n_estimators=1200, learning_rate=0.05, max_depth=8, min_child_weight=5, subsample=0.8,
                        colsample_bytree=0.7, tree_method="hist", random_state=SEED, n_jobs=-1, **kw)


def cat(**kw):
    return CatBoostRegressor(iterations=1500, learning_rate=0.08, depth=8, random_seed=SEED, verbose=0,
                             allow_writing_files=False, thread_count=-1, **kw)


def hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=127,
                                         random_state=SEED, **kw)


# name -> (factory, target): "log" = log price, "ppsf" = log price per sq ft
MODELS = {
    "lgbm_squared": (lgbm, "log"),
    "lgbm_absolute": (lambda: lgbm(objective="regression_l1"), "log"),
    "lgbm_absolute_2500_slow": (lambda: lgbm(objective="regression_l1", n_estimators=2500,
                                             learning_rate=0.025), "log"),
    "lgbm_absolute_255leaves": (lambda: lgbm(objective="regression_l1", num_leaves=255, n_estimators=1200,
                                             min_child_samples=30, reg_lambda=2.0), "log"),
    "lgbm_absolute_ppsf": (lambda: lgbm(objective="regression_l1"), "ppsf"),
    "xgb_squared": (xgb, "log"),
    "xgb_absolute": (lambda: xgb(objective="reg:absoluteerror"), "log"),
    "cat_squared": (cat, "log"),
    "cat_absolute": (lambda: cat(loss_function="MAE"), "log"),
    "hgb_squared": (hgb, "log"),
    "hgb_absolute": (lambda: hgb(loss="absolute_error"), "log"),
    "random_forest": (lambda: RandomForestRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=3,
                                                    max_samples=0.5, n_jobs=-1, random_state=SEED), "log"),
    "extra_trees": (lambda: ExtraTreesRegressor(n_estimators=200, max_features=0.5, min_samples_leaf=3,
                                                n_jobs=-1, random_state=SEED), "log"),
}
BLENDS = {
    "blend_lgbm+xgb+cat_absolute": ["lgbm_absolute", "xgb_absolute", "cat_absolute"],
    "blend_lgbm+xgb_absolute": ["lgbm_absolute", "xgb_absolute"],
    "blend_lgbm_abs+cat_squared": ["lgbm_absolute", "cat_squared"],
}


def score(price, pred):
    ape = np.abs(pred - price) / price
    return {"MAE": float(np.mean(np.abs(pred - price))), "MdAPE": float(np.median(ape)),
            "within10": float(np.mean(ape <= 0.10)), "n": int(len(price))}


def half(dates):
    return dates.dt.year.astype(str) + np.where(dates.dt.month <= 6, "H1", "H2")


def intervals(train, ev, Xtr, Xev, cutoff_year, rows):
    """90% ranges: calibrate on the first 6 months after the cut-off, score on the remaining 18."""
    cal = ((ev.sale_year == cutoff_year + 1) & (ev.sale_date.dt.month <= 6)).to_numpy()
    later, y = ~cal, ev.y.to_numpy()

    def report(name, lo, hi):
        inside = (y[later] >= lo[later]) & (y[later] <= hi[later])
        width = np.median((np.exp(hi[later]) - np.exp(lo[later])) / ev.sale_price.to_numpy()[later])
        rows.append({"cutoff": cutoff_year, "method": name, "coverage": float(inside.mean()),
                     "median_width_over_price": float(width), "n": int(later.sum())})

    point = lgbm(objective="regression_l1").fit(Xtr, train.y).predict(Xev)
    res = y - point
    edges = np.quantile(point[cal], np.arange(1, 10) / 10)
    b = np.digitize(point, edges)
    q = np.array([np.quantile(res[cal & (b == i)], [0.05, 0.95]) for i in range(10)])
    report("residual_buckets", point + q[b, 0], point + q[b, 1])
    r = np.sort(np.abs(res[cal]))
    k = min(int(np.ceil((len(r) + 1) * 0.9)), len(r)) - 1
    report("split_conformal", point - r[k], point + r[k])
    lo = lgbm(objective="quantile", alpha=0.05).fit(Xtr, train.y).predict(Xev)
    hi = lgbm(objective="quantile", alpha=0.95).fit(Xtr, train.y).predict(Xev)
    s = np.sort(np.maximum(lo - y, y - hi)[cal])
    c = s[min(int(np.ceil((len(s) + 1) * 0.9)), len(s)) - 1]
    report("conformal_quantile", lo - c, hi + c)
    report("quantile_uncalibrated", lo, hi)


base = E.base_table(verbose=False)
base = base[base.sale_year <= 2022]
num, low, high = feature_lists()
cols = num + low + high
results, ranges = [], []
for cutoff in (2020, 2019):
    t = E.market_features(base, f"{cutoff}-12-31")
    t = t[t.sale_year.between(2015, cutoff + 2)].copy()
    t["split"] = np.where(t.sale_year <= cutoff, "train", "eval")
    t = prepare(t)
    train = t.loc[stratified_train_sample(t, 100_000)]
    ev = t[t.split == "eval"].reset_index(drop=True)
    pre = preprocessor(num, low, high, scale=False)
    Xtr, Xev = pre.fit_transform(train[cols]), pre.transform(ev[cols])
    price = ev.sale_price.to_numpy(float)
    print(f"fold {cutoff}: train {len(train):,} eval {len(ev):,} matrix {Xtr.shape}", flush=True)
    preds = {}

    def record(name, pred, seconds):
        preds[name] = pred
        results.append({"cutoff": cutoff, "model": name, "period": "all", "fit_s": seconds, **score(price, pred)})
        for h in sorted(half(ev.sale_date).unique()):
            m = (half(ev.sale_date) == h)
            results.append({"cutoff": cutoff, "model": name, "period": h, "fit_s": seconds,
                            **score(price[m], pred[m])})
        r = results[-len(half(ev.sale_date).unique()) - 1]
        print(f"{cutoff} {name:30s} MAE={r['MAE']:>9,.0f} MdAPE={r['MdAPE']:.4f} within10={r['within10']:.4f} "
              f"({seconds:.0f}s)", flush=True)
        pd.DataFrame(results).to_csv(WORK / "extra_results.csv", index=False)

    for name, (factory, target) in MODELS.items():
        try:
            start = time.time()
            offset_tr = np.log(train.char_bldg_sf.fillna(train.char_bldg_sf.median())).to_numpy() if target == "ppsf" else 0.0
            offset_ev = np.log(ev.char_bldg_sf.fillna(train.char_bldg_sf.median())).to_numpy() if target == "ppsf" else 0.0
            ytr = train.y.to_numpy() - offset_tr
            model = factory().fit(Xtr, ytr)
            smear = np.mean(np.exp(ytr - model.predict(Xtr)))  # same rule as the project pipeline
            raw = np.exp(model.predict(Xev) + offset_ev)
            seconds = time.time() - start
            record(name, raw * smear, seconds)
            if "absolute" in name:  # does a median-type model need the smearing factor at all?
                record(name + "_nosmear", raw, seconds)
        except Exception as exc:  # one failed method must not lose the others
            print(f"{cutoff} {name} FAILED: {exc!r}", flush=True)
    for name, parts in BLENDS.items():
        if all(p in preds for p in parts):
            record(name, np.mean([preds[p] for p in parts], axis=0), 0.0)
    try:
        intervals(train, ev, Xtr, Xev, cutoff, ranges)
        pd.DataFrame(ranges).to_csv(WORK / "extra_intervals.csv", index=False)
        print(pd.DataFrame(ranges).to_string(index=False), flush=True)
    except Exception as exc:
        print(f"intervals {cutoff} FAILED: {exc!r}", flush=True)

summary = (pd.DataFrame(results).query("period == 'all'")
           .pivot(index="model", columns="cutoff", values=["MAE", "MdAPE", "within10"]))
print(summary.sort_values(("MdAPE", 2020)).to_string())
(WORK / "extra_done.json").write_text(json.dumps({"status": "complete"}))
