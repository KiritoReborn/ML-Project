"""Compare fixed-history models on Cook County sales through 2022."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from chicago_hpi_releases import published_hpi

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.spatial import cKDTree
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features import engineer
from src.models.data import feature_lists, stratified_train_sample
from src.models.preprocessing import preprocessor

FOLDS = ((2020, 2022), (2019, 2021))
PRESETS = ("baseline", "staleness", "nearest", "native_nan", "native_categories",
           "huber", "mae", "hpi", "hpi_frozen", "hpi_internal", "second_seed")
EARTH = 111.195
COMP_COLS = ["comp_n", "comp_med_logp", "comp_med_ppsf", "comp_med_dist_km"]


def load_base():
    cutoff = pd.Timestamp("2023-01-01")
    original = pd.read_parquet

    def development_only(path):
        assert Path(path).name == "joined.parquet"
        return original(path, engine="pyarrow", filters=[("sale_date", "<", cutoff)])

    with patch.object(engineer.pd, "read_parquet", development_only):
        base = engineer.base_table(verbose=False)
    assert base.sale_date.lt(cutoff).all() and base.sale_year.lt(2023).all()
    return base


def history_months(query, hist):
    """Latest neighbourhood sale in the same eligible window as market_features."""
    out = pd.Series(np.nan, index=query.index)
    for area, rows in query.groupby("nbhd", sort=False):
        dates = hist.get(area)
        if dates is None:
            continue
        end = rows.history_month.to_numpy() - 2
        loc = dates.searchsorted(end, side="right") - 1
        latest = dates[loc.clip(min=0)]
        valid = (loc >= 0) & (latest >= end - 11)
        out.loc[rows.index[valid]] = rows.time_index_months.to_numpy()[valid] - latest[valid]
    return out


def staleness(query, hist):
    months = hist.groupby("nbhd", sort=False).time_index_months.agg(
        lambda months: np.sort(months.unique())).to_dict()
    return pd.DataFrame({"nbhd_latest_sale_age": history_months(query, months)})


def coordinates(frame, include_size):
    xy = np.column_stack((EARTH * frame.lat, EARTH * np.cos(np.radians(41.8)) * frame.lon))
    if include_size:
        xy = np.column_stack((xy, 2 * frame.log_bldg_sf))
    return xy


def nearest(query, hist):
    """Use dated windows, matching family group and excluding the query PIN."""
    hist = hist.dropna(subset=["lat", "lon"])
    query = query.dropna(subset=["lat", "lon"])
    out = pd.DataFrame(np.nan, index=query.index, columns=COMP_COLS)
    for (month, family), rows in query.groupby(["history_month", "is_multifamily"]):
        candidates = hist[hist.time_index_months.between(month - 13, month - 2)
                          & hist.is_multifamily.eq(family)]
        for include_size in (True, False):
            group = rows[rows.log_bldg_sf.notna().eq(include_size)]
            cand = candidates.dropna(subset=["log_bldg_sf"]) if include_size else candidates
            if group.empty or cand.empty:
                continue
            raw = coordinates(cand, include_size)
            queries = coordinates(group, include_size)
            _, indices = cKDTree(raw).query(queries, k=list(range(1, min(32, len(cand)) + 1)),
                                            workers=1)
            spatial = np.linalg.norm(raw[indices, :2] - queries[:, None, :2], axis=2)
            eligible = (cand.pin.to_numpy()[indices] != group.pin.to_numpy()[:, None]) & (spatial <= 3)
            eligible &= eligible.cumsum(axis=1) <= 12
            n = eligible.sum(axis=1)
            keep = n >= 3
            prices = cand.sale_price.to_numpy()[indices]
            ppsf = prices / cand.char_bldg_sf.to_numpy()[indices]
            vals = np.column_stack((
                n[keep],
                np.ma.median(np.ma.array(np.log(prices[keep]), mask=~eligible[keep]), axis=1).filled(np.nan),
                np.ma.median(np.ma.array(ppsf[keep], mask=~(eligible[keep] & np.isfinite(ppsf[keep]))),
                             axis=1).filled(np.nan),
                np.ma.median(np.ma.array(spatial[keep], mask=~eligible[keep]), axis=1).filled(np.nan),
            ))
            out.loc[group.index[keep], COMP_COLS] = vals
    return out


def get_fold(base, cut, end, sample):
    frame = base.loc[base.sale_year.le(end)]
    date = pd.Timestamp(cut, 12, 31)
    hist = frame.loc[frame.sale_date.dt.normalize().le(date)]
    table = engineer.market_features(frame, date.date().isoformat())
    table = table.loc[table.sale_year.ge(2015)].copy()
    table["history_month"] = table.time_index_months.clip(upper=int(hist.time_index_months.max()) + 2)
    table["split"] = np.where(table.sale_date.dt.normalize().le(date), "train", "eval")
    train = table.loc[stratified_train_sample(table, sample)].copy()
    evaluation = table.loc[table.split.eq("eval")].copy()
    return train, evaluation, hist


def model_features(train, evaluation):
    # Use the baseline's feature registry. Latest-vintage macro data fail the as-of rule.
    num, low, high = feature_lists(exclude_groups=("macro",))
    for table in (train, evaluation):
        for col in num:
            table[col] = pd.to_numeric(table[col], errors="coerce").astype(float)
    return num, low, high


def matrices(train, evaluation, feats, preset):
    num, low, high = feats
    if preset == "native_categories":
        x_train, x_eval = (part[num + low + high].copy() for part in (train, evaluation))
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train[num] = imputer.fit_transform(x_train[num])
        x_eval[num] = imputer.transform(x_eval[num])
        for col in low + high:
            dtype = pd.CategoricalDtype(x_train[col].astype("string").dropna().unique())
            x_train[col] = x_train[col].astype("string").astype(dtype)
            x_eval[col] = x_eval[col].astype("string").astype(dtype)
        return x_train, x_eval

    prep = preprocessor(num, low, high, imputer="none" if preset == "native_nan" else "median",
                        scale=False)
    for part in (train, evaluation):
        for col in low + high:
            part[col] = part[col].astype("string").fillna("missing").astype(str)
    return prep.fit_transform(train), prep.transform(evaluation)


def extra_features(train, evaluation, hist, preset):
    build = {"staleness": staleness, "nearest": nearest}.get(preset)
    if build is None:
        return []
    for part in (train, evaluation):
        new = build(part, hist)
        part[new.columns] = new
    return new.columns.tolist()


def fit(train, evaluation, matrices, preset, index, trees, preprocess_seconds):
    x, x_eval = matrices
    y = np.log(train.sale_price.to_numpy())
    offset_train = 0
    offset_eval = 0
    if preset in ("hpi", "hpi_frozen", "hpi_internal"):
        offset_train, offset_eval = (index_offset(part, index) for part in (train, evaluation))
    objective = {"huber": "huber", "mae": "regression_l1"}.get(preset, "regression")
    model = LGBMRegressor(n_estimators=trees, learning_rate=0.05, num_leaves=127, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=6,
                          random_state=43 if preset == "second_seed" else 42, objective=objective)
    start = perf_counter()
    model.fit(x, y - offset_train)
    fit_seconds = preprocess_seconds + perf_counter() - start
    smear = np.exp(y - offset_train - model.predict(x)).mean()
    prediction = np.exp(model.predict(x_eval) + offset_eval) * smear
    assert np.isfinite(prediction).all()
    return prediction, fit_seconds, smear


def internal_hpi(hist, train, evaluation):
    """Composition-adjusted price-per-square-foot index from eligible sales only."""
    query_months = sorted(set(train.time_index_months) | set(evaluation.time_index_months))
    h = hist.dropna(subset=["char_bldg_sf", "township_code"]).copy()
    h["log_ppsf"] = np.log(h.sale_price / h.char_bldg_sf)

    def levels(month):
        grouped = h.loc[h.time_index_months.between(month - 13, month - 2)].groupby(
            ["township_code", "is_multifamily"]).log_ppsf
        summary = grouped.agg(["median", "size"])
        return summary.loc[summary["size"].ge(30)]

    ref = levels(query_months[0]).rename(columns={"median": "reference"})
    last = int(hist.time_index_months.max()) + 2
    values = {}
    for month in sorted({min(m, last) for m in query_months}):
        change = ref.join(levels(month)["median"], how="inner")
        values[month] = 100 * np.exp(np.average(change["median"] - change.reference, weights=change["size"]))
    periods = pd.Period("2014-01", freq="M") + np.array(query_months, dtype=int)
    return pd.Series([values[min(m, last)] for m in query_months], index=pd.PeriodIndex(periods))


def index_offset(part, index):
    month = part.sale_date.dt.to_period("M")
    values = month.map(index)
    assert values.notna().all() and values.gt(0).all()
    return np.log(values.to_numpy() / 100.0)


def score(evaluation, prediction):
    error = np.abs(prediction - evaluation.sale_price.to_numpy())
    ape = error / evaluation.sale_price.to_numpy()
    by_half = evaluation.sale_year.astype(int).astype(str) + np.where(evaluation.sale_date.dt.month.le(6), "H1", "H2")
    rows = {}
    for period in ["all", *sorted(by_half.unique())]:
        take = np.ones(len(ape), dtype=bool) if period == "all" else by_half.eq(period).to_numpy()
        rows[period] = {"n": int(take.sum()), "mae": float(error[take].mean()),
                        "mdape": float(100 * np.median(ape[take])),
                        "within10": float(100 * (ape[take] <= 0.10).mean())}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", nargs="+", choices=PRESETS, default=PRESETS)
    parser.add_argument("--cutoffs", type=int, nargs="+", choices=(2019, 2020), default=(2020, 2019))
    parser.add_argument("--sample", type=int, default=100_000)
    parser.add_argument("--trees", type=int, default=800)
    args = parser.parse_args()
    index = published_hpi()
    with threadpool_limits(limits=6):
        base = load_base()
        for cut, end in FOLDS:
            if cut not in args.cutoffs:
                continue
            build_start = perf_counter()
            train, evaluation, hist = get_fold(base, cut, end, args.sample)
            feats = model_features(train, evaluation)
            print(json.dumps({"cut": cut, "train_n": len(train), "eval_n": len(evaluation),
                              "history_n": len(hist), "table_seconds": perf_counter() - build_start}),
                  flush=True)
            predictions = {}
            times = {}
            start = perf_counter()
            shared = matrices(train, evaluation, feats, "baseline")
            shared_seconds = perf_counter() - start
            for preset in args.include:
                start = perf_counter()
                cols = extra_features(train, evaluation, hist, preset)
                preset_index = internal_hpi(hist, train, evaluation) if preset == "hpi_internal" else index
                if preset == "hpi_frozen":
                    last_month = pd.Period(f"{cut + 1}-01", freq="M")
                    # January is the effective month for releases published in December.
                    preset_index = index.where(index.index <= last_month).ffill()
                prep_started = perf_counter()
                if cols or preset in ("native_nan", "native_categories"):
                    matrix = matrices(train, evaluation, (feats[0] + cols, *feats[1:]), preset)
                    prep_seconds = perf_counter() - prep_started
                else:
                    matrix = shared
                    prep_seconds = shared_seconds
                pred, seconds, smear = fit(train, evaluation, matrix, preset, preset_index, args.trees,
                                           prep_seconds)
                del matrix
                predictions[preset] = pred
                times[preset] = seconds
                print(json.dumps({"cut": cut, "preset": preset, "fit_seconds": seconds,
                                  "feature_seconds": prep_started - start, "smear": smear,
                                  "scores": score(evaluation, pred)}), flush=True)
            if {"baseline", "second_seed"}.issubset(predictions):
                blend = (predictions["baseline"] + predictions["second_seed"]) / 2
                print(json.dumps({"cut": cut, "preset": "average", "scores": score(evaluation, blend),
                                  "fit_seconds": times["baseline"] + times["second_seed"] - shared_seconds}),
                      flush=True)


if __name__ == "__main__":
    main()
