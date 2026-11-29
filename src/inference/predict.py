"""Build a feature row from user inputs and score it with every saved model.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config import FEATURE_STORE as STORE
from src.config import INTERVAL_MANIFEST, METRICS, MODELS, RUN_MANIFEST, STORE_MANIFEST, read_manifest
from src.features.engineer import LOOP, frozen_window_month, haversine_km
from src.inference.feature_store import STORE_FILES
from src.models import portable
from src.models.data import VAL_END, feature_lists


def store():
    run = read_manifest(STORE_MANIFEST, [STORE / f"{name}.parquet" for name in STORE_FILES])
    return _store(run["id"])


@lru_cache(maxsize=1)
def _store(run_id):
    return {
        "profile": pd.read_parquet(STORE / "nbhd_profile.parquet").set_index("nbhd"),
        "nbhd_mkt": pd.read_parquet(STORE / "nbhd_market.parquet"),
        "town_mkt": pd.read_parquet(STORE / "town_market.parquet"),
        "macro": pd.read_parquet(STORE / "macro_monthly.parquet").set_index("mi"),
        "comps": pd.read_parquet(STORE / "comps.parquet"),
    }


def models():
    run = read_manifest(RUN_MANIFEST, [METRICS / "benchmark_test.csv"])
    band = read_manifest(INTERVAL_MANIFEST, [RUN_MANIFEST, MODELS / "interval.json"])
    if band["benchmark_id"] != run["id"]:
        raise RuntimeError("The interval belongs to a different benchmark run. Rerun discrepancy.")
    return _models(tuple(run["models"]), band["id"], run["production"])


@lru_cache(maxsize=1)
def _models(names, interval_id, production):
    arts = {name: portable.load(MODELS / f"{name}.joblib") for name in names}
    for artifact in arts.values():
        pipeline = artifact["pipeline"]
        estimator = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline
        if isinstance(estimator, XGBRegressor):
            estimator.set_params(device="cpu")
    interval = json.loads((MODELS / "interval.json").read_text(encoding="utf-8"))
    if interval["model"] != production or production not in arts:
        raise RuntimeError("The production model and interval do not match. Rerun benchmark and discrepancy.")
    return arts, interval


def compact_model():
    """Load the independently fitted compact model and its matching interval."""
    from src.models import compact

    run = read_manifest(compact.MANIFEST, [compact.MODEL_FILE, compact.INTERVAL_FILE, compact.FEATURE_FILE,
                                           compact.COVERAGE_FILE])
    feature_count = run.get("n_features")
    if not isinstance(feature_count, int) or feature_count <= compact.REFERENCE_COUNT:
        raise RuntimeError("The compact serving model requires more than 50 predictors. Rerun src.models.compact.")
    artifact, interval = _compact_model(run["id"], compact.MODEL_FILE, compact.INTERVAL_FILE,
                                        compact.FEATURE_FILE, run["production"], feature_count)
    return {**artifact, "run": run, "coverage_path": compact.COVERAGE_FILE}, interval


@lru_cache(maxsize=1)
def _compact_model(run_id, model_path, interval_path, feature_path, production, feature_count):
    artifact = portable.load(model_path)
    interval = json.loads(interval_path.read_text(encoding="utf-8"))
    features = pd.read_csv(feature_path, usecols=["feature"])["feature"].tolist()
    if interval["model"] != production or artifact["features"] != features or len(set(features)) != feature_count:
        raise RuntimeError("The compact model, feature list or interval disagree. Rerun src.models.compact.")
    return artifact, interval


def _latest_stats(table: pd.DataFrame, key: str, value, mi: int, prefix: str) -> dict:
    """Exact training window, frozen two months beyond the cutoff. Empty windows stay missing."""
    t = table[(table[key] == value) & (table["mi"] == min(mi, frozen_window_month(VAL_END)))]
    if not len(t):
        return {c: np.nan for c in table.columns if c.startswith(prefix)}
    r = t.loc[t["mi"].idxmax()]
    return {c: r[c] for c in table.columns if c.startswith(prefix)}


def build_row(nbhd: str, valuation_date: pd.Timestamp, bldg_sf: float, land_sf: float, year_built: int,
              beds: int, rooms: int, full_baths: int, half_baths: int, prop_class: str,
              overrides: dict | None = None, prev_sale_price: float | None = None,
              prev_sale_date: pd.Timestamp | None = None) -> pd.DataFrame:
    if (overrides or {}).get("char_yrblt", year_built) > valuation_date.year:
        raise ValueError("Year built must be on or before the valuation year.")
    if any(pd.notna(area) and (not np.isfinite(area) or area <= 0) for area in (bldg_sf, land_sf)):
        raise ValueError("Known floor and land areas must be positive.")
    if rooms < 1 or beds < 0 or beds > rooms:
        raise ValueError("Bedrooms must be between zero and the total number of rooms.")
    if prev_sale_price is not None or prev_sale_date is not None:
        if prev_sale_price is None or not np.isfinite(prev_sale_price) or prev_sale_price <= 0:
            raise ValueError("Previous sale price must be positive.")
        if pd.isna(prev_sale_date) or (valuation_date - prev_sale_date).days < 30:
            raise ValueError("Previous sale date must be at least 30 days before the valuation date.")
        if prev_sale_date.normalize() > VAL_END:
            raise ValueError(f"Previous sale must be within the history cutoff ({VAL_END.date()}).")
    s = store()
    prof = s["profile"].loc[nbhd]
    num, cl, ch = feature_lists()
    row = {c: prof[c] for c in prof.index if c in num + cl + ch}
    row["nbhd"] = nbhd
    yr, mo = valuation_date.year, valuation_date.month
    mi = (yr - 2014) * 12 + mo - 1
    row.update({
        "char_bldg_sf": bldg_sf, "char_land_sf": land_sf, "char_yrblt": year_built, "char_beds": beds,
        "char_rooms": rooms, "char_fbath": full_baths, "char_hbath": half_baths, "class": prop_class,
        "sale_year": yr, "sale_month": mo, "sale_quarter": (mo - 1) // 3 + 1,
        "month_sin": np.sin(2 * np.pi * mo / 12), "month_cos": np.cos(2 * np.pi * mo / 12),
        "time_index_months": mi,
    })
    row.update(overrides or {})
    row["age_at_sale"] = yr - row["char_yrblt"]
    row["age_sq"] = row["age_at_sale"] ** 2
    row["baths_total"] = full_baths + 0.5 * (0 if pd.isna(half_baths) else half_baths)
    row["bldg_to_land_ratio"] = bldg_sf / land_sf
    row["sqft_per_room"] = bldg_sf / rooms
    row["beds_per_room"] = beds / rooms
    row["baths_per_bed"] = row["baths_total"] / beds if beds else np.nan
    row["is_multifamily"] = int(prop_class in ("211", "212"))
    row["log_bldg_sf"], row["log_land_sf"] = np.log(bldg_sf), np.log(land_sf)
    for c in ["char_bldg_sf", "char_yrblt", "char_beds", "char_land_sf"]:
        row[f"miss_{c}"] = int(pd.isna(row[c]))
    row["dist_loop_km"] = float(haversine_km(row.get("lat", np.nan), row.get("lon", np.nan), *LOOP))
    # market statistics for that month (same window as training)
    row.update(_latest_stats(s["nbhd_mkt"], "nbhd", nbhd, mi, "nbhd_"))
    row.update(_latest_stats(s["town_mkt"], "township_code", prof["township_code"], mi, "town_"))
    macro = s["macro"]
    m = macro.loc[macro.index[macro.index <= mi].max()] if (macro.index <= mi).any() else None
    for c in [c for c in macro.columns if c.startswith("macro_")]:
        row[c] = m[c] if m is not None else np.nan
    if prev_sale_price is not None:
        row["prev_logp"] = np.log(prev_sale_price)
        row["months_since_prev_sale"] = (valuation_date - prev_sale_date).days / 30.44
        row["has_prev_sale"] = 1
    else:
        row["prev_logp"], row["months_since_prev_sale"], row["has_prev_sale"] = np.nan, np.nan, 0
    row["nbhd_rel_prev"] = row["prev_logp"] - row.get("nbhd_med_logp_12m", np.nan)
    X = pd.DataFrame([row]).reindex(columns=num + cl + ch)
    for c in cl + ch:
        X[c] = X.get(c, "missing")
        X[c] = X[c].astype("string").fillna("missing").astype(str)
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X[num + cl + ch]


def predict_all(X: pd.DataFrame) -> pd.DataFrame:
    arts, _ = models()
    return pd.DataFrame([_score_row(X, name, artifact) for name, artifact in arts.items()])


def _score_row(X, name, artifact):
    p = float(artifact["pipeline"].predict(X[artifact["features"]])[0] + np.log(artifact["smear"]))
    return {"model": name, "pred_log": p, "pred_usd": float(np.exp(p))}


def predict_compact(X: pd.DataFrame) -> dict:
    artifact, interval = compact_model()
    return _score_row(X, interval["model"], artifact)


def interval_for(pred_log: float, *, interval=None):
    if interval is None:
        _, interval = models()
    if interval is None:
        return None
    d = int(np.digitize([pred_log], interval["pred_log_edges"])[0])
    return (float(np.exp(pred_log + interval["res_q05"][d])),
            float(np.exp(pred_log + interval["res_q95"][d])))


def comparables(nbhd: str, valuation_date: pd.Timestamp, bldg_sf: float, k: int = 15,
                min_days: int = 30) -> pd.DataFrame:
    """Earlier sales in the neighbourhood recorded at least min_days before valuation."""
    c = store()["comps"]
    c = c[(c["nbhd"] == nbhd) & (c["sale_date"] < valuation_date - pd.Timedelta(days=min_days))
          & (c["sale_date"] >= valuation_date - pd.Timedelta(days=730))].copy()
    c["sqft_diff"] = (c["char_bldg_sf"] - bldg_sf).abs()
    return c.sort_values(["sqft_diff", "sale_date"], ascending=[True, False]).head(k)
