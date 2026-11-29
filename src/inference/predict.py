"""Build a feature row from user inputs and score it with every saved model.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_STORE as STORE
from src.config import MODELS
from src.features.engineer import LOOP, haversine_km
from src.models.data import feature_lists


@lru_cache(maxsize=1)
def store():
    return {
        "profile": pd.read_parquet(STORE / "nbhd_profile.parquet").set_index("nbhd"),
        "nbhd_mkt": pd.read_parquet(STORE / "nbhd_market.parquet"),
        "town_mkt": pd.read_parquet(STORE / "town_market.parquet"),
        "macro": pd.read_parquet(STORE / "macro_monthly.parquet").set_index("mi"),
        "comps": pd.read_parquet(STORE / "comps.parquet"),
    }


@lru_cache(maxsize=1)
def models():
    arts = {f.stem: joblib.load(f) for f in sorted(MODELS.glob("*.joblib"))}
    # single rows score fine on CPU, and SHAP on a CUDA booster crashes the server process on Windows
    for a in arts.values():
        est = a["pipeline"].steps[-1][1] if hasattr(a["pipeline"], "steps") else a["pipeline"]
        if hasattr(est, "get_params") and "device" in est.get_params():
            est.set_params(device="cpu")
    interval = json.loads((MODELS / "interval.json").read_text()) if (MODELS / "interval.json").exists() else None
    return arts, interval


def _latest_stats(table: pd.DataFrame, key: str, value, mi: int, prefix: str) -> dict:
    """Window statistics for the valuation month, or the latest earlier month with data."""
    t = table[(table[key] == value) & (table["mi"] <= mi)]
    if not len(t):
        return {c: np.nan for c in table.columns if c.startswith(prefix)}
    r = t.loc[t["mi"].idxmax()]
    return {c: r[c] for c in table.columns if c.startswith(prefix)}


def build_row(nbhd: str, valuation_date: pd.Timestamp, bldg_sf: float, land_sf: float, year_built: int,
              beds: int, rooms: int, full_baths: int, half_baths: int, prop_class: str,
              overrides: dict | None = None, prev_sale_price: float | None = None,
              prev_sale_date: pd.Timestamp | None = None) -> pd.DataFrame:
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
        "char_frpl": 0, "char_ncu": 0, "n_cards": 1, "pin_is_multiland": 0,
        "sale_year": yr, "sale_month": mo, "sale_quarter": (mo - 1) // 3 + 1,
        "month_sin": np.sin(2 * np.pi * mo / 12), "month_cos": np.cos(2 * np.pi * mo / 12),
        "time_index_months": mi,
    })
    row.update(overrides or {})
    row["age_at_sale"] = yr - row["char_yrblt"]
    row["age_sq"] = row["age_at_sale"] ** 2
    row["baths_total"] = full_baths + 0.5 * half_baths
    row["bldg_to_land_ratio"] = bldg_sf / land_sf
    row["sqft_per_room"] = bldg_sf / rooms
    row["beds_per_room"] = beds / rooms
    row["baths_per_bed"] = row["baths_total"] / beds if beds else np.nan
    row["is_multifamily"] = int(prop_class in ("211", "212"))
    row["log_bldg_sf"], row["log_land_sf"] = np.log(bldg_sf), np.log(land_sf)
    for c in ["char_bldg_sf", "char_yrblt", "char_beds", "char_land_sf"]:
        row[f"miss_{c}"] = 0
    row["dist_loop_km"] = float(haversine_km(row["lat"], row["lon"], *LOOP))
    # market statistics for that month (same window as training)
    row.update(_latest_stats(s["nbhd_mkt"], "nbhd", nbhd, mi, "nbhd_"))
    row.update(_latest_stats(s["town_mkt"], "township_code", prof["township_code"], mi, "town_"))
    macro = s["macro"]
    m = macro.loc[macro.index[macro.index <= mi].max()] if (macro.index <= mi).any() else None
    for c in [c for c in macro.columns if c.startswith("macro_")]:
        row[c] = m[c] if m is not None else np.nan
    if prev_sale_price and prev_sale_date is not None:
        row["prev_logp"] = np.log(prev_sale_price)
        row["months_since_prev_sale"] = (valuation_date - prev_sale_date).days / 30.44
        row["has_prev_sale"] = 1
    else:
        row["prev_logp"], row["months_since_prev_sale"], row["has_prev_sale"] = np.nan, np.nan, 0
    row["nbhd_rel_prev"] = row["prev_logp"] - row.get("nbhd_med_logp_12m", np.nan)
    X = pd.DataFrame([row])
    for c in cl + ch:
        X[c] = X.get(c, "missing")
        X[c] = X[c].astype("string").fillna("missing").astype(str)
    for c in num:
        X[c] = pd.to_numeric(X.get(c, np.nan), errors="coerce").astype(float)
    return X[num + cl + ch]


def predict_all(X: pd.DataFrame) -> pd.DataFrame:
    arts, _ = models()
    out = []
    for name, a in arts.items():
        p = float(a["pipeline"].predict(X[a["features"]])[0] + np.log(a["smear"]))
        out.append({"model": name, "pred_log": p, "pred_usd": float(np.exp(p))})
    return pd.DataFrame(out)


def interval_for(pred_log: float):
    _, iv = models()
    if iv is None:
        return None
    d = int(np.digitize([pred_log], iv["pred_log_edges"])[0])
    return float(np.exp(pred_log + iv["res_q05"][d])), float(np.exp(pred_log + iv["res_q95"][d]))


def comparables(nbhd: str, valuation_date: pd.Timestamp, bldg_sf: float, k: int = 15) -> pd.DataFrame:
    c = store()["comps"]
    c = c[(c["nbhd"] == nbhd) & (c["sale_date"] < valuation_date - pd.Timedelta(days=30))
          & (c["sale_date"] >= valuation_date - pd.Timedelta(days=730))].copy()
    c["sqft_diff"] = (c["char_bldg_sf"] - bldg_sf).abs()
    return c.sort_values(["sqft_diff", "sale_date"], ascending=[True, False]).head(k)
