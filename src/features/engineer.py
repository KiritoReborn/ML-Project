"""Feature engineering on data/interim/joined.parquet.

Market statistics for a sale in month m use sales from months [m-13, m-2] only, and never sales
after `history_end`; later sales reuse the last window ending at that cut-off. The tuning table uses the end of 2022 and the final table uses the
end of June 2023 for refitting, calibration and testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, INTERIM, METRICS, PROCESSED
from src.models.data import VAL_END

LOOP = (41.8818, -87.6278)  # Chicago Loop (city centre)

CAT_CHARS = ["char_type_resd", "char_cnst_qlty", "char_apts", "char_attic_fnsh", "char_gar1_att",
             "char_gar1_area", "char_gar1_size", "char_gar1_cnst", "char_attic_type", "char_bsmt",
             "char_ext_wall", "char_heat", "char_repair_cnd", "char_bsmt_fin", "char_roof_cnst",
             "char_use", "char_site", "char_porch", "char_air", "char_tp_plan", "cdu"]

# values outside these bounds are treated as data errors and set to NaN
BOUNDS = {"char_bldg_sf": (300, 20000), "char_land_sf": (500, 500000), "char_beds": (0, 20),
          "char_rooms": (1, 40), "char_fbath": (0, 15), "char_hbath": (0, 10)}


def haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def clean_values(df: pd.DataFrame) -> dict:
    report = {}
    for c, (lo, hi) in BOUNDS.items():
        bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        report[c] = int(bad.sum())
        df.loc[bad, c] = np.nan
    # The total room count and its bedroom subset disagree; either field could be wrong.
    bad = df["char_beds"].gt(df["char_rooms"])
    report["bedrooms_exceed_total_rooms"] = int(bad.sum())
    df.loc[bad, ["char_beds", "char_rooms"]] = np.nan
    bad = df["char_yrblt"].notna() & ((df["char_yrblt"] < 1830) | (df["char_yrblt"] > df["sale_year"] + 1))
    report["char_yrblt"] = int(bad.sum())
    df.loc[bad, "char_yrblt"] = np.nan
    # outside the Cook County bounding box
    bad = (df["lat"].notna() | df["lon"].notna()) & ~(df["lat"].between(41.45, 42.20) & df["lon"].between(-88.30, -87.50))
    report["lat_lon_out_of_county"] = int(bad.sum())
    df.loc[bad, ["lat", "lon"]] = np.nan
    return report


def property_features(df: pd.DataFrame) -> None:
    df["age_at_sale"] = df["sale_year"] - df["char_yrblt"]
    df["age_sq"] = df["age_at_sale"] ** 2
    df["baths_total"] = df["char_fbath"] + 0.5 * df["char_hbath"].fillna(0)
    df["bldg_to_land_ratio"] = df["char_bldg_sf"] / df["char_land_sf"]
    df["sqft_per_room"] = df["char_bldg_sf"] / df["char_rooms"]
    df["beds_per_room"] = df["char_beds"] / df["char_rooms"]
    df["baths_per_bed"] = df["baths_total"] / df["char_beds"].replace(0, np.nan)
    df["is_multifamily"] = df["class"].isin(["211", "212"]).astype(int)
    df["log_bldg_sf"] = np.log(df["char_bldg_sf"])
    df["log_land_sf"] = np.log(df["char_land_sf"])
    for c in ["char_bldg_sf", "char_yrblt", "char_beds", "char_land_sf"]:
        df[f"miss_{c}"] = df[c].isna().astype(int)


def location_features(df: pd.DataFrame) -> None:
    df["dist_loop_km"] = haversine_km(df["lat"], df["lon"], *LOOP)
    df["bearing_loop"] = np.degrees(np.arctan2(df["lon"] - LOOP[1], df["lat"] - LOOP[0]))
    df["in_chicago"] = df["chicago_community_area_name"].notna().astype(int)
    for c in ["tax_tif_district_num", "tax_special_service_area_num",
              "econ_qualified_opportunity_zone_num", "econ_enterprise_zone_num",
              "econ_central_business_district_num"]:
        # a number is recorded only for members: blank means "not a member" when that year's records carry
        # the layer at all and the parcel record joined; otherwise membership is unknown
        covered = df[c].notna().groupby(df["sale_date"].dt.year).transform("any") & df["lat"].notna()
        df[f"in_{c.removesuffix('_num')}"] = df[c].notna().where(covered).astype(float)
    binary = dict.fromkeys(["true", "1", "1.0", "t", "yes"], 1.) | dict.fromkeys(
        ["false", "0", "0.0", "f", "no"], 0.)
    for source, name in [("env_flood_fema_sfha", "flood_fema_sfha"),
                         ("env_ohare_noise_contour_no_buffer_bool", "ohare_noise_contour")]:
        df[name] = df[source].astype("string").str.strip().str.lower().map(binary)
    ft = [c for c in df.columns if c.startswith("prox_") and c.endswith("_dist_ft")]
    df[ft] = df[ft] * 0.0003048
    df.columns = [c.replace("_dist_ft", "_km") if c in ft else c for c in df.columns]


def temporal_features(df: pd.DataFrame) -> None:
    df["sale_month"] = df["sale_date"].dt.month
    df["sale_quarter"] = df["sale_date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["sale_month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["sale_month"] / 12)
    df["time_index_months"] = (df["sale_year"] - 2014) * 12 + df["sale_month"] - 1


def frozen_window_month(history_end):
    cutoff = pd.Timestamp(history_end)
    return (cutoff.year - 2014) * 12 + cutoff.month - 1 + 2


def _window_stats(hist: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    """Monthly rolling statistics per area using months [m-13, m-2]."""
    h = hist[[key, "mi", "logp", "ppsf"]].dropna(subset=[key])
    out = []
    for area, g in h.groupby(key, sort=False):
        mi = g["mi"].to_numpy()
        order = np.argsort(mi)
        mi, lp, pp = mi[order], g["logp"].to_numpy()[order], g["ppsf"].to_numpy()[order]
        for m in range(mi[0] + 2, mi[-1] + 14):
            a, b = np.searchsorted(mi, m - 13), np.searchsorted(mi, m - 1)  # [m-13, m-2]
            a6 = np.searchsorted(mi, m - 7)
            a3 = np.searchsorted(mi, m - 4)
            n = b - a
            if n == 0:
                continue
            w, w6 = lp[a:b], lp[a6:b]
            old = lp[a:a6]
            ppw = pp[a:b]
            ppw = ppw[~np.isnan(ppw)]
            out.append((area, m, n, b - a3, np.median(w), w.mean(), np.subtract(*np.percentile(w, [75, 25])),
                        np.median(w6) if len(w6) else np.nan,
                        (np.median(w6) - np.median(old)) if len(w6) and len(old) else np.nan,
                        np.median(ppw) if len(ppw) else np.nan))
    cols = ["n_12m", "n_3m", "med_logp_12m", "mean_logp_12m", "iqr_logp_12m", "med_logp_6m",
            "growth_6m", "med_ppsf_12m"]
    res = pd.DataFrame(out, columns=[key, "mi"] + [f"{prefix}_{c}" for c in cols])
    return res


def market_features(df: pd.DataFrame, history_end: str) -> pd.DataFrame:
    df = df.copy()
    df["mi"] = df["time_index_months"]
    df["logp"] = np.log(df["sale_price"])
    df["ppsf"] = df["sale_price"] / df["char_bldg_sf"]
    hist = df[df["sale_date"].dt.normalize() <= pd.Timestamp(history_end)]
    # sales after the cut-off carry forward the last full window instead of ageing out of it
    df["stat_mi"] = np.minimum(df["mi"], frozen_window_month(history_end))
    for key, prefix in [("nbhd", "nbhd"), ("township_code", "town")]:
        stats = _window_stats(hist, key, prefix).rename(columns={"mi": "stat_mi"})
        df = df.merge(stats, on=[key, "stat_mi"], how="left")
    # previous sale of the same PIN (>= 30 days earlier, within history)
    h = hist[["pin", "sale_date", "logp"]].sort_values("sale_date")
    cur = df[["sale_id", "pin", "sale_date"]].copy()
    cur["lookup"] = cur["sale_date"] - pd.Timedelta(days=30)
    cur = cur.sort_values("lookup")
    m = pd.merge_asof(cur, h.rename(columns={"sale_date": "prev_date", "logp": "prev_logp"}),
                      left_on="lookup", right_on="prev_date", by="pin", direction="backward")
    m["months_since_prev_sale"] = (m["sale_date"] - m["prev_date"]).dt.days / 30.44
    df = df.merge(m[["sale_id", "prev_logp", "months_since_prev_sale"]], on="sale_id", how="left")
    df["has_prev_sale"] = df["prev_logp"].notna().astype(int)
    df["nbhd_rel_prev"] = df["prev_logp"] - df["nbhd_med_logp_12m"]  # area window used for this row
    return df.drop(columns=["mi", "stat_mi", "logp", "ppsf"])


FEATURE_GROUPS = {
    "building": ["char_yrblt", "age_at_sale", "age_sq", "char_bldg_sf", "log_bldg_sf", "char_land_sf",
                 "log_land_sf", "char_beds", "char_rooms", "char_fbath", "char_hbath", "baths_total",
                 "char_frpl", "char_ncu", "n_cards", "bldg_to_land_ratio", "sqft_per_room",
                 "beds_per_room", "baths_per_bed", "is_multifamily", "pin_is_multiland",
                 "miss_char_bldg_sf", "miss_char_yrblt", "miss_char_beds", "miss_char_land_sf",
                 "class"] + CAT_CHARS,
    "location": ["lat", "lon", "dist_loop_km", "bearing_loop", "in_chicago", "township_code",
                 "cook_municipality_name", "zip_code", "nbhd", "school_elementary_district_name",
                 "school_secondary_district_name", "flood_fema_sfha", "env_flood_fs_factor",
                 "env_airport_noise_dnl", "ohare_noise_contour", "access_cmap_walk_nta_score",
                 "access_cmap_walk_total_score", "in_tax_tif_district", "in_tax_special_service_area",
                 "in_econ_qualified_opportunity_zone", "in_econ_enterprise_zone",
                 "in_econ_central_business_district"],
    "amenity_distance": [],  # filled with prox_* columns at runtime
    "temporal": ["sale_year", "sale_month", "sale_quarter", "month_sin", "month_cos", "time_index_months"],
    "market_history": [],    # nbhd_*, town_*, prev sale
    "macro": [],             # macro_*
    "census": [],            # acs_*
}
HIGH_CARD = ["nbhd", "zip_code", "cook_municipality_name", "school_elementary_district_name",
             "school_secondary_district_name"]


NOT_FEATURES = {"prox_year_used", "nbhd_code", "acs_vintage"}


def build_registry(df: pd.DataFrame) -> pd.DataFrame:
    groups = {k: list(v) for k, v in FEATURE_GROUPS.items()}
    groups["amenity_distance"] = sorted(c for c in df.columns if c.startswith("prox_"))
    groups["market_history"] = sorted(c for c in df.columns if c.startswith(("nbhd_", "town_"))
                                      ) + ["prev_logp", "months_since_prev_sale", "has_prev_sale"]
    groups["macro"] = sorted(c for c in df.columns if c.startswith("macro_"))
    groups["census"] = sorted(c for c in df.columns if c.startswith("acs_"))
    train = df[df["sale_year"].between(*CFG["years"]["train"])]
    rows = []
    for g, cols in groups.items():
        for c in cols:
            if c not in df.columns or c in NOT_FEATURES:
                continue
            is_cat = (df[c].dtype == object) or str(df[c].dtype).startswith(("str", "string")) or c in HIGH_CARD or c in ("class", "township_code")
            miss = round(100 * train[c].isna().mean(), 2)
            nuniq = int(train[c].nunique())
            rows.append({"feature": c, "group": g, "type": "categorical" if is_cat else "numeric",
                         "high_cardinality": c in HIGH_CARD, "missing_pct": miss, "n_unique": nuniq,
                         "use": bool(miss < 95 and nuniq > 1)})
    return pd.DataFrame(rows)


def parcel_consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Review successive records of the same parcel without changing modelling inputs."""
    fields = ["char_bldg_sf", "lat", "lon"]
    prior = df.sort_values("sale_date").groupby("pin")[fields].shift().reindex(df.index)
    area = df["char_bldg_sf"]
    ratio = area.div(prior["char_bldg_sf"]).where((area > 0) & (prior["char_bldg_sf"] > 0))
    factor = np.maximum(ratio, 1 / ratio)
    km = haversine_km(df["lat"], df["lon"], prior["lat"], prior["lon"])
    checks = [
        ("repeat_parcel_area_ratio_within_5pct_of_sqft_per_sqm", factor,
         factor.between(10.7639 * .95, 10.7639 * 1.05)),
        ("repeat_parcel_coordinate_shift_over_1km", km, km > 1),
    ]
    evidence = []
    for name, measure, flag in checks:
        summary = pd.DataFrame({"year": df["sale_year"], "eligible": measure.notna(),
                                "flagged": flag}).groupby("year").sum()
        evidence.append(summary.assign(check=name).reset_index())
    return pd.concat(evidence, ignore_index=True)


def base_table(verbose: bool = True) -> pd.DataFrame:
    """Joined data + cleaned values + property/location/temporal features (no market history)."""
    df = pd.read_parquet(INTERIM / "joined.parquet").drop(
        columns=["macro_cpi", "macro_cpi_chg12m"], errors="ignore")
    df["pin_is_multiland"] = df["pin_is_multiland"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int)
    if verbose:
        parcel_consistency_checks(df).to_csv(METRICS / "parcel_consistency_checks.csv", index=False)
    report = clean_values(df)
    if verbose:
        print("implausible values set to NaN:", report)
        pd.Series(report, name="n_set_to_nan").to_csv(METRICS / "implausible_values.csv")
    property_features(df)
    location_features(df)
    temporal_features(df)
    return df


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = base_table()
    y = CFG["years"]
    for name, hist_end in [("val", f"{y['train'][1]}-12-31"), ("test", VAL_END.date().isoformat())]:
        out = market_features(df, hist_end)
        out = out[out["sale_year"] >= y["train"][0]]  # 2014 is history warm-up only
        out.to_parquet(PROCESSED / f"model_table_{name}.parquet", index=False)
        print(f"{name}: {len(out):,} rows, history_end={hist_end}")
    reg = build_registry(out)
    reg.to_csv(PROCESSED / "feature_registry.csv", index=False)
    used = reg[reg["use"]]
    print(used.groupby("group").size().to_string())
    print(f"features used: {len(used)} (dropped as empty/constant: {sorted(reg.loc[~reg['use'], 'feature'])})")


if __name__ == "__main__":
    main()
