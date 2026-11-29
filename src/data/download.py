"""Download Cook County Assessor tables from the Socrata API into data/raw/.

    python -m src.data.download --what sales
    python -m src.data.download --what chars --years 2014-2026
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import CFG, MANIFESTS, RAW, ROOT

MANIFEST = MANIFESTS / "sources.csv"
PAGE = 250_000

COLUMNS = {
    "sales": [
        "pin", "year", "township_code", "nbhd", "class", "sale_date", "is_mydec_date",
        "sale_price", "doc_no", "deed_type", "mydec_deed_type", "is_multisale",
        "num_parcels_sale", "sale_type", "sale_filter_same_sale_within_365",
        "sale_filter_less_than_10k", "sale_filter_deed_type",
    ],
    "chars": [
        "pin", "year", "card", "class", "cdu", "pin_is_multicard", "pin_num_cards",
        "pin_is_multiland", "pin_num_landlines", "char_yrblt", "char_bldg_sf",
        "char_land_sf", "char_beds", "char_rooms", "char_fbath", "char_hbath", "char_frpl",
        "char_type_resd", "char_cnst_qlty", "char_apts", "char_attic_fnsh", "char_gar1_att",
        "char_gar1_area", "char_gar1_size", "char_gar1_cnst", "char_attic_type", "char_bsmt",
        "char_ext_wall", "char_heat", "char_repair_cnd", "char_bsmt_fin", "char_roof_cnst",
        "char_use", "char_site", "char_ncu", "char_porch", "char_air", "char_tp_plan",
    ],
    "universe": [
        "pin", "pin10", "year", "class", "township_name", "township_code", "nbhd_code",
        "zip_code", "lon", "lat", "x_3435", "y_3435", "census_tract_geoid",
        "census_acs5_tract_geoid", "census_acs5_data_year", "cook_municipality_name",
        "chicago_community_area_name", "ward_num", "env_flood_fema_sfha", "env_flood_fs_factor",
        "env_flood_fs_risk_direction", "env_ohare_noise_contour_no_buffer_bool",
        "env_airport_noise_dnl", "school_elementary_district_name",
        "school_secondary_district_name", "school_unified_district_name",
        "econ_qualified_opportunity_zone_num", "econ_enterprise_zone_num",
        "econ_central_business_district_num", "tax_tif_district_num",
        "tax_special_service_area_num", "tax_park_district_name",
        "access_cmap_walk_nta_score", "access_cmap_walk_total_score",
    ],
    "proximity": [
        "pin10", "year", "num_pin_in_half_mile", "num_bus_stop_in_half_mile",
        "num_foreclosure_in_half_mile_past_5_years", "num_foreclosure_per_1000_pin_past_5_years",
        "num_school_in_half_mile", "airport_dnl_total", "nearest_bike_trail_dist_ft",
        "nearest_cemetery_dist_ft", "nearest_cta_route_dist_ft", "nearest_cta_stop_dist_ft",
        "nearest_golf_course_dist_ft", "nearest_hospital_dist_ft", "lake_michigan_dist_ft",
        "nearest_major_road_dist_ft", "nearest_metra_route_dist_ft", "nearest_metra_stop_dist_ft",
        "nearest_new_construction_dist_ft", "nearest_park_dist_ft", "nearest_railroad_dist_ft",
        "nearest_road_arterial_dist_ft", "nearest_road_arterial_daily_traffic",
        "nearest_road_collector_dist_ft", "nearest_road_highway_dist_ft",
        "nearest_road_highway_daily_traffic", "nearest_secondary_road_dist_ft",
        "nearest_stadium_dist_ft", "nearest_university_dist_ft", "nearest_vacant_land_dist_ft",
        "nearest_water_dist_ft", "nearest_neighbor_1_dist_ft", "nearest_neighbor_2_dist_ft",
        "nearest_neighbor_3_dist_ft",
    ],
}


def _classes_sql() -> str:
    return ",".join(f"'{c}'" for c in CFG["res_classes"])


def fetch(dataset_id: str, select: list[str], where: str) -> pd.DataFrame:
    """Page through a Socrata CSV endpoint; returns all rows as strings."""
    url = f"{CFG['socrata_base']}/{dataset_id}.csv"
    frames, offset = [], 0
    while True:
        params = {"$select": ",".join(select), "$where": where, "$order": ":id",
                  "$limit": PAGE, "$offset": offset}
        for attempt in range(10):
            try:
                r = requests.get(url, params=params, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  retry {attempt + 1}: {e}")
                time.sleep(min(30 * (attempt + 1), 180))
        else:
            raise RuntimeError(f"Failed to fetch {dataset_id} offset {offset}")
        df = pd.read_csv(io.StringIO(r.text), dtype=str)
        frames.append(df)
        print(f"  {dataset_id} offset={offset:>9,} rows={len(df):,}")
        if len(df) < PAGE:
            break
        offset += PAGE
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=select)


def save(df: pd.DataFrame, path: Path, dataset_id: str, where: str, url: str | None = None,
         licence: str = "Cook County Open Data terms (public domain-style open data)") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    row = pd.DataFrame([{
        "file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "dataset_id": dataset_id,
        "url": url or f"{CFG['socrata_base']}/{dataset_id}",
        "where": where,
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "rows": len(df),
        "sha256": sha,
        "licence": licence,
    }])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST)
        old = old[old["file"] != row.loc[0, "file"]]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(MANIFEST, index=False)
    print(f"saved {path.name}: {len(df):,} rows")


def year_where(y: int) -> str:
    return f"(year='{y}' OR year='{y}.0')"


def download_sales() -> None:
    lo, hi = CFG["years"]["download_min"], CFG["years"]["download_max"]
    where = (f"class in({_classes_sql()}) AND sale_date >= '{lo}-01-01T00:00:00' "
             f"AND sale_date < '{hi + 1}-01-01T00:00:00'")
    df = fetch(CFG["datasets"]["sales"], COLUMNS["sales"], where)
    save(df, RAW / "sales" / "sales.parquet", CFG["datasets"]["sales"], where)


def sold_pins() -> set[str]:
    s = pd.read_parquet(RAW / "sales" / "sales.parquet", columns=["pin"])
    return set(s["pin"].str.zfill(14))


def download_yearly(what: str, years: range) -> None:
    pins = sold_pins()
    pins10 = {p[:10] for p in pins}
    ds = CFG["datasets"][what]
    for y in years:
        out = RAW / what / f"{y}.parquet"
        if out.exists():
            print(f"skip {out.name} (exists)")
            continue
        where = year_where(y)
        if what in ("chars", "universe"):
            where += f" AND class in({_classes_sql()})"
        print(f"{what} {y}")
        df = fetch(ds, COLUMNS[what], where)
        # keep only parcels that appear in the sales file
        if "pin" in df.columns:
            df = df[df["pin"].str.zfill(14).isin(pins)]
        else:
            df = df[df["pin10"].str.zfill(10).isin(pins10)]
        save(df, out, ds, where + " [filtered to sold PINs]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["sales", "chars", "universe", "proximity"])
    ap.add_argument("--years", default=None, help="e.g. 2015-2026")
    a = ap.parse_args()
    if a.what == "sales":
        download_sales()
    else:
        lo, hi = (int(x) for x in (a.years or "2014-2026").split("-"))
        download_yearly(a.what, range(lo, hi + 1))


if __name__ == "__main__":
    main()
