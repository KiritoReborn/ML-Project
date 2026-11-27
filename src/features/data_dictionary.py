"""Data dictionary for every model feature: meaning, unit, source and as-of rule.

    python -m src.features.data_dictionary   ->  docs/data_dictionary.csv
"""
from __future__ import annotations

import re

import pandas as pd

from src.config import DOCS, PROCESSED

SOURCE = {
    "building": "Assessor residential characteristics (x54s-btds)",
    "location": "Assessor parcel universe (nj4t-kc8j)",
    "amenity_distance": "Assessor parcel proximity (ydue-e5u3)",
    "temporal": "sale date",
    "market_history": "Assessor parcel sales (wvhk-k5uv), prior sales only",
    "macro": "FRED",
    "census": "US Census ACS 5-year",
}
AS_OF = {
    "building": "tax year = sale year (fallback: year before)",
    "location": "tax year = sale year (fallback: year before)",
    "amenity_distance": "latest year <= sale year, at most 2 years back",
    "temporal": "sale date",
    "market_history": "sales in months m-13..m-2, recorded before the history cut-off; carried forward after it",
    "macro": "series-specific observation lag; latest available revision",
    "census": "ACS vintage = sale year - 2",
}
# (pattern, description, unit) - first match wins
RULES = [
    (r"^char_yrblt$", "year built", "year"),
    (r"^age_at_sale$", "building age at sale", "years"),
    (r"^age_sq$", "age squared", "years^2"),
    (r"^char_bldg_sf$", "building living area", "sq ft"),
    (r"^char_land_sf$", "land area", "sq ft"),
    (r"^log_(bldg|land)_sf$", "log of area", "log sq ft"),
    (r"^char_(beds|rooms|fbath|hbath|frpl)$", "count of beds / rooms / full baths / half baths / fireplaces", "count"),
    (r"^baths_total$", "full baths + 0.5 x half baths", "count"),
    (r"^char_ncu$", "number of commercial units", "count"),
    (r"^n_cards$", "number of building cards on the parcel", "count"),
    (r"^bldg_to_land_ratio$", "building area / land area", "ratio"),
    (r"^sqft_per_room$", "building area per room", "sq ft"),
    (r"^prox_num_foreclosure_per_1000", "foreclosures per 1,000 parcels within half a mile, past 5 years", "rate"),
    (r"_per_", "ratio of the two counts", "ratio"),
    (r"^miss_", "1 if the underlying characteristic was missing or implausible", "0/1"),
    (r"^(is_|in_|has_|pin_is_|flood_|ohare_)", "indicator", "0/1"),
    (r"^char_", "assessor characteristic code", "category"),
    (r"^class$", "assessor property class (202-212, 234, 278, 295)", "category"),
    (r"^(lat|lon)$", "parcel centroid", "degrees (WGS84)"),
    (r"^dist_loop_km$", "great-circle distance to the Chicago Loop", "km"),
    (r"^bearing_loop$", "bearing from the Loop", "degrees"),
    (r"^prox_num_", "count within half a mile", "count"),
    (r"^prox_.*_km$", "distance to nearest amenity", "km"),
    (r"^prox_.*traffic$", "average daily traffic on the nearest road", "vehicles/day"),
    (r"^prox_airport_dnl", "airport noise level", "dB DNL"),
    (r"^prox_", "proximity measure", "as published"),
    (r"^env_flood_fs_factor$", "First Street flood factor", "1-10"),
    (r"^env_airport_noise_dnl$", "airport noise level", "dB DNL"),
    (r"^access_cmap_walk", "CMAP walkability score", "score"),
    (r"^sale_year$", "calendar year of sale", "year"),
    (r"^sale_(month|quarter)$", "month / quarter of sale", "1-12 / 1-4"),
    (r"^month_(sin|cos)$", "cyclical month encoding", "-1..1"),
    (r"^time_index_months$", "months since Jan 2014", "months"),
    (r"^prev_logp$", "log price of this parcel's previous sale (>= 30 days earlier)", "log USD"),
    (r"_n_\d+m$", "number of prior sales in the window", "count"),
    (r"logp", "log sale price statistic over the window", "log USD"),
    (r"ppsf", "median price per sq ft over the window", "USD / sq ft"),
    (r"growth", "change in median log price over the window", "log points"),
    (r"^months_since_prev_sale$", "months since this parcel's previous sale", "months"),
    (r"^nbhd_rel_prev$", "previous log sale price minus neighbourhood median log price in the current valuation window", "log points"),
    (r"^macro_.*_chg(12m|4q)$", "change over the previous 12 months / 4 quarters", "same unit as level"),
    (r"^macro_mortgage", "30-year fixed mortgage rate", "percent"),
    (r"^macro_.*unemp", "Cook County unemployment rate", "percent"),
    (r"^macro_fed", "effective federal funds rate", "percent"),
    (r"^macro_", "house price index level", "index"),
    (r"^acs_", "census tract statistic", "as published"),
]


def describe(feature: str, group: str, ftype: str) -> tuple[str, str]:
    for pat, desc, unit in RULES:
        if re.search(pat, feature):
            return desc, unit
    return ("category" if ftype == "categorical" else group.replace("_", " ")), \
        ("category" if ftype == "categorical" else "")


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(PROCESSED / "feature_registry.csv")
    reg[["description", "unit"]] = [describe(f, g, t) for f, g, t in reg[["feature", "group", "type"]].values]
    reg["source"] = reg["group"].map(SOURCE)
    reg["as_of"] = reg["group"].map(AS_OF)
    reg.loc[reg["feature"].isin(["prev_logp", "months_since_prev_sale", "has_prev_sale"]), "as_of"] = (
        "same-parcel sale at least 30 days earlier and within the history cutoff")
    reg.loc[reg["feature"] == "nbhd_rel_prev", "as_of"] = (
        "same-parcel prior sale (at least 30 days earlier) and current m-13..m-2 area window; both within history cutoff")
    cols = ["feature", "group", "type", "description", "unit", "source", "as_of",
            "missing_pct", "n_unique", "high_cardinality", "use"]
    reg[cols].to_csv(DOCS / "data_dictionary.csv", index=False)
    print(f"data dictionary: {len(reg)} features -> {DOCS / 'data_dictionary.csv'}")


if __name__ == "__main__":
    main()
