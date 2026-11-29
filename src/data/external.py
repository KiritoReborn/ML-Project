"""Download FRED macro series and (optionally) ACS 5-year tract data.

Publication lags applied later in build_dataset.join_macro / join_acs:
  weekly mortgage rate -> previous month's mean
  monthly series       -> 2-3 months back
  FHFA quarterly HPI   -> last quarter that ended >= 3 months before the sale month
  ACS 5-year vintage   -> sale year - 2
"""
from __future__ import annotations

import io
import os
import time

import pandas as pd
import requests

from src.config import RAW
from src.data.download import save

FRED_SERIES = {
    "MORTGAGE30US": "30-year fixed mortgage rate, weekly (Freddie Mac PMMS)",
    "ATNHPIUS16984Q": "FHFA all-transactions HPI, Chicago-Naperville-Elgin MSA, quarterly",
    "CHXRSA": "S&P CoreLogic Case-Shiller Chicago home price index, SA, monthly",
    "ILCOOK1URN": "Unemployment rate, Cook County IL, monthly NSA",
    "CPIAUCSL": "CPI all urban consumers, monthly SA",
    "FEDFUNDS": "Effective federal funds rate, monthly",
}

ACS_VARS = {
    "B01003_001E": "acs_population",
    "B19013_001E": "acs_median_hh_income",
    "B01002_001E": "acs_median_age",
    "B25003_001E": "acs_tenure_total",
    "B25003_002E": "acs_owner_occupied",
    "B25002_001E": "acs_housing_units",
    "B25002_003E": "acs_vacant_units",
    "B17001_001E": "acs_poverty_universe",
    "B17001_002E": "acs_below_poverty",
    "B15003_001E": "acs_edu_universe",
    "B15003_022E": "acs_bachelors",
    "B25064_001E": "acs_median_gross_rent",
    "B25035_001E": "acs_median_year_built",
    "B25010_001E": "acs_avg_household_size",
    "B08303_001E": "acs_commuters",
    "B08303_013E": "acs_commute_90plus",
}
ACS_VINTAGES = range(2013, 2024)  # sale years 2015..2025 use vintage year-2


def fred() -> None:
    frames = []
    for sid, desc in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "value"]
        df["series"] = sid
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        frames.append(df)
        print(f"FRED {sid}: {len(df)} obs ({desc})")
        time.sleep(1)
    out = pd.concat(frames, ignore_index=True)
    save(out, RAW / "macro" / "fred.parquet", "FRED:" + ",".join(FRED_SERIES),
         "full history", url="https://fred.stlouisfed.org/graph/fredgraph.csv",
         licence="FRED public data; Freddie Mac/FHFA/BLS/S&P series - cite source, check S&P terms")


def acs() -> None:
    """Requires a free Census API key in env var CENSUS_API_KEY
    (sign up: https://api.census.gov/data/key_signup.html)."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        print("CENSUS_API_KEY not set - skipping ACS download (pipeline runs without ACS features)")
        return
    frames = []
    for v in ACS_VINTAGES:
        url = f"https://api.census.gov/data/{v}/acs/acs5"
        params = {"get": ",".join(ACS_VARS), "for": "tract:*", "in": "state:17 county:031",
                  "key": key}
        r = requests.get(url, params=params, timeout=120)
        r.raise_for_status()
        rows = r.json()
        df = pd.DataFrame(rows[1:], columns=rows[0]).rename(columns=ACS_VARS)
        df["tract_geoid"] = df["state"] + df["county"] + df["tract"]
        df["acs_vintage"] = v
        frames.append(df.drop(columns=["state", "county", "tract"]))
        print(f"ACS {v}: {len(df)} tracts")
        time.sleep(1)
    out = pd.concat(frames, ignore_index=True)
    save(out, RAW / "acs" / "acs5_tracts.parquet", "census.gov ACS5",
         "Cook County tracts, vintages 2013-2023", url="https://api.census.gov/data/{v}/acs/acs5",
         licence="US Census Bureau public domain")


if __name__ == "__main__":
    import sys
    if "--acs-only" not in sys.argv:
        fred()
    acs()
