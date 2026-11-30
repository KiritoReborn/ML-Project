# Data sources, alignment and caveats

All files are downloaded by scripts (`src/data/`), and each is logged in `data/manifests/sources.csv`
with URL, query, UTC retrieval time, row count and SHA-256.

| # | Source | Publisher | Role | Join key / alignment | Licence / caveats |
|---|---|---|---|---|---|
| 1 | Assessor – Parcel Sales (`wvhk-k5uv`) | Cook County Assessor's Office (CCAO), Cook County Open Data portal | **Target** (sale price), sale date, deed type, validity filters | `pin` (14-digit, zero-padded) + `sale_date` | Open data. Recorded deeds (official registry). Buyer/seller names deliberately not downloaded. |
| 2 | Assessor – Residential Single & Multi-Family Improvement Characteristics (`x54s-btds`) | CCAO | Building size, age, rooms, baths, garage, basement, construction, condition | `pin` + tax year = sale year (fallback year−1; never later) | Open data. State as of 1 Jan of tax year; later corrections possible. Multi-building parcels aggregated. |
| 3 | Assessor – Parcel Universe (Historical) (`nj4t-kc8j`) | CCAO | Coordinates, township, neighbourhood, municipality, census tract, school districts, flood/noise, TIF/SSA, walkability | `pin` + tax year = sale year (fallback year−1) | Open data. Some layers (e.g. First Street flood factor) have a data year newer than early sales → documented limitation. |
| 4 | Assessor – Parcel Proximity (`ydue-e5u3`) | CCAO (derived from CTA, Metra, OSM, CMAP, FEMA…) | Distances to transit, parks, lake, hospitals, roads, schools; counts of nearby bus stops / foreclosures | `pin10` + year (2014–18, 2020, 2022, 2024 downloaded; fallback up to 2 years back) | Open data. Underlying amenity layers have their own data year; most infrastructure is static over 2015-2025. |
| 5 | FRED series MORTGAGE30US, CHXRSA, ATNHPIUS16984Q, ILCOOK1URN, FEDFUNDS | Federal Reserve Bank of St. Louis and contributing publishers | Macro context: mortgage rate, Chicago house-price indices, unemployment, policy rate | Sale month, with series-specific observation lags | Latest-vintage values. S&P requires prior written permission to reproduce the Chicago Case-Shiller index. [Publisher terms on FRED](https://fred.stlouisfed.org/series/CHXRSA#notes). |
| 6 | US Census ACS 5-year, tract level (optional) | US Census Bureau API | Income, owner share, poverty, education, rent, vacancy | `census_acs5_tract_geoid` + vintage = sale year − 2 | Public domain. API key required (free); pipeline runs without it. |

### Added for the assessment-enriched model (v2)
Downloaded 2026-11-29/30 by `python -m src.data.open_enrichment` into `data/raw/external/` (no account or key).
These four are not logged in `data/manifests/sources.csv`; the script holds each query.

| # | Source | Publisher | Rows kept | Role | Join key / alignment | Caveats |
|---|---|---|---:|---|---|---|
| 7 | [Assessor – Assessed Values](https://datacatalog.cookcountyil.gov/Property-Taxation/Assessor-Assessed-Values/uzyt-m557) (`uzyt-m557`), 2012–2026 | CCAO | about 400k per tax year | Earlier official valuation of the parcel | `pin` + tax year = sale year − 2 (10 × assessed value) | Latest published version of each year. |
| 8 | [Building Permits](https://www.chicago.gov/city/en/dataset/building_permits.html) (`ydr8-5enu`), from 2006 | City of Chicago | 854,069 | Renovation and construction history | First 10 PIN digits; issue date + 90 days | Chicago only; PIN lists are incomplete. |
| 9 | Building Violations (`22u3-xenr`), from 2010 | City of Chicago | 1,465,439 | Building condition and area upkeep | Coordinates (25 m and 250 m radius); date + 90 days | Chicago only. |
| 10 | [Assessor – Permits](https://catalog.data.gov/dataset/assessor-permits) (`6yjf-dfxs`), from 2018 | CCAO | 758,875 | Suburban permit history | First 10 PIN digits; used from July 2020 | Municipal reporting is uneven. |

### Other housing datasets that were tried
One LightGBM setting, chronological split, each dataset's own attributes
(`reports/metrics/v2_alternative_datasets.csv`, code `kaggle/v2_altdata.py`). This is a screening comparison: markets,
years and attributes differ, so the errors are not a like-for-like ranking.

| Dataset | Test sales | Attributes | Median abs. % error | MAE / median price | R² |
|---|---:|---:|---:|---:|---:|
| Connecticut sales, without town assessment | 31,183 (2024) | 7 | 20.0% | 0.42 | 0.55 |
| Connecticut sales, with town assessment | 31,183 (2024) | 8 | 11.1% | 0.20 | 0.86 |
| New York City sales | 41,921 (2025) | 17 | 17.6% | 0.47 | 0.55 |
| Philadelphia, latest sale per parcel | 11,212 (2026) | 34 | 26.5% | 0.43 | 0.51 |

Cook County stays. Connecticut reaches a lower percentage error only by leaning on the town's own valuation with
very few property attributes, which leaves little to analyse. The other two are clearly worse.

## Third-party layers and reuse terms
The county tables carry layers that originate elsewhere. Publisher pages were checked on 2026-11-30.
"Not verified" means no data licence was found or the page could not be read. It does not mean reuse is
allowed. The raw data is not in Git.

| Layer in model inputs | Originator | Terms found |
|---|---|---|
| Flood factor (`env_flood_fs_factor`) | First Street | Not verified: its [terms page](https://firststreet.org/terms-of-use) defers to MSCI terms of use |
| Walkability scores (`access_cmap_walk_*`) | CMAP | Not verified |
| Roads, water, parks and similar distances | OpenStreetMap among others | OSM data is [ODbL](https://www.openstreetmap.org/copyright): credit OpenStreetMap; share-alike on redistributed databases |
| Transit distances | CTA, Metra and Pace feeds | Not verified |
| Airport noise, traffic counts, schools | Public agencies, via the Assessor | Not verified |
| Chicago permits and violations (v2) | City of Chicago | Not verified (disclaimer page refused automated access) |
| Macro series (benchmark only) | FRED and its publishers | Series-specific; see [FRED terms](https://fred.stlouisfed.org/legal/) and row 5 above |

Attribution to show with any shared output: Cook County Assessor's Office; City of Chicago;
© OpenStreetMap contributors; FRED series with their original publishers. Before any use beyond
coursework, confirm the unverified terms or refit without those fields.

## Spatial alignment
Parcel coordinates (lat/lon, WGS84) come from the Parcel Universe; distances to the Chicago Loop are
great-circle (haversine). Proximity distances are pre-computed by the Assessor in the Illinois State
Plane projection (EPSG:3435, feet) and converted to km.

## Temporal alignment
Enrichments use tax years at or before the sale year. Macro values use observation lags and market
statistics use earlier recorded sale dates. Publication dates and revised vintages are discussed in
the [leakage audit](leakage_audit.md).

## Why Cook County (dataset justification)
- Official registry data (recorded deeds) maintained by a government assessor with public documentation.
- Persistent parcel ID (PIN) makes joins to building, location and proximity tables exact (no fuzzy address matching).
- Approximately 490k screened single-/multi-family sales in 2015–2025 in the prior snapshot.
  The county reports that some non-arm's-length sales may survive screening. [Parcel Sales metadata](https://datacatalog.cookcountyil.gov/api/views/wvhk-k5uv.json).
- The prepared Kaggle input has no ACS columns. The feature registry records the building,
  location, amenity, macro, calendar and market-history coverage available in this snapshot.
