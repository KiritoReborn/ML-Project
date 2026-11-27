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
