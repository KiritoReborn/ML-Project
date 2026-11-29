# Leakage audit

Target: observed arm's-length sale price (modelled as log price). Setting: hedonic valuation at the
sale date. A feature is admitted only if its value was knowable on the sale date.

| Feature group | Examples | Decision | Reason / safeguard |
|---|---|---|---|
| Sale price & anything derived from it | `sale_price`, price per sqft of *this* sale | **Excluded** | This is the target or reconstructs it directly. |
| Assessed / market values (Assessor) | `Assessed Values` dataset, Board of Review values | **Excluded** (never downloaded) | Assessments are set by models trained on these same sales, often after the sale → target proxy. |
| Buyer / seller names, mortgage, transfer tax, deed doc number | `buyer_name`, `doc_no` | **Excluded** | Recorded at/after closing; privacy; transfer tax is a function of price. |
| Deed type / sale-validity flags | `deed_type`, `sale_filter_*` | **Used for filtering only**, not as model inputs | Describe the transaction, not the property; `flag_distressed` used only in error analysis. |
| Building characteristics | sqft, year built, rooms, baths, garage, basement, construction | **Included** | Assessor tax-year record for the sale year (state as of 1 Jan of that year); falls back to year−1. Never a later tax year. *Caveat:* records may be corrected after publication. |
| Property age | `age_at_sale = sale_year − year_built` | **Included** | Computed from sale date. |
| Parcel location | lat/lon, township, neighbourhood, municipality, school district, zip | **Included** | Fixed geography; parcel-universe record for sale year (or year−1). |
| Environmental / zoning-type flags | FEMA flood zone, First Street flood factor, airport noise, TIF/SSA/opportunity zone | **Included, with caveat** | Some layers are only available for recent years and are carried as the record for that tax year; documented as limitation. |
| Amenity distances | distance to CTA/Metra stop, park, lake, hospital, highway, etc. | **Included, with caveat** | Assessor proximity table per tax year (≤ sale year, fallback up to 2 years back). Data-year of some layers is newer than early sales (infrastructure is mostly static). |
| Neighbourhood market statistics | `nbhd_med_logp_12m`, `town_med_ppsf_12m`, sales counts, growth | **Included, leakage-safe** | Computed from sales in months [m−13, m−2] only (own sale, same-month and future sales excluded; 1-month recording-lag gap). History truncated at `history_end` = last training date (val run) or last validation date (test run); later sales reuse the last complete window before `history_end`, so they keep the most recent statistics that were known. |
| Previous sale of the same property | `prev_logp`, `months_since_prev_sale` | **Included, leakage-safe** | Only sales ≥ 30 days earlier and ≤ `history_end`. Repeat sales spanning train/test are reported. |
| Calendar / time | year, month, sin/cos, time index | **Included** | Known at sale date; captures inflation and seasonality. |
| Macro indicators | 30y mortgage rate, Case-Shiller Chicago, FHFA HPI, Cook unemployment, CPI, Fed funds | **Included, lagged** | Lagged by publication delay: weekly rate → previous month; monthly series → 2–3 months; FHFA quarterly → quarter ended ≥ 3 months before sale. Latest vintage values used (revision caveat). |
| Census ACS 5-year (optional) | tract income, owner share, poverty, education | **Included if available, lagged** | Vintage = sale year − 2 (released Dec of vintage+1). |
| Target encoding of high-cardinality areas | neighbourhood code | **Replaced** by the time-safe market statistics above; frequency encoding fit on training data only. | Avoids in-fold target leakage. |
| Preprocessing (imputation, scaling, PCA, encoders) | — | **Fit on training period only** | Implemented inside sklearn `Pipeline`. |
