# Leakage audit

The target is the observed price of screened residential sales, modelled as log price. Screening
can retain non-arm's-length transactions. The recorded sale date is the historical valuation
timestamp. The checks below constrain recorded dates and tax years. Actual availability can differ.

| Feature group | Examples | Decision | Reason / safeguard |
|---|---|---|---|
| Sale price & anything derived from it | `sale_price`, price per sqft of *this* sale | **Excluded** | This is the target or reconstructs it directly. |
| Assessed values (Assessor) | `Assessed Values` dataset, Board of Review values | **Excluded from the benchmark and hybrid-v1.** Used by the v2 model with a two-year lag (see below) | An assessment for the sale year or the year before can be set after the sale or draw on it, which makes it a target proxy. |
| Buyer / seller names, mortgage, transfer tax, deed doc number | `buyer_name`, `doc_no` | **Excluded** | Recorded at/after closing; privacy; transfer tax is a function of price. |
| Deed type / sale-validity flags | `deed_type`, `sale_filter_*` | **Used for filtering only**, not as model inputs | Describe the transaction, not the property; `flag_distressed` used only in error analysis. |
| Building characteristics | sqft, year built, rooms, baths, garage, basement, construction | **Included** | Assessor tax-year record for the sale year, falling back to year−1. Within-year corrections can arrive later. |
| Property age | `age_at_sale = sale_year − year_built` | **Included** | Computed from sale date. |
| Parcel location | lat/lon, township, neighbourhood, municipality, school district, zip | **Included** | Fixed geography; parcel-universe record for sale year (or year−1). |
| Environmental / zoning-type flags | FEMA flood zone, First Street flood factor, airport noise, TIF/SSA/opportunity zone | **Included, with caveat** | Missing hazard values remain unknown. A blank district code means "not a member" when that year's records carry the layer, otherwise unknown. Layer publication dates may differ from tax years. |
| Amenity distances | distance to CTA/Metra stop, park, lake, hospital, highway, etc. | **Included, with caveat** | Assessor proximity table per tax year (≤ sale year, fallback up to 2 years back). Data-year of some layers is newer than early sales (infrastructure is mostly static). |
| Neighbourhood market statistics | `nbhd_med_logp_12m`, `town_med_ppsf_12m`, sales counts, growth | **Included, date-filtered** | Recorded sales in months [m−13, m−2], with a December 31, 2022 cutoff for tuning and June 30, 2023 cutoff for calibration and testing. Sales after a cutoff reuse the last window ending at that cutoff. |
| Rolling market history (served blend) | `nbhd_med_logp_12m`, `prev_logp` in `src/models/hybrid_history.py` | **Included, date-filtered** | Each sale counts as available 90 days after its recorded date. Area windows use completed months of availability before the valuation month, and a previous sale must be available strictly before the valuation date, so a sale never enters its own features. Development folds rebuild history at each fold end. Test scores are reported both with history updating through 2024–25 and with history frozen at June 2023, the strict training-data-only reading. |
| Previous sale of the same property | `prev_logp`, `months_since_prev_sale` | **Included, date-filtered** | Same PIN, at least 30 days earlier and within the applicable history cutoff. |
| Calendar / time | year, month, sin/cos, time index | **Included** | Known at sale date; captures inflation and seasonality. |
| Macro indicators | 30y mortgage rate, Case-Shiller Chicago, FHFA HPI, Cook unemployment, Fed funds | **Included, lagged** | Previous month for the mortgage and Fed funds rates, two months for unemployment, three for Case-Shiller, and latest FHFA quarter ending at least three months before sale month. CPI level and change are excluded. |
| Census ACS 5-year (optional) | tract income, owner share, poverty, education | **Included if available** | Uses the sale year minus two. Release dates and tract-vintage compatibility remain unverified. |
| Encoding of high-cardinality areas | neighbourhood code | **Frequency encoding** | Frequencies use fitting rows. Market statistics are constructed separately with the recorded-date cutoffs above. |
| Preprocessing (imputation, scaling, PCA, encoders) | — | **Fit on fitting rows only** | Implemented inside sklearn `Pipeline`. Final fit uses sampled 2015–22 and January–June 2023. |

## Assessment-enriched model (v2)

Code: `src/features/enrich.py`. Frozen-history runs apply the June 2023 freeze to every source below.

| Feature group | Decision | Safeguard | What it does not rule out |
|---|---|---|---|
| Board-certified assessed value | **Included** (`av_strict`, `av2_strict`) | Tax year = sale year − 2. Compared with recently sold neighbours on the same tax year. | The portal holds the latest version of each year's value, so later corrections can enter. The Assessor's own models are fitted on earlier sales, so v2 partly builds on the county's valuation. |
| Mailed assessed value, sale year − 1 | **Excluded from the headline v2 blend** (`av_recent`, `av2_recent`) | Tried and reported separately in `reports/metrics/v2_dev_members_recent.csv` | It can be mailed after an early-year sale. |
| Earlier sales on the block and nearby | **Included** | A sale counts 90 days after its recorded date; the parcel's own sales are removed from block and nearest-neighbour medians. | Recording and publication delays longer than 90 days. |
| Chicago permits and violations | **Included** | Available 90 days after the issue or inspection date. | Back-filled or edited records. Chicago only. |
| Cook County permits | **Included for suburban parcels** | Issue date plus 90 days; used from July 2020, when usable coverage starts. | Municipal reporting is uneven and can arrive late. |
| Prior deed type and distress flag | **Included for earlier sales only** | Read from sales already available at the valuation date, never from the sale being valued. | — |

## When sales become visible

The assignment asks that every input be available at prediction time. The county's Parcel Sales table
has no publication date, and its description says many records appear months after recording
([dataset page](https://datacatalog.cookcountyil.gov/d/wvhk-k5uv)). The only stamp is the portal's
row-creation time, which starts in 2025, so availability for 2015–23 sales cannot be recovered.

For sales dated November 2025 to April 2026 (33,950 rows, checked 2026-11-30), the share whose current
row existed within 90 days of the sale was **57%**; within 180 days 87%; within 270 days 97%
(`python -m src.analysis.publication_lag`, monthly table in `reports/metrics/sales_publication_lag.csv`).
Earlier months in the table mostly reflect the portal's first load, so they are not used here.
A reloaded row gets a new stamp, so true first publication can be earlier. Even so, 90 days is not a
verified delay. Consequences:

- **Frozen history is the primary result.** It uses training-period sales only.
- Rolling results (the app's valuations and v2's rolling rows) are a scenario that assumes 90 days.
- The benchmark's sale-date history rule has the same gap. Its scores are a retrospective backtest.

## Remaining limitations

Historical comparables use all eligible earlier recorded sales, including the 2014 warm-up
and parcels outside the stratified estimator sample. Sampling limits the rows used to fit
model parameters. It does not limit the historical transactions a valuer could look up.

- **Source vintage (data #1).** CPI was removed because its lag could select values before
  publication. Remaining macro lags approximate release timing using the latest available
  observations. Historical revisions can introduce information unavailable on the recorded sale date.
- **Sale publication delays (data #2).** A deed dated before the cutoff can reach the county data
  months later. The pipeline uses recorded dates for comparables and previous sales. The backtest
  is retrospective because historical source availability is unverified.
- **Tax-year layers (data #3).** A same-year assessment update or parcel layer can arrive after
  the valuation date. Tax-year cutoffs provide no guarantee about publication or layer data year.
- **Repeat PINs and frozen history (data #5).** The same PIN may appear in several splits. In the benchmark the
  results describe a mixture of previously observed and unseen properties. With the final cutoff
  of June 2023, later sales carry forward the window ending then, so neighbourhood statistics grow
  stale in 2024–26 and are expected to lag the market. A pre-cutoff previous sale can still be
  available.
- **Previous-sale comparison (data #6).** `nbhd_rel_prev` subtracts the neighbourhood log-price
  median for the current valuation window from the parcel's previous log sale price. The window
  may include transactions that occurred after the previous sale.
- **Serving inputs (model #2).** The served blend looks up market history as of the valuation
  date, up to the bundle snapshot of November 25, 2026, with the 90-day availability lag. The app
  uses neighbourhood profiles from the three years ending June 2023 for building defaults only.
  The earlier benchmark and compact models use the frozen June 2023 history described above, and
  their offline scores describe that fixed-history setting. The comparable-sales display can show
  records the model's history excludes.
- **Spatial validation (model #7).** Each of the five township folds rebuilds price history
  from fitting rows and purges fitting records for parcels also found in validation. Market
  statistics use the 90-day recording lag. The folds mix development years, so they measure
  geographic transfer within that period. The chronological experiments measure transfer over time.
- **Interpretation (model #8).** Permutation, PDP and ICE can vary engineered variables
  independently of their source variables. Summed single-feature permutation scores do not
  estimate joint effects. Feature selection rankings use fitting rows. SHAP explains the
  transformed model in log-price units, and the app's SHAP base excludes smearing.
