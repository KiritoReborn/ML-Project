### Data
- **Sales:** Cook County Assessor *Parcel Sales* (recorded deeds), single-family and small multi-family
  classes (202–212, 234, 278, 295). Condominiums are out of scope.
- **Property details:** Assessor residential characteristics for the tax year of the sale.
- **Location:** Assessor parcel universe (coordinates, township, neighbourhood, school district, flood/noise
  layers) and parcel proximity table (distances to CTA/Metra, lake, roads, etc.).
- **Market context:** FRED – 30-year mortgage rate, Case-Shiller Chicago, FHFA Chicago HPI, Cook County
  unemployment and Fed funds. Observation lags approximate availability, using the latest revisions.

### Cleaning
Sales below $10,000, non-warranty deeds (quit-claim, executor…), multi-parcel sales, duplicate recordings and
land-only sales are removed. Extreme prices and distressed sales (judicial / special-warranty deeds) are kept
and flagged. Screening can retain non-arm's-length transactions.

### Model
- Target: log(sale price). Fitted regressions use a smearing correction. Median baselines use their
  raw back-transformed predictions.
- Tune on a stratified sample of up to 100,000 sales from 2015–2022 and validate on January–June 2023.
  Refit using that sample and January–June 2023. Test on 2024–2025 and check drift in partial 2026.
- Neighbourhood statistics only use sales recorded at least one full month before the valuation month.

### Price range
The nominal 90% range uses the 5th and 95th percentiles of July–December 2023 log residuals from the
same fitted model used for testing and serving. Sparse predicted-price buckets use pooled residuals.
The table below gives empirical coverage and median width on 2024–25 sales.

### Limitations
- Characteristics are the assessor's records, not an inspection; renovations and interior condition are
  mostly invisible to the model.
- Some location layers (flood, amenity distances) are only published for recent years and are treated as
  static.
- Prices are nominal; valuations far outside 2015–2026 are not supported.
- App inputs use recent neighbourhood profiles and more recent market history than the fixed
  benchmark. Test coverage describes the offline evaluation.
- Comparable sales are shown with coordinates rounded to ~100 m.
