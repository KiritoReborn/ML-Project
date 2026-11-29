### Data
- **Sales:** Cook County Assessor *Parcel Sales* (recorded deeds), single-family and small multi-family
  classes (202–212, 234, 278, 295). Condominiums are out of scope.
- **Property details:** Assessor residential characteristics for the tax year of the sale.
- **Location:** Assessor parcel universe (coordinates, township, neighbourhood, school district, flood/noise
  layers) and parcel proximity table (distances to CTA/Metra, lake, roads, etc.).
- **Market context:** FRED – 30-year mortgage rate, Case-Shiller Chicago, FHFA Chicago HPI, Cook County
  unemployment, CPI, Fed funds – each lagged by its publication delay.

### Cleaning
Sales below $10,000, non-warranty deeds (quit-claim, executor…), multi-parcel sales, duplicate recordings and
land-only sales are removed. Extreme prices and distressed sales (judicial / special-warranty deeds) are kept
and flagged.

### Model
- Target: log(sale price); predictions are converted back to dollars with a smearing correction.
- Train 2015–2022, validation 2023 (tuning and interval calibration), test 2024–2025, 2026 as drift check.
  The deployed models were refit on 2015–2023.
- Neighbourhood statistics only use sales recorded at least one full month before the valuation month.

### Price range
The 90% range is the 5th–95th percentile of 2023 validation errors for homes with a similar predicted
price. Its actual coverage on 2024–25 sales is shown below.

### Limitations
- Characteristics are the assessor's records, not an inspection; renovations and interior condition are
  mostly invisible to the model.
- Some location layers (flood, amenity distances) are only published for recent years and are treated as
  static.
- Prices are nominal; valuations far outside 2015–2026 are not supported.
- Comparable sales are shown with coordinates rounded to ~100 m.
