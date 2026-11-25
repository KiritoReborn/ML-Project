# Design decisions

## Prediction task
- **Primary task — regression:** predict the observed sale price of a residential (single-family /
  small multi-family) property in Cook County, IL, **at the moment of sale** (hedonic valuation setting,
  not a forward-looking forecast).
- **Secondary task — classification:** predict whether a sale is in the **top price quartile**
  (threshold = 75th percentile of training-period prices, held fixed). Compared two ways:
  (a) derived from the regression prediction, (b) direct classifiers (DT, RF, boosting).
- **Discrepancy detection:** a sale is flagged *potentially over-valued* (observed ≫ predicted) or
  *under-valued* (observed ≪ predicted) when its log-residual lies outside the 5th–95th percentile
  band of separate calibration-period residuals from the saved final model.

## Prediction-time information rule
The historical valuation uses the sale date as its reference timestamp. Source availability
assumptions and limitations are documented in [the leakage audit](leakage_audit.md).
- Property characteristics: assessor tax-year record from the sale year or earlier.
- Neighbourhood market statistics: computed from **strictly earlier** sales (sale date < current
  sale date), never including the property's own sale.
- Macro series: series-specific observation lags applied to the latest available revisions.
- ACS 5-year census (optional): vintage = sale year − 2.

## Target transformation
Sale prices are strongly right-skewed. Models are trained on `log(price)`;
predictions are back-transformed with `exp(·)`. For fitted regressions the dollar estimate uses a
smearing factor (Duan 1983) estimated on fitting residuals. The county and neighbourhood median
baselines use a factor of exactly 1 to preserve their raw predictions.

## Inflation
Prices are kept **nominal**. Market level is captured with time features (year, month) and
lagged price indices (FHFA HPI, Case-Shiller), plus prior-sale neighbourhood medians. Walk-forward
validation shows how performance decays in later periods. Deflating by HPI is discussed as an alternative.

## Splits
- Train: sales 2015-01-01 → 2022-12-31
- Validation (tuning, imputation comparison, model selection): January–June 2023
- Interval calibration: July–December 2023, using the saved final fit
- Test (touched once, final reporting): 2024–2025
- Drift check: 2026 partial year
- Development walk-forward: train through Y−1 and score on Y, for Y = 2018…2022 (quick mode: 2022)
- Spatial: GroupKFold by township on the training period (new-neighbourhood generalisation)

## Scope
Condominiums (class 299) are excluded because the assessor characteristic data for condos is a
different, much sparser table; mixing them would change the problem. This is stated as a limitation.

## Location and proximity years
The Socrata API cannot filter server-side to the ~400k sold parcels, so each year of the parcel
universe / proximity tables means pulling the full county (~1.1M rows) and filtering locally; on the
county server that was 10–25 min per year with frequent timeouts.
- Parcel universe: 2014–2025 downloaded. 2026 sales (drift check only) use the 2025 record.
- Parcel proximity: 2014–2018, 2020, 2022, 2024 downloaded. Each sale takes the latest available
  year ≤ sale year, at most 2 years back (2019 → 2018, 2021 → 2020, 2023 → 2022, 2025–26 → 2024).
  Distances to the lake, transit, roads and parks change very little year to year, and using an
  earlier year never leaks future information. `prox_year_used` records which year was used.

## Sampling and compute
About 377k cleaned sales fell in 2015–2022 in the earlier funnel. Model tuning uses up to 100,000
stratified training rows (20,000 in quick mode). Strata combine sale year, township,
single/multi-family and price decile. Allocation is approximately proportional, with at least one
row per stratum when the budget permits. All validation, calibration, test and drift rows are kept.
The reason is compute: the grid covers 13 models, two of which (sklearn AdaBoost and
GradientBoosting) are single-threaded, on a 16 GB laptop. Final models refit on the same
2015–2022 sample plus all January–June 2023 rows. The calibration and test tables share a market
history cutoff of June 30, 2023. Walk-forward uses at most 100,000 stratified fitting rows per
fold (20,000 in quick mode), and ablation uses up to 60,000 training rows.
`reports/metrics/split_summary.csv` records split counts, `train_sample_shares.csv` records
original and sampled shares, and `benchmark_test.csv` records exact final fitting counts.
