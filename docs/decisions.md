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
  band of validation-period residuals.

## Prediction-time information rule
Every feature must be known on the sale date:
- Property characteristics: assessor tax-year record for the sale year (state as of 1 January).
- Neighbourhood market statistics: computed from **strictly earlier** sales (sale date < current
  sale date), never including the property's own sale.
- Macro series: lagged by their publication delay (see `src/data/external.py`).
- ACS 5-year census: vintage = sale year − 2 (release date rule).

## Target transformation
Sale prices are strongly right-skewed. Models are trained on `log(price)`;
predictions are back-transformed with `exp(·)` and multiplied by a smearing factor
(Duan 1983) estimated on the training residuals. Metrics are reported in **dollars and log scale**.

## Inflation
Prices are kept **nominal**. Market level is captured with time features (year, month) and
lagged price indices (FHFA HPI, Case-Shiller), plus prior-sale neighbourhood medians. Walk-forward
validation shows how performance decays in later periods. Deflating by HPI is discussed as an alternative.

## Splits
- Train: sales 2015-01-01 → 2022-12-31
- Validation (tuning, imputation choice, model selection): 2023
- Test (touched once, final reporting): 2024–2025
- Drift check: 2026 partial year
- Walk-forward: train ≤ Y, test Y+1 for Y = 2018…2024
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
About 377k cleaned sales fall in the 2015–2022 training period. Model tuning uses a 200k stratified
sample (sale year × township × single/multi-family × price decile), so every stratum keeps its
share and the price tails are not thinned. Validation, test and drift rows are never sampled.
The reason is compute: the grid covers 13 models, two of which (sklearn AdaBoost and
GradientBoosting) are single-threaded, on a 16 GB laptop. Final models are refit on the full
2015–2023 period. Walk-forward uses 150k training rows per year and the ablation a 60k
subsample; both are relative comparisons, where the sample size matters less.
`reports/metrics/split_summary.csv` lists the row counts per split.
