# Design decisions

## Prediction task
- **Primary task — regression:** predict the observed sale price of a residential (single-family /
  small multi-family) property **at the moment of sale** (hedonic valuation setting,
  not a forward-looking forecast).
- **Secondary task — classification:** predict whether a sale is in the **top price quartile**
  (threshold = 75th percentile of the final fitting rows (stratified training sample plus January-June 2023), held fixed). Compared two ways:
  (a) derived from the regression prediction, (b) direct classifiers (logistic regression, decision tree, random forest, XGBoost and LightGBM).
- **Discrepancy detection:** a sale is flagged *potentially over-valued* (observed ≫ predicted) or
  *under-valued* (observed ≪ predicted) when its log-residual lies outside the 5th–95th percentile
  band of separate calibration-period residuals from the saved final model.

## Prediction-time information rule
The historical valuation uses the sale date as its reference timestamp. Source availability
assumptions and limitations are documented in [the leakage audit](leakage_audit.md).
- Property characteristics: assessor tax-year record from the sale year or earlier.
- Neighbourhood market statistics: computed from **strictly earlier** sales (sale date < current
  sale date), never including the property's own sale.
- Macro series (benchmark only): series-specific observation lags applied to the latest available revisions.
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
- Test: 2024–2025. Not used for tuning or selection inside a run, but earlier project versions had
  already reported on it, so it is not a fresh holdout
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
The reason is compute. The benchmark covers 13 models, including the single-threaded AdaBoost
and GradientBoosting, on a 16 GB laptop. LightGBM, XGBoost and HistGradientBoosting use budgets of
10, 5 and 5 squared-loss or sampled configurations respectively (plus one absolute-loss candidate for XGBoost, HistGradientBoosting and CatBoost), each with a reference configuration and a seeded sample
of the search space. HistGradientBoosting varies feature subsampling. The other two can vary row
subsampling. The histogram boosters use fixed iteration budgets and validation dollar MAE selects
the settings. Quick mode tries squared and absolute log loss for the four tunable boosters and one setting for each other model. Final models refit on the same
2015–2022 sample plus all January–June 2023 rows. The calibration and test tables share a market
history cutoff of June 30, 2023; later sales carry forward the last window ending at the cutoff, so
every market statistic uses only pre-cutoff sales. The served blend uses rolling history instead (see Served model). Walk-forward uses at most 100,000 stratified fitting rows per
fold (20,000 in quick mode), and ablation uses up to 60,000 training rows.
`reports/metrics/split_summary.csv` records split counts, `train_sample_shares.csv` records
original and sampled shares, and `benchmark_test.csv` records exact final fitting counts.

## Robust loss and published-index offset (historical experiments)

Absolute log loss is a LightGBM candidate. Two overlapping development folds ending at the 2020 and 2019 cutoffs reduced dollar MAE by $3,616 (4.35%) and $4,494 (5.83%) respectively in the matched 800-tree experiment. The full search includes that absolute-loss configuration. The ordinary January-June 2023 validation rule selects the setting. XGBoost, CatBoost and HistGradientBoosting each also get one absolute-loss candidate: in a second trial on the same two development folds, absolute loss beat squared loss on MAE and MdAPE in all eight half-year periods for all four boosters (`research_notes/kaggle_extra/`). [Development experiments](../reports/Development%20experiments.md)

The published-index offset was later tested in the hybrid study. Absolute-loss LightGBM with an
offset from 21 original Case-Shiller releases (`src/data/hpi_releases.py`, each applied from the month
after publication) scored $80,206 pooled development MAE against $72,306 without it, so the served
model keeps nominal prices with time and market-history features. [Hybrid leaderboard](../reports/metrics/hybrid_v1/leaderboard.csv)

## Served model

The benchmark above compares the prescribed models on one sampled fit with history frozen at June 30,
2023. The app serves a separate hybrid fit: an equal-weight blend of tuned CatBoost, LightGBM and tuned
XGBoost on all 396,105 eligible sales to June 2023 and 102 inputs. The app updates market history as of
the valuation date with an assumed 90-day availability lag. The blend was chosen on the 2022 and January–June 2023
development folds, and its tuning used the 2022 fold only. Its primary 2024–25 MAE, with history frozen
at June 2023, is $90,218. The rolling 90-day scenario scores $80,493. The
[blend study](../reports/hybrid_improvement.md) is a historical record and quotes the earlier GPU fit
($90,166 and $80,357).

### Why the served inputs differ from the benchmark
| Model | Original inputs | FRED macro | ACS |
|---|---:|---|---|
| Benchmark (13 models) | 137 | yes, lagged latest revisions | none in this snapshot |
| Served blend | 102 | no | no |

The served inventory starts from a candidate list that leaves out the whole macro group
(`src/models/compact.py`), because only revised values are held and their availability on past sale
dates cannot be shown. It also drops fields that are unavailable or redundant at serving time.
On the January–June 2023 fold, removing macro inputs from the benchmark changed the MAE of Random
Forest, HistGradientBoosting, XGBoost, LightGBM and CatBoost by between −$492 and +$295, so their
comparison does not rest on those inputs. Ridge, Lasso and Gradient Boosting lose $1,600–2,200 without them
(`reports/metrics/ablation.csv`).

## Data checks and correlated inputs

The feature stage compares successive sales of the same parcel before cleaning. It flags a change in positive recorded floor area within 5% of the square-foot/square-metre factor (10.7639 in either direction), and a coordinate displacement greater than 1 km. The year-by-year eligible and flagged counts are in `reports/metrics/parcel_consistency_checks.csv`. These are review flags. Construction, subdivision and centroid corrections can change either measure. Stable errors and parcels with a single observation can escape detection. Unpaired or out-of-bounds coordinates and implausible building measurements become missing. The screens alone do not establish a conversion or justify deleting a sale.

Core OLS coefficients can change markedly when size, bedrooms and baths convey similar information. Ridge and the L2 logistic classifier shrink coefficients across substitutes. Lasso can select one substitute and drop another across samples. PCA centers the encoded matrix, whose numeric columns have been standardized, and rotates it into orthogonal components and can discard price-relevant low-variance directions. A decision tree can choose either of two similar splits. Random forests spread splits and importance across substitutes, and AdaBoost, gradient boosting, histogram boosting, XGBoost, LightGBM and CatBoost can use a substitute in a later tree. Their predictions can remain stable while individual feature rankings change. The same issues apply to direct tree classifiers. The global and neighbourhood medians fit no coefficient vector. See the training correlation plot, VIF table and the paired PCA results.

B, C and E are the three marked analyses. The evidence includes price maps and high-value prediction panels, costs for all regressors and direct classifiers, and segment errors including confusion counts for both price-band approaches. A and F are supporting experiments. The results digest uses the current run's metrics.
