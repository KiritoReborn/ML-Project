# Historical 50-feature Cook County valuation model

The previous production LightGBM used **50 of the 137 original predictors** available in the prepared Cook County tables. Every selected predictor increased held-out log MAE when permuted in both selection years. On 73,756 sales in 2024–25, the compact model's MAE was **$94,899**, within **$58 (0.061%)** of the full model and **38.0% below** the neighborhood-median baseline. The assignment's dataset requirement concerns features available for modeling, and the full 137-feature comparison uses that inventory. See the faculty brief, *Topic7 Real Estate Prices*, pp. 1, 3 and 6.

## Feature selection and fitting

| Stage | Fitting transactions | Evaluation |
|---|---|---|
| Screen original predictors | 100,000 sales sampled through 2019 and again through 2020 | Two separate 4,000-row samples from 2020 and 2021 |
| Compare model capacity and objective | 100,000 sales sampled through December 2021 | All 46,986 sales in 2022 |
| Check the fixed configurations | 100,000 sales sampled through December 2022 | All 19,110 sales in January–June 2023 |
| Final fit | 100,000 sampled 2015–22 sales plus all 19,110 January–June 2023 sales | July–December 2023 calibration, 2024–25 test and partial-2026 drift |

The fit sample preserves year, township, property group and price-decile proportions using the project's stratified sampler. All three models use the same fitting and evaluation rows in the paired comparisons. The screening estimator was a medium-size LightGBM with absolute loss on log price, following the earlier loss comparison. Screening ranked original columns by the number of positive folds and then the mean increase in log MAE after shuffling each column twice. Each screening and tuning fold used freshly fitted preprocessing and replayed its held-out neighborhood, township and previous-parcel features with transaction history frozen at the fit cutoff. Replay uses eligible prepared transactions outside the estimator sample as history. The prepared tables begin in 2015, so the replayed folds can omit same-parcel sales last observed in the 2014 warm-up. The main validation and final prepared tables incorporate that warm-up and use cutoff dates in December 2022 and June 2023, respectively. [Development experiments](Development%20experiments.md), [leakage audit](../docs/leakage_audit.md)

Of 116 eligible compact candidates, the final 50 comprised 23 building, 14 amenity distance, seven transaction history, five location and one calendar predictor. The screen excluded ten revision-prone macro series, four assessor fields unavailable from the app's input and lookup data, and seven redundant transforms. The full comparator retained all 137 registry fields and therefore includes the legacy macro revision caveat. Correlated predictors can share or split permutation importance. The measured increases reflect this estimator and its held-out samples. [Selected feature manifest](metrics/compact_50/compact_features.csv), [candidate rankings](metrics/compact_50/compact_ranking.csv)

Both model sizes selected the 800-tree absolute-log-loss configuration with up to 127 leaves per tree and `min_child_samples=20` using 2022 dollar MAE. Both use the project's fit-period smearing correction to report dollar predictions. The baseline uses the rolling neighborhood median log price with township and global fit-median fallback. The final compact model predicts nominal prices with seasonality and frozen local history.

## Performance on the same 2024–25 transactions

| Model | Inputs | MAE | RMSE | R² | MedAPE | Within 10% | Log RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact LightGBM | 50 | $94,899 | $234,419 | 0.7622 | 16.53% | 31.70% | 0.3638 |
| Full LightGBM | 137 | $94,842 | $233,086 | 0.7649 | 16.57% | 31.55% | 0.3650 |
| Neighborhood median | 2 | $152,993 | $330,896 | 0.5261 | 25.00% | 20.18% | 0.4703 |

The compact model had higher MAE than full LightGBM in the bottom 10% ($59,903 vs. $56,371) and top 5% ($449,843 vs. $442,452) of observed prices. Both beat the baseline in those slices ($77,573 and $902,487). The compact fit took 17.7 seconds versus 36.6 seconds for the full fit, with test prediction times of 33.0 and 41.1 ms per 1,000 rows on the local six-thread configuration. These timings describe a single run. The compact pipeline and schema occupy 3.69 MB on disk. [Comparison by cohort and price tail](metrics/compact_50/compact_comparison.csv)

### Capacity and drift

| Compact configuration | 2015–21 fit MAE | 2022 MAE | Holdout increment |
|---|---:|---:|---:|
| Small, 100 trees and 31 leaves | $67,408 | $86,089 | $18,680 |
| Medium, 350 trees and 63 leaves | $56,487 | $77,084 | $20,597 |
| Large, 800 trees and 127 leaves | $46,419 | $76,671 | $30,252 |
| Medium with squared log loss | $58,181 | $77,978 | $19,797 |

The small model had the highest error on both samples, consistent with underfitting the available signal. Increasing capacity from medium to large cut in-sample MAE by $10,068 and 2022 MAE by $413. The widening gap indicates increasing in-sample optimism despite the small holdout improvement. After the final refit, compact MAE was $50,421 in sample, $76,973 in calibration, $94,899 in test and $120,407 in the partial-2026 drift cohort. Full LightGBM's corresponding MAEs were $48,363, $76,209, $94,842 and $121,663. The compact in-sample-to-test gap was $44,479 versus $46,478 for full LightGBM. These time gaps combine training optimism with changes in market and sale composition. [Capacity experiment](metrics/compact_50/compact_development.csv), [period comparison](metrics/compact_50/compact_comparison.csv)

## Calibration and inference

The separately fitted compact interval used 19,078 July–December 2023 sales and nominal 90% residual bands by predicted price. Coverage was **86.69%** in 2024–25 (88.54% in 2024 and 84.90% in 2025) and **81.07%** in the partial-2026 drift cohort. In drift, 16.37% of sale prices fell above the upper end and 2.56% fell below the lower end. The median 2024–25 interval width was $254,406. The table reflects recorded sale features, while app valuations with missing property information use learned preprocessing and neighborhood proxies. [Coverage by year, area and price](metrics/compact_50/compact_interval_coverage.csv)

This snapshot preserves the earlier findings. The archived model, interval and validated run manifest are in `artifacts/models/compact_50/`, with flags in `artifacts/predictions/compact_50/`. The current training command uses the archived screening ranking when its hashes match the prepared data and includes the 50-input configuration as a reference. Real-artifact smoke tests for the historical model exercised detailed and neighborhood/class-only input.
