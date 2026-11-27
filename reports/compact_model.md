# Cook County serving model

The app serves LightGBM with **106 original predictors** and 1,600 trees. Its pooled historical development MAE was **$74,579** on 66,096 sales. The model uses absolute log-price loss with fit-period smearing to convert predictions to dollars.

**Point-in-time limitation.** The 106-input model uses a nearby foreclosure count and a foreclosure rate. The source aggregates filings through the parcel tax year, so an early-year valuation can include later filings. Treat the reported accuracy as retrospective. The combined-model benchmark excludes these two inputs from eligible candidates. The size and direction of their effect on the published score have not been measured. [County source SQL at audited revision](https://github.com/ccao-data/data-architecture/blob/b8b3bef96da9503955fa4f284eb6fed880d48b22/dbt/models/proximity/proximity.cnt_pin_num_foreclosure.sql)

## Chronological selection

The archived 50-input ranking failed the SHA-256 check after the full Kaggle v2 prepared inputs were copied locally. This run recomputed permutation rankings on 2020 and 2021 sales and retained the archived 50 names for the reference fit. Screening excluded revised macro series, unavailable assessor inputs and redundant transforms. Of 116 serveable fields, 106 had at least 5% observed values and two distinct values in both screening fit samples. Positive mean permutation importance gave a further candidate. The full registry, all serveable fields and prior 50 are matched references. [Preregistered selection rule](compact_selection_protocol.md), [rank and stability by field](metrics/compact_ranking.csv)

Each candidate used the same 100,000 sampled earlier transactions per fold, the same valuation cutoff and the same 46,986 sales in 2022 and 19,110 in January–June 2023. The 800-tree absolute-loss first pass identified two feature sets for comparison with 1,600-tree absolute loss and 800-tree squared loss. Eligible candidates required at least 51 stable original predictors. Pooled dollar MAE determined the winner. Exact ties used row-weighted fold MedAPE, then fewer predictors, then candidate and configuration name. Final calibration, test and drift data were excluded from selection.

| Candidate | Configuration | Original predictors | Pooled MAE ($) |
|---|---|---|---|
| AllStable | long | 106 | 74,579 |
| AllStable | large | 106 | 74,827 |
| AllServeable | large | 116 | 74,837 |
| FullLightGBM | large | 137 | 75,264 |
| StablePositive | long | 80 | 75,349 |
| StablePositive | large | 80 | 75,418 |
| Top75 | large | 75 | 75,562 |
| Top90 | large | 90 | 75,673 |
| Top60 | large | 60 | 76,178 |
| AllStable | squared | 106 | 76,178 |
| Top50Reference | large | 50 | 76,210 |
| Top51 | large | 51 | 76,284 |
| StablePositive | squared | 80 | 77,157 |
| NbhdMedian | reference | 2 | 126,805 |

For the 106-predictor model, doubling the tree count cut pooled MAE by $248. On the 2022 fold, fitting MAE fell from $44,240 to $39,109 while holdout MAE fell from $74,910 to $74,630. The longer fit improved holdout accuracy in both folds, although the much larger training gain shows increasing optimism. The 800-tree squared-loss variant raised pooled MAE to $76,178. Two chronological folds and the restricted capacity shortlist limit generalization. [Training and holdout metrics for each fit](metrics/compact_development.csv), [selection record](metrics/compact_selection.json)

## Retrospective accuracy and shift

The final model used 119,110 fitting sales through June 2023. Dollar MAE was $43,062 on those sales, $75,789 during calibration, $93,150 on 73,756 sales in 2024–25 and $118,651 on 16,396 partial-2026 sales. The fit-to-test gap of $50,088 includes training optimism and temporal changes in prices and transaction mix. Earlier project work had already inspected the later periods.

| Model | Predictors | MAE ($) | RMSE ($) | R² | MedAPE | Within 10% | Bottom decile MAE ($) | Top 5% MAE ($) |
|---|---|---|---|---|---|---|---|---|
| CompactLightGBM | 106 | 93,150 | 229,602 | 0.7719 | 16.14% | 32.74% | 55,898 | 435,399 |
| FullLightGBM | 137 | 94,842 | 233,086 | 0.7649 | 16.57% | 31.55% | 56,371 | 442,452 |
| Top50Reference | 50 | 94,899 | 234,419 | 0.7622 | 16.53% | 31.70% | 59,903 | 449,843 |
| NbhdMedian | 2 | 152,993 | 330,896 | 0.5261 | 25.00% | 20.18% | 77,573 | 902,487 |

The bottom-decile median absolute percentage error was 45.9% versus 17.5% in the top 5%. High-price sales carried the largest dollar errors. Partial-2026 within-10% accuracy fell to 25.1% and the median predicted-to-actual ratio was 0.859. [Matched evaluation metrics](metrics/compact_comparison.csv)

## Calibration and inference

Signed log residuals from 19,078 July–December 2023 sales set a nominal 90% interval by predicted price. Recorded test coverage was 86.38%, with median width $247,548. Partial-2026 coverage fell to 80.42%, with 16.98% above and 2.60% below the interval. Sparse form accuracy has not been measured on a labeled sample. [Coverage by period, property type, township and predicted-price group](metrics/compact_interval_coverage.csv)

Reproduce with `python -m src.models.compact` from the project root with the full prepared v2 tables and the archived 50-feature reference. The serving manifest `artifacts/models/compact_run.json` identifies run `4e290ae8421d4f3aa4cf75aace4d15e4` and binds training inputs, serialized pipeline, feature order, calibration, metrics and flags by SHA-256. Validate the two real UI examples with `python -m pytest -q tests/test_app.py -k real_compact`. [Prior 50-predictor report](compact_model_50.md), [pre-copy 106-predictor evidence](metrics/compact_106_pre_v2/compact_run.json)
