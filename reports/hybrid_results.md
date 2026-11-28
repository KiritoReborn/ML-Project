# Hybrid valuation experiment

> The app now serves a three-model blend that adds tuned CatBoost to the blend below. It scores
> $80,357 test MAE ($90,166 with history frozen at June 2023). This page records the earlier
> selection run. [Blend study and served bundle](hybrid_improvement.md)

## Final choice

The equal-dollar-weight blend of **absolute-log-loss LightGBM and squared-log-loss XGBoost**
won the full private Kaggle comparison. Both members use 102 original predictors. The model
fits on 396,105 sales and uses rolling comparable-sales history with a 90-day availability
proxy. Pooled validation MAE on 66,096 sales was **$71,696**, ahead of absolute-loss CatBoost
($71,964) and the full-data rolling LightGBM ($72,306). [Development leaderboard](metrics/hybrid_v1/leaderboard.csv)

| Evaluation | Sales | MAE | Median absolute percentage error | Within 10% | Observed range coverage |
|---|---:|---:|---:|---:|---:|
| 2024–25 retrospective test | 73,756 | $81,578 | 13.75% | 38.35% | 89.69% |
| Partial 2026 retrospective drift | 16,396 | $93,743 | 14.27% | 37.14% | 88.63% |

The 2024–25 MAE was $13,264 lower than Kaggle v3 LightGBM (14.0%). The paired
calendar-month bootstrap estimated an improvement of $10,816 to $15,594 at the 95% level.
It was also $6,240 lower than the teammate's published $87,818 (7.1%). An aligned CPU replay
omitting the two unavailable CPI predictors gave a $6,338 improvement over the teammate
configuration, with a paired 95% interval of $5,019 to $7,684. The teammate's workflow uses
different timing assumptions and predictor eligibility. [Evaluation](metrics/hybrid_v1/evaluation.csv) · [Kaggle paired comparisons](metrics/hybrid_v1/paired.csv)

Matched LightGBM fits showed that increasing the rolling training sample from 100,000 to
all eligible development sales cut validation MAE from $75,064 to $72,306. With the winning
blend held fixed, freezing history in June 2023 increased test MAE from $81,578 to $90,685.
The development replays at 180 and 270 days are reported separately. [Lag sensitivity](metrics/hybrid_v1/lag_sensitivity.csv)

The original Kaggle output passed 46 runner and 13 model file hash checks. Its CUDA-trained
XGBoost snapshot required a CPU-compatible export for the Windows app. Replaying all 90,152
test and drift sales reproduced the cloud predictions with a maximum relative difference of
`4.44e-16`. [Kaggle run](https://www.kaggle.com/code/kiritoreborn/re-price-hybrid/versions/1)

The selection uses 46,986 sales in 2022 and 19,110 in January–June 2023. Full development fits have 318,761 and 368,110 eligible rows respectively after the 90-day lag from supplied sale dates. The final fit pool is 396,105 sales through June 2023. July–December 2023 sale prices calibrate the interval and do not fit the point model. Rolling feature lookups can use an earlier transaction from the calibration cohort once its proxy availability date has passed. [Preregistered protocol](hybrid_protocol.md)

The prepared building and location data come from assessor snapshots. Their exact public availability dates are unknown. Prediction and interval accuracy on complete assessor records can differ from accuracy for the app's sparse form, which uses neighbourhood defaults for several property fields. Date-updated test and drift scores also depend on the assumed reporting lag and on the completeness of the archived sale feed.

In the November 25, 2026 source snapshot, raw sales dated April, May, June, July, August and September were respectively 87%, 67%, 40%, 33%, 30% and 6% of the prior year's same-month counts. Differences in sales activity also affect these ratios. Recent history is sparse and the observed drift rows may overrepresent faster-reporting transactions. The primary replay uses the same 90-day lag from supplied sale dates as serving. The 180- and 270-day development replays quantify uncertainty about how to treat recent history. [Cook County snapshot metadata](https://catalog.data.gov/dataset/assessor-parcel-sales)

The HPI candidate uses the prior pilot's sparse original release series. The final observation is Chicago's non-seasonally adjusted September 2022 level of 186.87 from the November 29, 2022 issue. The candidate carries the level from December 2022 onward. [Original S&P release, table 2](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20221129-1458251/1458251_cshomeprice-release-1129.pdf)

The amended local smoke completed all candidate paths, the locked refit, calibration, both longer-lag replays and the two final history controls. Replaying 100 test and 100 drift rows through the exported model and serialized history produced exactly the saved dollar predictions. The history lookup took 22.4 seconds to rebuild once on the local host. [Independent leakage and scoring audit](hybrid_audit.md)

## Retrospective references

| Reference | Original predictors | Fit rows | 2024–25 MAE | Partial-2026 MAE |
|---|---:|---:|---:|---:|
| Kaggle v3 LightGBM, verified per-sale predictions | 137 | 119,110 | $94,842 | $121,663 |
| Teammate XGBoost, published at `b340efd` | 139 | 238,501 | $87,818 | $110,770 |
| Teammate XGBoost, CPU replay with two CPI inputs omitted | 137 | 238,501 | $87,916 | $111,424 |

The replay used the teammate's own sample rule, frozen history table, XGBoost settings and fit-only smearing. Its prepared table and macro snapshot lack the two CPI columns in the committed registry. The historical reference still uses revised macro series and same-tax-year proximity fields screened out of the hybrid. The replay prediction file has 73,756 test and 16,396 drift sales with the same sale IDs and targets as v3. The paired comparison uses the CPU replay. The published values are standalone aggregates. [Replay source](hybrid_teammate_replay.py), [Kaggle provenance](kaggle_runs.md), [prior teammate comparison](teammate_comparison.md)

Recreate the teammate comparison input from a sibling checkout of `b340efd` with `python reports/hybrid_teammate_replay.py ../friend-review artifacts/hybrid-references-v1/teammate-cpu-no-cpi.parquet --omit-missing-cpi`. The replay used teammate prepared table SHA-256 `6fe9e2498a65984384a08442a83ba60b195ec03e1a8c7ead90c190be16bd7992`. The pinned v3 per-sale archive has SHA-256 `1a975d32eb76f72974de74b298bce1c13339e709474126a48858e60c3ccfb8bf`.
