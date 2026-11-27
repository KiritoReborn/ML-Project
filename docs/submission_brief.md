# Predicting Real Estate Prices

## Presentation brief

**Opening.** We estimated sale prices for screened single-family and small multifamily homes in Cook County. Chronological validation selected an equal-weight LightGBM–XGBoost blend with 102 original predictors and rolling sales history. It fitted on 396,105 sales and reached **$81,578 mean absolute error**, **13.75% median absolute percentage error** and **38.35% within 10%** on 73,756 sales in 2024–25. The app serves that blend and its calibrated range. [Final model](../reports/hybrid_results.md)

**Evidence for this talk.** Slides 2–7, the main tables and the B/C/E visuals use completed full Kaggle run `kiritoreborn/re-price-train/2` and benchmark manifest `f70568131e284c24a8b1ead44599cdcf`. Open the named paths inside its output package. The final predictor and UI use the separate completed hybrid study, its own evaluation and its own calibration. [Kaggle artifact retrieval](../reports/kaggle_runs.md#retrieved-evidence) · [Hybrid results](../reports/hybrid_results.md)

### Faculty marking scheme

| Faculty component | Marks | Evidence in this brief |
|---|---:|---|
| EDA & Preprocessing | 2 | Slides 2–3 |
| Model Benchmarking | 5 | Slide 4. Principal Component Analysis (PCA) 1, Decision Tree 1, Random Forest 1, Boosting algorithms (all prescribed types) 2 |
| Additional Analysis & Visualization | 6 | Slides 5–7. B. Data & Prediction Visualization, C. Model Efficiency Analysis, E. Error Analysis, two marks each |
| Additional Project Development & UI | 2 | Slide 8 |
| Viva (individual) | 5 | Individual rehearsal guide below |
| **Total** | **20** | Faculty requires 4–5 students and an individual viva after the presentation |

The eight-page *Predicting Real Estate Prices* brief leaves the prescribed booster names to the course materials. The package contains AdaBoost, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM and CatBoost. Confirm the course list before stating complete coverage. Use verified team names and contributions supplied by the students. [Rubric evidence](requirements_matrix.md)

### Slide sequence and speaker notes

| Slide | Show | Say |
|---|---|---|
| **1. Sale-date valuation** | Opening numbers and scope | “We predict nominal USD closing prices for screened residential sales. The valuation date is known. The question is how accurately we can price later sales in supported Cook County neighborhoods.” |
| **2. The dataset** | Funnel `714,659 → 548,274 → 505,335`, `eda_coverage_time_class.png`, and the feature families | “We joined public assessor data by dated parcel keys. There were 548,274 unique joined sales. We reserved 42,939 sales from 2014 for history, leaving 505,335 modelling sales and 137 enabled predictors before encoding.” |
| **3. Preparation and leakage** | Train → tune → refit → calibrate → test → drift, with a dated comparable example | “We sampled 100,000 historic training rows by year, township, dwelling family and price decile. January–June 2023 chose the model and then joined the final fit. July–December 2023 calibrated the range. Current price-derived fields were excluded and sale history was frozen. Tax-year, sale-date and macro lags proxy actual availability.” |
| **4. Model Benchmarking** | `B_test_metrics.png`, `B_pca_scree.png` and the benchmark table below | “The same nominal log-price target and later test cohort support comparison. LightGBM led on our predeclared selection metric. Gradient Boosting had lower dollar RMSE. PCA retained 95% of training variance in 77 of 257 encoded dimensions and raised validation dollar MAE in all seven paired comparisons.” |
| **5. B. Data & Prediction Visualization** | `eda_target_distribution.png`, `eda_price_map.png`, `eda_seasonality_trend.png`, `eda_price_vs_distance.png`, `E_actual_vs_pred_all_models.png` and `B_high_value_actual_vs_pred.png` | “The log transform changed skewness from 8.06 to −0.48. Pooled township medians span $112k to $1.329M among townships with at least 30 geocoded sales. Property mix and year matter. Below the diagonal, the model underpredicts. The expensive-sales plot shows the observed top 5%. The segment table isolates the top 1%, where LightGBM's median prediction-to-sale ratio was 0.788.” |
| **6. C. Model Efficiency Analysis** | `B_efficiency.png` and the cost columns below | “XGBoost reached almost the same test MAE with less fit time and faster batch inference on this host. Random forest required the most storage. Ridge gave a small learned model with higher error. Use the accuracy and runtime trade-offs together.” |
| **7. E. Error Analysis** | Error slices below, `E_medape_by_price_segment.png`, `E_medape_by_sale_type.png`, `E_township_error_map.png`, `E_worst_overlap.png` and `P_interval_and_flags.png` | “The cheapest observed sales, luxury tail, multifamily properties and distress-proxy deeds are challenging. The range covered 86.43% on test and 80.85% in partial 2026. Inspect flagged sales and comparable context before interpreting the price gap.” |
| **8. Additional Project Development & UI** | Live valuation with 102 original predictors, range and comparable sales | “Chronological validation selected this LightGBM–XGBoost blend. Its point estimate uses rolling sales history. A separate set of 19,078 sales calibrated its range.” Demonstrate detailed and sparse forms. |
| **9. Conclusion** | One result, two limitations | “LightGBM improved typical error over the neighborhood median on later Cook County sales. Error rose under drift and interval coverage fell. Historical source availability and assessor-to-form differences limit how broadly we can apply these scores.” |

Figure paths in the slide table are under `reports/figures/` **inside the v2 package**. General actual-versus-predicted panels display a fixed 15,000-row sample, with all 13 regressors evaluated on 73,756 test sales. The high-value panels use 3,697 top-tail sales, including ties. Maps and pooled trends describe observed geography and composition. For an external deck omit the Case-Shiller series plot pending permissions. [Presentation source checks](submission_source_eligibility.md)

## Model comparisons and efficiency

Test is 2024–25. MedAPE is median absolute percentage error. Log MAE measures raw log-scale error before applying the dollar retransformation correction. Dollar RMSE emphasizes large misses. LightGBM was picked on **validation dollar MAE** ($74,546), and XGBoost had $75,365 on validation. Their $106 test MAE difference is descriptive. The run provides no paired confidence interval for leaderboard differences.

| Regressor | MAE USD | RMSE USD | R² | MedAPE | Log MAE | Fit s | Batch ms / 1k | Size MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global median | 263,012 | 521,625 | −0.178 | 41.18% | .622 | <.001 | <.001 | <.001 |
| Neighborhood median | 152,993 | 330,896 | .526 | 25.00% | .350 | <.001 | .009 | <.001 |
| Core OLS | 194,951 | 369,886 | .408 | 31.28% | .431 | .11 | .19 | .003 |
| Ridge | 108,665 | 221,270 | .788 | 19.42% | .302 | 5.20 | 11.06 | .026 |
| Lasso | 108,768 | 219,742 | .791 | 19.47% | .303 | 16.19 | 10.32 | .025 |
| Decision Tree | 112,456 | 271,768 | .680 | 19.16% | .302 | 15.22 | 9.87 | .064 |
| Random Forest | 104,079 | 247,857 | .734 | 18.51% | .283 | 191.72 | 27.07 | 124.182 |
| AdaBoost | 109,477 | 248,102 | .734 | 19.77% | .380 | 162.45 | 37.34 | .786 |
| Gradient Boosting | 97,457 | 204,097 | .820 | 17.55% | .276 | 299.47 | 24.52 | .849 |
| HistGradientBoosting | 96,555 | 220,964 | .789 | 17.49% | .270 | 129.53 | 82.67 | 5.571 |
| XGBoost | 94,948 | 211,081 | .807 | 17.20% | .270 | 14.40 | 18.23 | 2.596 |
| **LightGBM** | **94,842** | 233,086 | .765 | **16.57%** | **.255** | 36.16 | 47.12 | 3.723 |
| CatBoost | 97,173 | 221,616 | .787 | 17.53% | .273 | 16.13 | 13.04 | 1.822 |

**Hardware and timing.** The v2 digest records Linux x86_64 with four visible logical CPUs. Notebook metadata requests a Tesla T4, and the v2 log confirms XGBoost used CUDA with CPU inputs. The zoo permits GPU for XGBoost and CatBoost when the probe succeeds. Treat wall times as mixed-device, single-run comparisons. Fit and forward-pass timings include applicable preprocessing and exclude source download, feature-table construction, tuning and disk I/O. Sizes measure compressed fitted pipelines in decimal megabytes. Batch timing does not measure a user's full form-to-result latency. Sources in v2 are `benchmark_test.csv`, `efficiency.csv`, `results_digest.md` and the run log.

### Secondary price-band benchmark

The fitting cohort's 75th percentile was **$412,500**. On test, **39.40%** of sales met the positive-class threshold. For LightGBM, the regression-derived model had precision .931, recall .778, F1 .848 and average precision .947. The direct classifier had .933, .770, .843 and .951. The CSV heading `PR_AUC` reports average precision. At the chosen label threshold the derived model recalled more positive sales, while the direct model ranked the positive class slightly better by average precision. The five direct models are comparable on the same split.

| Direct classifier | Fit s | Batch ms / 1k | Size MB |
|---|---:|---:|---:|
| Logistic | 13.79 | 11.29 | .026 |
| Decision Tree | 19.93 | 10.58 | .061 |
| Random Forest | 270.60 | 27.12 | 19.886 |
| XGBoost | 14.13 | 17.48 | 3.195 |
| LightGBM | 54.78 | 107.50 | 6.315 |

Use v2 `B_classification.png` for the direct and derived benchmark and `B_class_band_errors.png` for segment error rates. The price-band evidence uses confusion counts, including by year, township, class, deed proxy and actual price segment. Training and serialized costs for derived bands are already included in the underlying regression pipeline. Sources are `classification_benchmark.csv`, `classification_efficiency.csv` and `classification_segment_errors.csv`.

## Error analysis talking points

| Test slice | n | Neighborhood median MedAPE | XGBoost MedAPE | LightGBM MedAPE |
|---|---:|---:|---:|---:|
| 2024 | 36,350 | 24.14% | 16.08% | 15.30% |
| 2025 | 37,406 | 25.80% | 18.37% | 17.84% |
| Bottom 5% | 3,700 | 131.71% | 68.68% | 78.12% |
| Middle 90% | 66,359 | 22.86% | 16.42% | 15.70% |
| Next 4% below the top 1% | 2,939 | 43.75% | 16.32% | 16.91% |
| Top 1% (luxury) | 758 | 56.43% | 20.37% | 21.92% |
| Single-family | 62,387 | 23.33% | 16.34% | 15.79% |
| Multifamily (2–6 units) | 11,369 | 36.00% | 22.90% | 22.03% |
| Distress proxy | 5,794 | 37.87% | 25.93% | 27.35% |
| Other deeds in the cohort | 67,962 | 24.29% | 16.72% | 16.03% |

- LightGBM's typical predicted/actual ratio was **1.781** in the bottom tail and **0.788** in the top 1%. XGBoost was closer in both slices (1.687 and 0.812). Relative errors increase when the observed denominator is small. Slicing on observed price also favors overprediction in the lowest tail and underprediction in the highest tail even for a well-calibrated model.
- For the township comparison, LightGBM's MedAPE ranged from **9.43%** in township code 28 (1,960 sales) to **33.79%** in code 14 (299 sales). Present the counts and per-model table alongside the winner-only township map. Per-township differences may reflect sale mix, condition, coverage or data quality.
- One anonymized v2 hard case is a **$10,000 recorded sale** with an estimate around **$475,000**. All 13 regressors ranked it among their worst 5% by absolute percentage error. It landed at the nominal-transfer cutoff and lacked the selected distress proxy. Price validity, atypical transfer conditions and missing property condition are hypotheses for record review.
- The LightGBM range uses signed log residual quantiles within predicted-price buckets from **19,078** calibration sales. Test misses were **9.91% above** the upper band and **3.66% below** the lower band, with median width about **$250,608**. On **16,396** partial-2026 sales, dollar MAE rose to **$121,663** and MedAPE to **20.06%**. An individual flag is a discrepancy from the estimated price conditional on the model and inputs. Coverage is measured on transactions, with observed variation across time and segments.

The displayed E table is a short comparison. The v2 `E_segment_medape.csv` and `E_segment_ratios.csv` contain all 13 regressors and the full reported year, township, property class and other slices. `E_top_errors.csv` and `E_worst5_overlap_jaccard.csv` document the hard cases and overlap. `interval_coverage.csv` reports overall, year, township, price-bucket and property-family coverage. Causes are observational hypotheses. Repeat-versus-new parcel error and true cold-start performance need additional evidence.

## Predictor for the live demo

**Serve the 102-predictor LightGBM–XGBoost blend.** The nominal 90% range covered 89.69% of test sales and 88.63% of partial-2026 sales. The table below documents the earlier compact study. [Final model](../reports/hybrid_results.md) · [Verified demo](ui_plan.md)

| Local paired comparison on 2024–25 | Features | MAE | MedAPE | Within 10% | Fit s | Batch ms / 1k |
|---|---:|---:|---:|---:|---:|---:|
| Compact LightGBM | 106 | $93,150 | 16.14% | 32.74% | 35.2 | 89.4 |
| Full LightGBM | 137 | $94,842 | 16.57% | 31.55% | 24.3 | 31.2 |

The nominal 90% range covered 86.38% of test sales and 80.42% of partial-2026 sales. Median test width was $247,548. Partial-2026 MAE was $118,651. The comparison uses recorded assessor inputs. Real-form smoke tests check operation on detailed and sparse entries. [Compact comparison](../reports/metrics/compact_comparison.csv), [interval evidence](../reports/metrics/compact_interval_coverage.csv)

## Individual viva guide

Every student should be able to explain the whole pipeline. Rehearse from the intake to the app, then answer follow-ups using a specific artifact. For the contribution question, each student supplies a real change, analysis or decision they can point to and explain.

| Examiner asks | A defensible answer |
|---|---|
| What are you predicting, and what is a training example? | One unique screened PIN/date sale, target log of the nominal USD closing price. The property class, place and date define the sale-date valuation setting for single-family and small multifamily Cook County homes. |
| Why choose this dataset and how do 137 features arise? | Official deeds have high-volume PIN joins to assessor building, parcel-geography and proximity records. There are 47 building, 22 location, 32 amenity/proximity, 6 calendar, 20 historical-market and 10 macro fields before encoding. Field eligibility depends on vintages and release timing. |
| How did you preserve rare groups and clean unusual records? | The fixed-seed historic sample is stratified on year, township, dwelling family and price decile. Cleaning removes duplicate events, selected deed types, multi-parcel prices and land-only sales. Keep surviving extremes and flag distress by deed type. Inspect missingness by class, year and place. |
| Why log prices? What does absolute log-price loss optimize? | The log scale reduces target skew and compresses large prices. Absolute log loss favors a conditional median on that scale. The pipeline fits its retransformation factor from training residuals. Candidate selection and comparison of retransformed predictions use dollar MAE. The resulting estimate inherits the chosen loss and correction. |
| Give examples of temporal leakage and the guard. | Current PPSF reconstructs price and stays out. For valuation month April, the 12-month area history ends in February, with an earliest month of March the previous year. Same-PIN history has a 30-day gap and the late evaluation histories freeze at the final fitting cutoff. Actual publication can lag these proxies. |
| How do tuning, refit, calibration and test differ? | Sample 100,000 from 2015–22. Tune on 19,110 sales from 2023 H1 and add them to the final fit. Use 2023 H2 for calibration and 2024–25 for final scoring. Partial 2026 checks drift. Baseline fallback order is neighborhood, township, global median. |
| Why median imputation, and why did PCA hurt? | On the full-run validation comparison, median gave Ridge $92,567 vs iterative $93,798 and LightGBM $76,387 vs iterative $77,179 and native NaNs $76,478. PCA gives orthogonal components but mixes features and can discard lower-variance predictive directions. Retaining 95% of variance raised validation MAE in all seven compared pairs. |
| How do a tree, random forest and boosting differ? | A tree chooses splits to partition feature space. A forest averages trees with randomized rows and features to reduce variance. Boosting builds weak learners sequentially, reducing the chosen loss. AdaBoost reweights hard examples, gradient boosting follows loss gradients, and histogram boosters bin candidates for efficiency. Ridge shrinks correlated coefficients, Lasso can zero them, and core OLS is a simple fixed-feature reference. |
| Which metric answers which question? | MAE is typical dollar loss in the arithmetic-mean sense, RMSE penalizes large misses, R² compares squared errors with a constant test-mean reference, and MedAPE measures median relative error. For classification, precision is the fraction of flagged positives that are correct, recall the fraction of true positives found, F1 balances both, and average precision summarizes rank-based precision and recall. |
| What did B, C and E show together? | Scatterplots identify tail compression, timings quantify trade-offs, and segment tables identify affected properties and places. LightGBM had the lowest test MAE and worse RMSE than Gradient Boosting. The cost of a mistake depends on the intended use. |
| Why does the UI use 102 predictors? How should we interpret the range? | This blend achieved the lowest pooled historical MAE among eligible candidates. Test coverage was 89.69% and partial-2026 coverage was 88.63%. Condition, sale type and comparable transactions can help explain a discrepancy. |
| Name the most important limitation. | Actual historical publication times for some sales, assessor attributes, amenity layers and macro vintages are uncertain. Restrict them to dated snapshots or omit those fields and rerun on the same protocol. The scores are retrospective evidence for the declared information assumptions. |

### Presenter checks

- Use the full v2 artifact set throughout. If a later version is selected, replace tables and figures together and validate the full run marker, manifest hashes, model identity, intervals and UI artifact before changing the run label.
- Demonstrate the selected model on detailed and sparse property records. [Real-artifact smoke checks](ui_plan.md)
- Confirm team membership, the prescribed booster list and each student's own contribution evidence before presentation.
