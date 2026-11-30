# Topic 7 rubric review

Section 6 of the final report (error analysis) combines the archived benchmark columns with
[final-model segment results](../reports/metrics/served_segment_errors.csv). Both final-model columns
use the same 73,756 sale IDs. The older `Blend_rolling` series in the archived analysis figures and
tables belongs to an earlier fit.

The table follows the eight-page faculty brief. It covers the archived benchmark and the subsequent valuation, cleaning and validation updates. The written submission is the
[final report](../reports/Real_Estate_Valuation_Final_Report.pdf), built by
[final_report.py](../src/analysis/final_report.py).

| PDF | Requirement | Implementation and evidence | Assessment |
|---|---|---|---|
| 1 | Predict residential sale prices and identify sharp discrepancies | Sale-price regression in [benchmark.py](../src/models/benchmark.py). [discrepancy.py](../src/analysis/discrepancy.py) compares observed sales with model estimates and calibrated ranges. Streamlit exposes the discrepancy explorer. | Implemented. Treat flags as estimates for investigation. |
| 1 | Real dataset, at least 100,000 rows and 50+ features | 505,335 unique Cook County sales in the archived model table and 504,953 in the verified cleanup rebuild. The benchmark uses 137 original inputs and the served blend uses 102. [EDA summary](../reports/eda_summary.md), [feature registry](../data/processed/feature_registry.csv). | Meets scale and input counts. |
| 1 | Reputable sources and representative sample by time, geography, property type and price | [Source notes](data_sources.md) document official datasets and alternatives. [Sampling](../src/models/data.py) stratifies the 100,000 benchmark training rows by year, township, property group and price decile, then adds the January–June 2023 selection cohort to final fitting. [Sample shares](../reports/metrics/train_sample_shares.csv). | Implemented. The full blend fits 396,105 sales. |
| 2 | Explain sources, time/geography alignment, licensing and quality | [Source inventory](data_sources.md), [source manifests](../data/manifests/sources.csv), [feature eligibility](feature_eligibility.md), [join rates](../reports/metrics/join_rates.csv). PIN plus historical tax year for property and geography, 10-digit parcel prefix for proximity, and observation lags for benchmark macro series. | Documented. Some third-party layer rights, release vintages and sale-time availability need stronger evidence. |
| 2 | Justify the target, valuation setting and target transform | [Overview](overview.md) defines hedonic nominal-dollar sale valuation. Models fit log prices and report both transformed and dollar errors. The optional [classification comparison](../src/evaluation/classification.py) uses a fitting-period upper-quartile price threshold and compares regression-derived labels with direct classifiers. | Implemented for regression and supplementary classification. |
| 3 | Exclude direct target proxies and audit availability at valuation | [Leakage audit](leakage_audit.md) excludes the subject price/sqft, later assessed values, mortgage and transaction identifiers. The served hybrid omits revised macro predictors and four uncertain proximity fields. | Direct leakage controls are present. Same-tax-year values and undated proximity layers remain retrospective assumptions. |
| 3 | Train-period-only local aggregates and prior sales | The benchmark freezes history at its development/final cutoffs. [Hybrid history](../src/models/hybrid_history.py) also supports a frozen replay with a 90-day availability proxy. | Use frozen-history results for the strict requirement. Rolling history includes eligible past transactions from the evaluation period and is a separate deployment scenario. |
| 3 | Detect repeat properties and near-duplicate transactions | [Cleaning funnel](../reports/cleaning_funnel.md) screens deed, parcel and date duplicates and near-repeat recordings. For the saved 2024-25 hybrid replay, 30.6% of test sales had a PIN in the 396,105 fitting rows through June 2023 (28.7% against the 2015–22 benchmark training years in the EDA summary). See the parcel breakdown below. | Record-level leakage checks and the seen/unseen-PIN comparison are available. |
| 3 | Use chronological or rolling-origin validation and meaningful baselines | 2015–22 development training, January–June 2023 selection, July–December 2023 range calibration, 2024–25 test and partial 2026 drift. [Split summary](../reports/metrics/split_summary.csv), [walk-forward](../reports/metrics/walkforward.csv). Median, neighbourhood median and OLS are included. | Implemented. |
| 4 | Compare early and later periods, discuss inflation | [Results digest](../reports/results_digest.md) reports early and late errors. EDA compares nominal prices with local indices. Calendar features capture time and seasonality. | Implemented. Report partial 2026 separately because recent sales arrive with delays. |
| 4 | Explore missingness and compare two imputation strategies | [EDA](../src/analysis/eda.py) plots selected fields by region, year and class. [Imputation table](../reports/metrics/imputation_comparison.csv) compares median, iterative, and native NaN for LightGBM. | Implemented. Median and native NaN are close on validation. |
| 4 | Check invalid prices, units, locations, duplicates and outliers | [Dataset builder](../src/data/build_dataset.py), [implausible values](../reports/metrics/implausible_values.csv) and [parcel consistency checks](../reports/metrics/parcel_consistency_checks.csv). High-price and distressed examples remain in the screened cohort with flags. | Implemented. Remaining non-arm's-length sales can create large errors at low observed prices. |
| 4 | Analyze price skew, transformations and multicollinearity | [EDA summary](../reports/eda_summary.md) reports raw skew 8.06, log skew −0.48 and VIF. [Results digest](../reports/results_digest.md) reports dollar and log metrics. | Implemented. In the viva, distinguish unstable individual OLS coefficients from regularization and the behavior of tree splits on correlated predictors. |
| 4 | Handle categorical location and spatial dependence | [Preprocessing](../src/models/preprocessing.py) uses training-fitted encoders. [Spatial checks](../src/evaluation/generalisation.py) hold out townships and include a no-local-history comparison. | Supports the known-neighbourhood scope. The revised spatial folds rebuild price history from eligible training rows and purge parcel overlap. They mix development years, so a joint time-and-geography claim still needs future township holdouts. |
| 5 | Overall metrics, expensive/cheap tails and sampling rationale | [Benchmark](../reports/metrics/benchmark_test.csv), [segment errors](../reports/metrics/E_segment_medape.csv) and [class-band benchmark](../reports/metrics/classification_benchmark.csv). | Implemented. The bottom 5% is the most important remaining point-error weakness. |
| 5–6 | 2 marks for thorough EDA and preprocessing | [EDA summary](../reports/eda_summary.md) and [data dictionary](data_dictionary.csv) cover regional, seasonal, unit, class and target properties. [Leakage audit](leakage_audit.md) lists all feature groups. | Evidence exists. The report should expressly identify retrospective assumptions. |
| 6 | 1 mark for PCA fit only on training, explained variance, with/without models | [PCA code](../src/models/benchmark.py), [variance](../reports/metrics/pca_variance.csv) and [matched comparison](../reports/metrics/pca_comparison.csv). 77 of 257 transformed dimensions explain 95% of variance. With-PCA and without-PCA each use the same training and validation rows for seven estimators. | Implemented. The without-PCA variants scored better in that comparison. |
| 6 | 1 mark each for Decision Tree and Random Forest | Both fitted through the [same benchmark](../src/models/benchmark.py) and compared on the same chronological test, fit rows and log target as the other benchmark regressors. | Implemented. |
| 6 | 2 marks for all prescribed boosters, common splits and target | [Model zoo](../src/models/zoo.py) includes AdaBoost, GradientBoosting, HistGradientBoosting, XGBoost, LightGBM and CatBoost. [Test metric table](../reports/metrics/benchmark_test.csv) includes all six, median, neighbourhood median, OLS, Ridge and Lasso, with MAE, RMSE, R² and MedAPE. | Lecture 16 pp. 3-7 covers AdaBoost, Gradient Boosting and points to XGBoost. All three are in the matched table, along with HistGradientBoosting, LightGBM and CatBoost. The full serving blend uses different fit rows and input availability, so it is supplementary to the matched table. |
| 7 | Any three systematic analyses, 6 marks | B includes price distributions, maps, temporal trends and actual vs predicted comparisons including the top 5%. C uses [fit time, inference time and size](../reports/metrics/efficiency.csv). E compares [errors by segment](../reports/metrics/E_segment_medape.csv) and geography across models. | B/C/E are the assessed set. A and F provide supplementary evidence. Existing timing comparisons are meaningful within the common benchmark. |
| 7–8 | 2 marks for a functional ML-integrated UI and useful extras | [Streamlit app](../app/streamlit_app.py) runs model predictions, exposes ranges, comparisons when their artifacts are installed, SHAP, comparable sales and flagged sales. | Implemented. Test from a clean dependency environment with the exact release artifacts used in the presentation. |
| 8 | 5 marks for individual viva and team requirements | The faculty evaluates students individually. [Overview](overview.md), [design decisions](decisions.md), and the taxonomy above cover data, algorithms, pipeline, evaluation, interpretation and trade-offs. | Submit as a team of 4–5 and ensure each student can explain the full pipeline. |

## Lecture and tutorial alignment

| Course material | Project implementation and evidence |
|---|---|
| Lecture 6 p. 10 and Lecture 7 pp. 3-4, holdout, K-fold and leave-one-out | The main benchmark tunes on January-June 2023 and tests out of time in 2024-25. Five annual development folds score 2018 through 2022, each fitting on preceding years. The five township GroupKFold splits rotate held-out groups and measure geographic transfer. Leave-one-out is a special case covered in the slides, and is unsuitable for this volume of dated, geographically correlated sales. |
| Lecture 7 pp. 5-8 and Lecture 8 pp. 3-8, regularization | OLS, Ridge and Lasso are in the matched benchmark. The new Ridge experiment directly compares three regularization strengths across the five chronological folds. Elastic Net is an additional method taught in Lecture 8. |
| Lecture 13 pp. 6-13, Lecture 14 pp. 4-11, and Lecture 15 pp. 7-8, trees and forests | The sale-price tree uses squared-error regression splits and limits depth and leaf size. The random forest bootstraps samples, subsamples features and averages tree predictions. Both use chronological validation for tuning. The slides also describe classification impurity, cost-complexity pruning and out-of-bag estimation. |
| Lecture 16 pp. 3-7, boosting | The benchmark has AdaBoost for a numeric target, standard Gradient Boosting and XGBoost. It also includes HistGradientBoosting, LightGBM and CatBoost. |
| Lectures 17-18 pp. 8-16, PCA | Centering and PCA are fit on training data, with scaling of numeric predictors before PCA. The committed benchmark needed 77 components for 95% explained variance. Its matched with/without comparison supported using the original features. |
| Tutorial 2 notebook §§1-3, data quality and missingness | EDA checks missingness and distributions. The builder removes duplicate and nominal records. Faulty values become missing, and the benchmark compares training-median, iterative and native missing-value treatment. See the [outlier audit](../reports/outlier_preprocessing.md) and [imputation comparison](../reports/metrics/imputation_comparison.csv). |
| Tutorial 2 notebook §§4-7, outliers, encoding, scaling and skew | The project adapts the tutorial to property data by retaining credible price extremes, masking impossible measurements, one-hot and frequency encoding categories, and standardizing numeric inputs for linear models and PCA. The regression target is log price, and model errors are reported in dollars and in log units. The matched IQR area sensitivity check is described in the [outlier audit](../reports/outlier_preprocessing.md). |

[Course lecture decks](https://learn.iiitb.net/mod/folder/view.php?id=17089) ·
[Preprocessing tutorial](https://learn.iiitb.net/mod/folder/view.php?id=18262)

### Five-fold validation results

Ridge uses expanding prior-year training samples of 100,000 transactions per fold, rebuilt
price-history features, and fold-fitted numeric medians, encoders and scaling. On the 2018-22
validation years, the mean fold MAE was **$82,562** for alpha 100, **$83,843** for alpha 10,
and **$84,256** for alpha 1. Alpha 100 was also the original January-June 2023 selection.
The score variation across years is captured in the [15 fold results](../reports/metrics/ridge_cv.csv).

The five township folds scored 100,000 sales in total. The earlier LightGBM run using
precomputed price history averaged $71,161 MAE. With price history rebuilt separately
from each fold's training sales, its mean MAE was **$99,658**. The matching comparison without
price-history predictors averaged **$92,408** MAE. Those are geographic validation
scores on the 2015-22 benchmark snapshot. [Township fold results](../reports/metrics/spatial_cv.csv).

Run the comparisons with `python -m src.evaluation.generalisation --what ridge_cv,spatial`.

## How to present the score

Use [the matched test table](../reports/metrics/benchmark_test.csv) for the five benchmark marks. HistGradientBoosting has the best test MAE ($94,617), against $152,993 for the neighbourhood-median baseline. The blend uses a larger fitting sample. Its frozen-history test MAE is $90,218, and the app's rolling-history replay averages $80,493. Cite the history policy alongside each score. All dollar metrics are USD.


## Validation on the synced checkout

The committed matched benchmark has 13 test rows, one for each configured model. Every row reports 119,110 fit sales, 73,756 test sales, and dollar MAE, RMSE, R², MedAPE, and log-scale errors. The PCA artifact contains all 257 explained-variance entries and a matched pair of rows per compared estimator.

The locally verified three-member CPU bundle fits the same 396,105 sales and scores $80,493 rolling MAE (13.42% MedAPE) and $90,218 frozen MAE (16.10% MedAPE). These are the figures used in the README and in the latest local comparisons.

### Repeat parcels on the 2024-25 holdout

| Parcel identifier in the hybrid fitting rows | Test sales | Rolling-history MAE | MedAPE |
|---|---:|---:|---:|
| Absent | 51,213 | $81,253 | 14.90% |
| Present | 22,543 | $78,768 | 10.69% |

The comparison joins the parcel identifier from each saved test prediction to the 396,105
hybrid fitting sales dated before July 2023. A parcel absent from fitting can still draw
on eligible later comparables under the app's rolling policy. The township holdout is
the separate geographic-transfer check.

### Point recalibration and uncertainty

The calibration study fixed the three CPU-trained members, fit corrections on July–August 2023, selected on September–October 2023, and kept November–December for interval validation. It compared member weights, price-bin and township scaling, geometric and median blends, and small residual models. The rolling validation winner moved the 2024–25 cheapest-5% MedAPE from 85.77% to 83.56% and overall MedAPE from 13.42% to 13.35%. Dollar MAE moved from $80,493 to $80,520, and partial-2026 MAE rose from $92,831 to $93,214. The frozen validation winner also raised both later-period MAEs. The main blend continues to use equal weights.

The previous frozen replay reused the rolling residual bands. With the same locally fitted point model and the same 19,078 calibration sales, fitting the band from frozen-history predictions raised 2024–25 coverage from **85.50% to 85.94%** and median band width from **$241,637 to $245,208**. The partial-2026 frozen coverage was still **79.08%**. This is direct evidence of drift. The hybrid training code now saves a separate pre-test calibration for each history policy in `interval_histories.json`. The rolling band remains in `interval.json` for Streamlit. The 85.94%, $245,208 and 79.08% figures come from this local study; its outputs sit in the git-ignored `artifacts/` folder, so no committed metrics file contains them.

### Kaggle form-input diagnostic

The [private Kaggle run](https://www.kaggle.com/code/kiritoreborn/cook-county-valuation-input-audit/versions/1) completed on the same prepared 505,335-row table, verified by SHA-256, and used 73,756 later sales for the diagnostic. A log-price form LightGBM was selected over dollar-price LightGBM on January–June 2023 development sales.

| Diagnostic model | Test cohort | MAE | MedAPE | 90% band coverage |
|---|---:|---:|---:|---:|
| Registry LightGBM with full registry inputs | 73,756 | $107,034 | 19.16% | 89.84% |
| Same registry LightGBM with additional fields hidden | 73,756 | $142,382 | 27.46% | 89.43% |
| LightGBM trained on the 12 form inputs | 73,756 | $107,705 | 19.14% | 89.65% |
| Form LightGBM on eight held-out townships | 12,551 | $184,635 | 33.18% | 73.89% |

The form-only fit improved MAE by 24.4% against the masked registry fit. This diagnostic masks columns rather than reproducing the current app's neighbourhood profile, and its predictors and fit sizes are distinct from the assessed benchmark and the served hybrid. The held-out townships experiment indicates substantial risk when transferring to new areas.

### Local Streamlit input replay

The three form-trained candidates were also checked on rows built through Streamlit's shared input builder, with all seven basic measurements supplied and no PIN. On 1,200 sampled 2024–25 sales, the log-price form model reduced MAE from $111,594 to $105,315 and overall MedAPE from 18.79% to 17.76%. Its cheapest-5% MedAPE rose from 89.39% to 158.93%. Inverse-price weighting cut part of the cheapest-segment regression while giving up the overall improvement. These results make a blanket replacement unsuitable.

### Validated form adjustment

The new LightGBM learns from 200,000 stratified pre-July-2023 sales using the seven entered measurements, class, location and prior area statistics. It leaves parcel-history inputs out. A batch replay matched the standard form builder's underlying prediction exactly on 40 sampled rows. The selector used July–October 2023 and locked a 50% blend above a **$272,411** estimate from the original model. Below that threshold, the point estimate stays with the original blend. November–December 2023 sales were reserved for the form-specific intervals.

| Matched no-PIN cohort | Original blend MAE | Form-adjusted MAE | Original MedAPE | Adjusted MedAPE | Cheapest 5% MedAPE, both runs |
|---|---:|---:|---:|---:|---:|
| 2024–25, 73,507 complete basic forms | $103,408 | $99,873 | 18.07% | 17.49% | 76.62% |
| Partial 2026, 16,305 complete basic forms | $118,221 | $113,574 | 18.61% | 17.87% | 68.69% |

Test RMSE moved from $217,100 to $219,262 while top-1% MedAPE fell from 26.49% to 23.58%. The separate form range covered 89.14% of the 2024–25 sales. The app displays the form-adjusted estimate and range when all basic measurements are supplied and the PIN and optional overrides are blank. This estimate complements the primary hybrid and keeps the standard benchmark, comparisons and existing explanations tied to their original models. The adjusted predictor remains exploratory for entirely new areas and for future unseen data snapshots.

Reproduce using [the form study](../research_notes/form_adjustment_study.py). The script verifies the input bundle, selects the adjustment on development data, scores the two later cohorts, and publishes the model plus interval only when the held-out checks pass. Its artifacts go inside the selected hybrid bundle under `form/`. Use a fresh output path when comparing runs.

On the same 73,507 forms, observed range coverage rose from 82.20% with the original registry-calibrated band to 89.14% with the form-calibrated band. Median width increased from $243,057 to $286,619. A paired month-bootstrap estimated a 2024–25 MAE reduction of $3,535 with a 95% interval from $3,179 to $3,858.
