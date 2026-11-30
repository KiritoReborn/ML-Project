# Project overview

Predict the sale price of single-family and small multi-family homes from building
characteristics, location, amenity access and recent local market activity (the benchmark also uses
macro series), at the moment of sale. Also flag sales whose price differs sharply from the model's valuation.

The app's selected model is an equal-weight blend of tuned CatBoost, LightGBM and tuned XGBoost
on 102 original inputs, none of them FRED macro or ACS series, with its own calibrated range.
On 2024–25 sales the primary result, with sale history frozen at June 2023, is **$90,218 MAE**.
The app instead updates history 90 days after each sale; that deployment scenario scores $80,493,
and the 90 days is an [assumption that looks optimistic](leakage_audit.md#when-sales-become-visible).
The tables below describe the broader benchmark pipeline (137 inputs).
[Blend study and served bundle](../reports/hybrid_improvement.md) · [Earlier hybrid results](../reports/hybrid_results.md)

A later experiment adds assessments, permits and violations; it helps only the rolling scenario
([v2](valuation_v2.md)).

## Scope
- **Sales:** county assessor recorded sales, 2015–2026, classes 202–212, 234, 278, 295
  (condominiums excluded: their characteristics come from a different, much sparser table).
- **Cleaning:** screened residential sales (≥ $10,000, warranty-type deeds, single parcel, no
  duplicate recordings, no land-only sales). Extreme and distressed sales are kept and flagged.
  Some surviving transactions may be non-arm's-length.
  Counts per step: `reports/cleaning_funnel.md`.
- **Size:** the prepared snapshot contains 505,335 modelling sales and 137 usable features.
  Additional 2014 sales supply history for the first modelling year. The feature registry
  and generated EDA summary give the feature decisions and split counts for each run.

## Approach
| Step | What | Where |
|---|---|---|
| Joins | Building, location and amenity tables joined on PIN + latest tax year ≤ sale year | `src/data/build_dataset.py` |
| Features | Building, location, amenity distances, calendar, prior-sales market statistics, lagged macro | `src/features/engineer.py` |
| Target | log(sale price); Duan smearing for fitted regressions and raw back-transformation for the two median baselines | `src/evaluation/metrics.py` |
| Splits | train 2015–22 · val Jan–Jun 2023 · cal Jul–Dec 2023 · test 2024–25 · drift 2026 | `src/models/data.py` |
| Preprocessing | median / iterative imputation, one-hot (low cardinality), frequency encoding (high cardinality), scaling — fit on train only | `src/models/preprocessing.py` |
| Baselines | global median, neighbourhood median of prior sales, OLS on core features | `src/models/baselines.py` |
| Models | Ridge, Lasso, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost; PCA with vs without | `src/models/zoo.py`, `benchmark.py` |
| Served model | CatBoost + LightGBM + XGBoost blend on all sales to June 2023, rolling as-of history with a 90-day lag | `src/models/hybrid.py`, `src/models/hybrid_history.py` |
| Evaluation | $ and log metrics, tail errors, top-quartile classification, walk-forward by year, township-grouped CV | `src/evaluation/` |
| Marked analyses | B compares observed and predicted values, including high-price sales. C compares accuracy, fit time, prediction time and size. E compares errors across segments. | `src/analysis/`, `reports/results_digest.md` |
| Supporting analyses | A covers ablation and feature selection. F covers permutation importance, SHAP, partial dependence and ICE. | `src/analysis/` |
| Valuation range | Nominal 90% range from separate calibration residuals of the saved model, by predicted-price bucket | `src/analysis/discrepancy.py` |
| App | Streamlit: valuation with range, model comparison, explanation, comparable sales, flag explorer, analysis gallery | `app/` |

Design choices and their reasons: `docs/decisions.md`. Leakage controls: `docs/leakage_audit.md`.

## Status
☑ done · ☐ to do

| Component | Status |
|---|---|
| Data download and source manifest | ☑ |
| Cleaning, as-of joins, feature engineering, data dictionary | ☑ |
| Leakage and component tests | ☑ |
| EDA outputs | ☑ |
| Benchmark (tuning, imputation, PCA, final test) | ☑ |
| Classification, walk-forward, spatial CV | ☑ |
| Ablation, error analysis, explainability | ☑ |
| Valuation ranges and flags | ☑ |
| App with trained models | ☑ |
| Full hybrid comparison and Streamlit serving check | ☑ |
| Results summary (`reports/results_digest.md`) | ☑ |
| Final report ([PDF](../reports/Real_Estate_Valuation_Final_Report.pdf)); slides kept outside the repository | ☑ |

## Open questions
- The prepared snapshot contains no optional ACS tract features. Its neighbourhood inputs come from assessor geography, proximity and prior sales. Adding ACS would require matching the tract geography and verifying the release date for each vintage.
