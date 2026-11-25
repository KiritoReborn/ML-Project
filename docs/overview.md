# Project overview

Predict the sale price of single-family and small multi-family homes from building
characteristics, location, amenity access, recent local market activity and macro conditions,
at the moment of sale. Also flag sales whose price differs sharply from the model's valuation.

## Scope
- **Sales:** Cook County Assessor recorded sales, 2015–2026, classes 202–212, 234, 278, 295
  (condominiums excluded: their characteristics come from a different, much sparser table).
- **Cleaning:** screened residential sales (≥ $10,000, warranty-type deeds, single parcel, no
  duplicate recordings, no land-only sales). Extreme and distressed sales are kept and flagged.
  Some surviving transactions may be non-arm's-length.
  Counts per step: `reports/cleaning_funnel.md`.
- **Size:** the previous real-data cleaning run recorded 548k screened sales including warm-up.
  The feature registry and dictionary show the earlier feature counts, with CPI rows removed.
  Regenerate them to measure feature coverage after the missing-value fix.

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
| Evaluation | $ and log metrics, tail errors, top-quartile classification, walk-forward by year, township-grouped CV | `src/evaluation/` |
| Analyses | EDA, feature-group ablation and selection, error analysis by segment, permutation importance / SHAP / PDP | `src/analysis/` |
| Valuation range | Nominal 90% range from separate calibration residuals of the saved model, by predicted-price bucket | `src/analysis/discrepancy.py` |
| App | Streamlit: valuation with range, model comparison, explanation, comparable sales, flag explorer, analysis gallery | `app/` |

Design choices and their reasons: `docs/decisions.md`. Leakage controls: `docs/leakage_audit.md`.

## Status
☑ done · ◐ implemented, waiting for the full run · ☐ to do

| Component | Status |
|---|---|
| Data download and source manifest | ☑ |
| Cleaning, as-of joins, feature engineering, data dictionary | ☑ |
| Leakage and component tests | ☑ |
| EDA outputs | ◐ |
| Benchmark (tuning, imputation, PCA, final test) | ◐ |
| Classification, walk-forward, spatial CV | ◐ |
| Ablation, error analysis, explainability | ◐ |
| Valuation ranges and flags | ◐ |
| App with trained models | ◐ |
| Results summary (`reports/results_digest.md`) | ◐ |
| Report and slides | ☐ |

## Open questions
- Optional: Census ACS tract features need a free `CENSUS_API_KEY`; without it the census group is skipped.
