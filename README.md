# Real Estate Price Prediction

Hedonic valuation of single-family and small multi-family home sales in Cook County, Illinois
(2015–2026), from public assessor records. The model estimates the sale price at the time of sale,
gives a price range, and flags recorded prices that fall outside it. AIT 511 Machine Learning, Topic 7.

**[Final project report (PDF)](reports/Real_Estate_Valuation_Final_Report.pdf)** ·
[Project overview](docs/overview.md) · [Design decisions](docs/decisions.md) ·
[Leakage audit](docs/leakage_audit.md) · [Rubric evidence](docs/topic7_rubric_review.md)

<img src="reports/figures/ui_valuation.jpg" alt="Streamlit valuation page: property inputs, estimated price and price range" width="640">

## Results

The final model is an equal-weight blend of **tuned CatBoost, LightGBM and tuned XGBoost** with 102
inputs, fitted on 396,105 sales to June 2023. On 73,756 sales from 2024–25:

| Market history used for 2024–25 sales | MAE | Median abs. % error | Within 10% | 90% range coverage |
|---|---:|---:|---:|---:|
| **Primary:** frozen at June 2023 (training data only) | **$90,218** | **16.10%** | **32.71%** | **85.50%** |
| Scenario: updated as of each sale, assumed 90 days late (how the app values a property) | $80,493 | 13.42% | 39.24% | 89.63% |

- **Read the rolling row as optimistic.** The county publishes no availability date for a sale, and
  recent portal load dates suggest many sales appear
  [later than 90 days](docs/leakage_audit.md#when-sales-become-visible).
- Earlier versions of the project had already reported on 2024–25, so it is not a fresh holdout.
- The frozen replay reuses the rolling-history price range. A separate frozen-history calibration on
  July–December 2023 gives 85.94% coverage
  ([how it was measured](docs/topic7_rubric_review.md#point-recalibration-and-uncertainty); its
  per-sale output is not committed).
- On 2026 sales (to 14 September) MAE is $116,861 frozen and $92,831 rolling.

For the viva, Section 6 of the PDF (error analysis) compares both history policies on the same sales.
Among the 3,700 sales in the cheapest 5%, median absolute percentage error is **72.26% frozen**
and **85.77% rolling**. Rolling history improves overall accuracy but raises error in this segment.
Small recorded prices amplify percentage errors. A flagged sale warrants review of the deed and
property condition. [Verified segment results](reports/metrics/served_segment_errors.csv)

### Model benchmark

All 13 models use the same 119,110 fitting sales and 73,756 test sales from 2024–25. The full
feature set has 137 inputs; the county-median, neighbourhood-median and core-OLS baselines use fewer
by design. The final blend fits more sales on fewer inputs, so it is not a like-for-like row in this
table.

| Model | MAE | Median abs. % error | R² |
|---|---:|---:|---:|
| Hist. Gradient Boosting | $94,617 | 16.51% | 0.764 |
| LightGBM | $94,842 | 16.57% | 0.765 |
| XGBoost | $95,813 | 17.20% | 0.793 |
| CatBoost | $96,418 | 17.44% | 0.796 |
| Random Forest | $104,079 | 18.51% | 0.734 |
| Ridge | $108,665 | 19.42% | 0.788 |
| Neighbourhood median (baseline) | $152,993 | 25.00% | 0.526 |

The report has all 13, plus PCA, price-band classification, walk-forward and held-out-township
results. Blend choice: [final selection](reports/final_model_selection.md),
[blend study](reports/hybrid_improvement.md).

### Experiment: richer data and neural networks (v2)

v2 adds two-year-old assessed values, building permits, violations and nearby sales, and blends six
neural networks with CatBoost and LightGBM. **It is not adopted.**

| Later sales | Final blend MAE | v2 MAE |
|---|---:|---:|
| 2024–25, frozen history (primary) | $90,218 | $90,600 (no clear difference) |
| 2024–25, rolling scenario | $80,493 | $76,896 |
| 2026, frozen history | $116,861 | $119,877 |
| 2026, rolling scenario | $92,831 | $90,682 |

Method, intervals and the other datasets screened: [docs/valuation_v2.md](docs/valuation_v2.md).

## Quick start

Tested with Python 3.13. Data and trained models are not in Git, so a fresh clone has to build them
first (about 2 GB of downloads; a full run takes hours).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.pipeline --download      # download data, build features, train, evaluate, analyse
python -m src.models.hybrid --out artifacts/hybrid-v1 --candidate Cat_LGBM_XGB_blend --threads 8   # add --gpu if available
streamlit run app/streamlit_app.py
```

The pipeline does not build the served blend; the `src.models.hybrid` command does. The app serves it
when `artifacts/hybrid-v1` holds a completed manifest. Otherwise it falls back to the compact model
(`python -m src.models.compact`) and then to the benchmark model.
XGBoost models trained on a GPU are rebuilt for the CPU when they load.

## The app

| Page | What it shows |
|---|---|
| Valuation | Estimate and range for a property chosen by township, neighbourhood, class, date and building details |
| Model comparison | Test metrics for every model, with the frozen and rolling results of the served blend |
| Explanation | SHAP contributions behind the current estimate |
| Comparable sales | Nearby earlier sales on a map |
| Price gaps | Recorded prices above or below the model range; leads to investigate, not proof of mispricing |
| Analyses | Figures and tables from the analysis stages, including v2 |
| Methodology | Method text and the report PDF |

## More commands

```bash
python -m src.pipeline                      # rebuild from downloaded data
python -m src.pipeline --from benchmark
python -m src.pipeline --only eda,explain
python -m src.pipeline --list               # stage names
python -m src.pipeline --quick              # small samples and grids: fast end-to-end check
python -m src.pipeline --keep-going         # on a failure, skip only the stages that depend on it
python -m src.analysis.final_report         # rebuild the report PDF (needs Edge or Chrome)
python -m src.analysis.served_segments      # verify and regenerate the report's error-analysis (Section 6) inputs from the archived bundle and data
pytest -q                                   # tests
```

- After rebuilding features, rerun the stages from `benchmark` before reopening the app. The app checks
  manifests of the benchmark, interval and feature store against their files, so keep them together.
- Every download is logged with URL, query, row count and SHA-256 in `data/manifests/sources.csv`.
- The optional [form-adjusted estimate](docs/topic7_rubric_review.md#validated-form-adjustment) is
  trained with `python -m research_notes.form_adjustment_study` once the blend and feature store exist.
- GPU runs on Kaggle: [kaggle/README.md](kaggle/README.md). v2 steps:
  [docs/valuation_v2.md](docs/valuation_v2.md).

## Data

Cook County Assessor open data (sales, building characteristics, parcel locations, amenity
distances). Single-family and small multi-family classes; condominiums are excluded. The benchmark
also uses lagged FRED macro series; the served blend uses no FRED or ACS series
([why](docs/decisions.md#why-the-served-inputs-differ-from-the-benchmark)).

The reported models use an archived 505,335-sale table. A cleaned rebuild with 504,953 sales is
verified and kept for a future refit. Sources, caveats and reuse terms (several third-party layers are
**not verified**): [docs/data_sources.md](docs/data_sources.md).
[Outlier preprocessing audit](reports/outlier_preprocessing.md)

| Split | Sales dated | Use |
|---|---|---|
| train | 2015–2022 | fit tuning candidates and final models (benchmark samples up to 100,000 rows) |
| val | January–June 2023 | tune and select, then added to the final fit |
| cal | July–December 2023 | calibrate the price range |
| test | 2024–2025 | final reporting |
| drift | 2026 (partial) | drift check |

2014 sales only warm up the market history. Walk-forward scoring during development ends in 2022.

## Limitations

- Interior condition, renovation quality and listing information are not observed. The cheapest and
  most expensive homes are valued poorly.
- This is a retrospective backtest: when each record became publicly available cannot be verified.
- Price ranges under-cover as the market moves; refit and recalibrate before any real use.
- Unseen townships are much harder than known neighbourhoods.

## Repository layout

```
configs/config.yaml   dataset IDs, property classes, split years, seed
src/
  pipeline.py         end-to-end runner
  data/               downloads, cleaning, as-of joins
  features/           feature engineering, registry, data dictionary
  models/             splits, preprocessing, baselines, benchmark, served blend, v2
  evaluation/         metrics, classification, walk-forward and spatial CV
  analysis/           EDA, ablation, errors, explainability, ranges and flags, report builder
  inference/          feature store and prediction helpers for the app
app/                  Streamlit UI and methodology text
tests/                leakage and component tests
docs/                 overview, decisions, data sources, leakage audit, v2
reports/              report PDF, metrics/*.csv, figures/, study notes
kaggle/               private Kaggle runners
research_notes/       one-off studies
data/, artifacts/     data and trained models (git-ignored except manifests)
```
