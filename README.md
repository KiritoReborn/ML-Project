# Real Estate Price Prediction

[Final project report (PDF)](reports/Real_Estate_Valuation_Final_Report.pdf) · The PDF is also available
under **Methodology** in the Streamlit app.

The final predictor is an equal-weight blend of **tuned CatBoost, LightGBM and tuned XGBoost** with
102 original inputs, fitted on 396,105 sales to June 2023. On 73,756 sales from 2024–25:

| Market history used for 2024–25 sales | MAE | Median abs. % error | Within 10% | 90% range coverage |
|---|---:|---:|---:|---:|
| Frozen at June 2023 (training data only, comparable with the benchmark) | $90,218 | 16.10% | 32.71% | 85.50% |
| Updating as of each sale, 90 days late (how the app values a property) | **$80,493** | **13.42%** | **39.24%** | **89.63%** |

Both settings use earlier sales under their respective history rules. The frozen replay in the
table reuses the saved rolling-history range. A separate frozen-history calibration on
July-December 2023 increased its test coverage to 85.94%. The
[final selection](reports/final_model_selection.md) checked native CatBoost and a low-price
correction against this blend. The [initial blend study](reports/hybrid_improvement.md)
records the transition from the LightGBM-XGBoost pair.
[Earlier hybrid results](reports/hybrid_results.md) · [Earlier bundle retrieval](reports/hybrid_kaggle.md)

Hedonic valuation of residential property sales (2015–2026) from public assessor records, with
building characteristics, parcel location, amenity distances and lagged FRED macro series.
Models range from neighbourhood-median and OLS baselines to Random Forest and six boosting implementations,
evaluated on chronological splits with documented availability limits. A Streamlit app serves the
trained models with a calibrated price range, model comparison, SHAP explanations and comparable sales.

Overview and status: [docs/overview.md](docs/overview.md) · design decisions: [docs/decisions.md](docs/decisions.md) ·
Topic 7 evidence: [docs/topic7_rubric_review.md](docs/topic7_rubric_review.md)

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Running
```bash
python -m src.pipeline --download      # first time: download data (~2 GB, slow), then everything
python -m src.pipeline                 # rebuild features, train, evaluate, analyses
python -m src.pipeline --from benchmark
python -m src.pipeline --only eda,explain
python -m src.pipeline --list          # stage names
python -m src.pipeline --quick         # small samples and grids: fast end-to-end check
python -m src.pipeline --keep-going    # on a failure, skip only the stages that depend on it
python -m src.models.hybrid --out artifacts/hybrid-v1 --candidate Cat_LGBM_XGB_blend --threads 8 [--gpu]
streamlit run app/streamlit_app.py     # UI (needs a finished pipeline run and the hybrid bundle)
pytest -q tests
```
The pipeline does not build the served blend. The `src.models.hybrid` command above refits it into
`artifacts/hybrid-v1` from the prepared tables and `reports/metrics/hybrid_improvement/`, and the app
serves it when that folder holds a completed manifest; otherwise it falls back to the benchmark model.
XGBoost models trained on a GPU are rebuilt for the CPU when they load.

To train the optional [form-adjusted estimate](docs/topic7_rubric_review.md#validated-form-adjustment),
run `python -m research_notes.form_adjustment_study` with a verified three-model bundle and feature
store. Streamlit shows the extra estimate and its own range for complete basic forms without a PIN
or additional property overrides.

Data are not in Git. Every downloaded file is logged with its URL, query, row count and SHA-256 in
`data/manifests/sources.csv`.
The app validates the completed benchmark, interval and feature-store manifests against their
input and output files. Keep the generated data and outputs together. After rebuilding the
features, rerun the stages from `benchmark` before reopening the app.

For the prepared-data GPU run, build the private code dataset and kernel locally with the [Kaggle runner](kaggle/README.md). Its run status records resumable stage checkpoints.

## Data

[Outlier preprocessing audit](reports/outlier_preprocessing.md)

The reported benchmark and served models use the archived 505,335-sale model table. The
validated rebuild contains 504,953 sales and is staged separately for a future refit.

Residential sales from the Cook County Assessor (Illinois) open-data portal, joined with the
assessor's building characteristics, parcel locations and amenity distances, plus lagged FRED
macro series. Single-family and small multi-family homes, 2015–2026. Sources and caveats:
[docs/data_sources.md](docs/data_sources.md).

## Splits
| Split | Sales | Use |
|---|---|---|
| train | 2015–2022 (up to 100,000 stratified rows) | fit tuning candidates and final models |
| val | January–June 2023 | tune and select models, then add these rows to the final fit |
| cal | July–December 2023 | calibrate the interval on predictions from the saved final fit |
| test | 2024–2025 | final reporting |
| drift | 2026 (partial) | drift check |

2014 sales supply market-history warm-up. Development walk-forward scoring ends in 2022.

## Repository layout
```
configs/config.yaml        dataset IDs, property classes, split years, seed
src/
  config.py                paths and settings used by every module
  pipeline.py              end-to-end runner
  data/                    download (Socrata, FRED, ACS), cleaning and as-of joins
  features/                feature engineering, feature registry, data dictionary
  models/                  splits & loading, preprocessing, baselines, model zoo, benchmark
  evaluation/              metrics, price-band classification, walk-forward & spatial CV
  analysis/                EDA, ablation, error analysis, explainability,
                           intervals & over/under-valuation flags, benchmark figures
  inference/               feature store and prediction helpers for the app
app/                       Streamlit UI and its methodology text
tests/                     leakage and component tests
docs/                      overview, decisions, data sources, leakage audit, data dictionary
reports/                   generated results: metrics/*.csv, figures/*.png, summaries
data/                      raw / interim / processed data (git-ignored except manifests)
artifacts/                 trained models, feature store, predictions (git-ignored)
```
