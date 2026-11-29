# Real Estate Price Prediction

Hedonic valuation of residential property sales (2015–2026) from public assessor records, with
building characteristics, parcel location, amenity distances and lagged FRED macro series.
Models range from neighbourhood-median and OLS baselines to Random Forest and six boosting libraries,
evaluated on a strict chronological split with leakage-safe features. A Streamlit app serves the
trained models with a calibrated price range, model comparison, SHAP explanations and comparable sales.

Overview and status: [docs/overview.md](docs/overview.md) · design decisions: [docs/decisions.md](docs/decisions.md)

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
streamlit run app/streamlit_app.py     # UI (needs a finished pipeline run)
pytest -q tests
```
Data are not in Git. Every downloaded file is logged with its URL, query, row count and SHA-256 in
`data/manifests/sources.csv`.

## Data
Residential sales from the Cook County Assessor (Illinois) open-data portal, joined with the
assessor's building characteristics, parcel locations and amenity distances, plus lagged FRED
macro series. Single-family and small multi-family homes, 2015–2026. Sources and caveats:
[docs/data_sources.md](docs/data_sources.md).

## Splits
| Split | Sales | Use |
|---|---|---|
| train | 2015–2022 (200k stratified sample) | fitting |
| val | 2023 | tuning, model selection, interval calibration |
| test | 2024–2025 | final reporting (final models refit on 2015–2023) |
| drift | 2026 (partial) | drift check |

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
