"""Project paths and settings from configs/config.yaml."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
SEED = CFG["seed"]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"

# large, regenerable outputs (not in git)
ARTIFACTS = ROOT / "artifacts"
MODELS = ARTIFACTS / "models"
FEATURE_STORE = ARTIFACTS / "feature_store"
PREDICTIONS = ARTIFACTS / "predictions"

# small results that are committed
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
FIGS = REPORTS / "figures"
DOCS = ROOT / "docs"

for _p in (RAW, INTERIM, PROCESSED, MANIFESTS, MODELS, FEATURE_STORE, PREDICTIONS, METRICS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)
