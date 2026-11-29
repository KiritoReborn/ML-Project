"""Project paths and settings from configs/config.yaml."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
SEED = CFG["seed"]

# small samples and grids for a fast end-to-end check (python -m src.pipeline --quick)
QUICK = os.environ.get("RE_QUICK") == "1"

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


@lru_cache(maxsize=1)
def gpu_available() -> bool:
    """True if use_gpu is set and XGBoost and CatBoost can both train on CUDA."""
    if not CFG.get("use_gpu", False) or os.environ.get("RE_NO_GPU") == "1":
        return False
    try:
        import numpy as np
        from catboost import CatBoostRegressor
        from xgboost import XGBRegressor
        X = np.random.default_rng(0).random((200, 4))
        XGBRegressor(n_estimators=2, device="cuda").fit(X, X[:, 0])
        CatBoostRegressor(iterations=2, task_type="GPU", verbose=0, allow_writing_files=False).fit(X, X[:, 0])
        return True
    except Exception:
        return False
