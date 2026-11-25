"""Project paths and settings from configs/config.yaml."""
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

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

TUNING_MANIFEST = MODELS / "tuning_run.json"
RUN_MANIFEST = MODELS / "benchmark_run.json"
STORE_MANIFEST = FEATURE_STORE / "store_run.json"
INTERVAL_MANIFEST = MODELS / "interval_run.json"

for _p in (RAW, INTERIM, PROCESSED, MANIFESTS, MODELS, FEATURE_STORE, PREDICTIONS, METRICS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)


def _file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def publish_manifest(path, files, **metadata):
    """Publish the completion marker only after all listed artifacts are written."""
    entries = {os.path.relpath(f, path.parent): _file_stamp(f) for f in files}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump({"files": entries, "id": uuid4().hex, **metadata}, tmp, indent=2)
    Path(tmp.name).replace(path)


def read_manifest(path, required=()):
    """Reject interrupted runs and artifacts replaced by a later stage or run."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        files = manifest["files"]
        if not all(os.path.relpath(f, path.parent) in files for f in required):
            raise ValueError("missing required files")
        if not files or any(_file_stamp(path.parent / f) != stamp for f, stamp in files.items()):
            raise ValueError("files changed")
        return manifest
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Incomplete or stale artifacts ({path.name}). Rerun the producing pipeline stage.") from exc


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
