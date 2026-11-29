"""Project paths and settings from configs/config.yaml."""
import hashlib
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


@lru_cache(maxsize=512)
def _content_hash(path, size, mtime_ns, ctime_ns):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _file_stamp(path):
    stat = path.stat()
    return _content_hash(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt", ".yaml"}


def _matches(path, stamp):
    """Exact hash, or for text files the same content with only CRLF/LF line endings changed."""
    if _file_stamp(path) == stamp:
        return True
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    data = path.read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    return stamp in {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def _relative(path, base):
    return Path(os.path.relpath(path, base)).as_posix()


def publish_manifest(path, files, **metadata):
    """Publish the completion marker only after all listed artifacts are written."""
    entries = {_relative(f, path.parent): _file_stamp(f) for f in files}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump({"files": entries, "id": uuid4().hex, **metadata}, tmp, indent=2)
    Path(tmp.name).replace(path)


def read_manifest(path, required=()):
    """Reject interrupted runs and artifacts replaced by a later stage or run."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        files = {name.replace(chr(92), "/"): stamp for name, stamp in manifest["files"].items()}
        if not all(_relative(f, path.parent) in files for f in required):
            raise ValueError("missing required files")
        if not files:
            raise ValueError("empty file list")
        for name, stamp in files.items():
            artifact = path.parent / name
            if isinstance(stamp, list):  # legacy size and nanosecond timestamp
                stat = artifact.stat()
                unchanged = [stat.st_size, stat.st_mtime_ns] == stamp
            else:
                unchanged = _matches(artifact, stamp)
            if not unchanged:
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
