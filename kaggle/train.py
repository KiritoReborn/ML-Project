"""Kaggle Python script. Pip installation and all model jobs run in fresh interpreters."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEFAULT_QUICK = False
RESUME_DATASET = None
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
START = time.monotonic()
OUTPUT_DIRS = ("reports", "docs", "artifacts", "data/processed")


def input_file(slug, filename):
    matches = [p for p in INPUT.rglob(filename) if slug in p.relative_to(INPUT).parts[:-1]]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} in {slug}, found {matches}")
    return matches[0]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def verify_outputs(folder, state):
    for name, size in state.get("output_sizes", {}).items():
        output = folder / name
        if not output.is_file() or output.stat().st_size != size:
            raise RuntimeError(f"Incomplete checkpoint: restore {name} from the previous output.")


def inventory():
    files = {}
    for folder in OUTPUT_DIRS:
        for path in (WORK / folder).rglob("*"):
            if path.is_file():
                stat = path.stat()
                files[path.relative_to(WORK).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", default=DEFAULT_QUICK)
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True,
                        help="Continue independent stages after failure (default).")
    parser.add_argument("--resume-from", type=Path, help="Previous private kernel output directory")
    args = parser.parse_args()
    os.chdir(WORK)
    bundle = input_file("re-price-code", "project.bundle")
    prepared = {Path("data/interim/joined.parquet"): input_file("re-price-prepared-data", "joined.parquet"),
                Path("data/raw/macro/fred.parquet"): input_file("re-price-prepared-data", "fred.parquet")}
    signature = {"quick": args.quick, "code": digest(bundle),
                 "inputs": {path.as_posix(): digest(source) for path, source in prepared.items()}}
    marker = WORK / "run_status.json"
    if RESUME_DATASET and not args.resume_from:
        args.resume_from = input_file(RESUME_DATASET.split("/")[-1], marker.name).parent
    if args.resume_from and not marker.exists():
        old = json.loads((args.resume_from / marker.name).read_text())
        if old["signature"] != signature:
            raise RuntimeError("Resume requires matching code, prepared inputs and quick/full mode.")
        verify_outputs(args.resume_from, old)
        for name in OUTPUT_DIRS:
            src = args.resume_from / name
            if src.is_dir():
                shutil.copytree(src, WORK / name, dirs_exist_ok=True)
        save(marker, old)
    state = json.loads(marker.read_text()) if marker.exists() else {"signature": signature, "completed": []}
    if state["signature"] != signature:
        raise RuntimeError("Working folder contains a different run. Start in a fresh session.")
    verify_outputs(WORK, state)
    state.update(status="running", failed=[], skipped=[])
    save(marker, state)
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            if name == "data/processed/feature_registry.csv" and "features" in state["completed"]:
                continue
            archive.extract(name, WORK)
    for path, source in prepared.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", RE_QUICK=str(int(args.quick)))
    python = sys.executable
    probe = """import numpy as np, shap, numba
from lightgbm import LGBMRegressor
x = np.arange(100, dtype=float).reshape(-1, 1)
model = LGBMRegressor(n_estimators=3, verbosity=-1).fit(x, x[:,0])
values = shap.TreeExplainer(model).shap_values(x[:2])
assert np.asarray(values).shape == (2,1) and np.isfinite(values).all()
print('Verified TreeExplainer', shap.__version__, np.__version__, numba.__version__)"""
    for name, cmd in [
        ("dependencies", ["-m", "pip", "install", "--no-cache-dir", "--upgrade",
                          "-r", "requirements.txt", "numba"]),
        ("TreeExplainer", ["-c", probe]),
    ]:
        if subprocess.run([python, *cmd], env=env).returncode:
            state.update(status="incomplete", failed=[name])
            save(marker, state)
            print(f"Stopped at {name}. Completed stage outputs are available for recovery.", flush=True)
            return
    sys.path.insert(0, str(WORK))
    from src.pipeline import NEEDS, STAGES

    # Complete the marked B/C/E outputs and app store before supplementary A/F.
    jobs = [(n, a) for n, a in STAGES if n not in {"build_dataset", "ablation", "explain"}]
    jobs.extend((n, a) for n, a in STAGES if n in {"ablation", "explain"})
    needs = dict(NEEDS)
    index = next(i for i, (n, _) in enumerate(jobs) if n == "benchmark")
    jobs[index:index+1] = [(name, ["src.models.benchmark", "--stages", part]) for name, part in
                           [("tune", "tune"), ("impute", "impute"), ("pca", "pca"), ("benchmark", "final")]]
    needs.update(tune=["features"], impute=["tune"], pca=["tune"], benchmark=["tune"])
    needs["report_figures"] = [*needs["report_figures"], "pca", "impute"]
    for name, command in jobs:
        if name in state["completed"]:
            continue
        if any(d in state["failed"] + state["skipped"] for d in needs.get(name, [])):
            state["skipped"].append(name)
            continue
        remaining = 11.5 * 3600 - (time.monotonic() - START)
        if remaining < 60:
            state["skipped"].append(name)
            continue
        print(f"Starting {name}", flush=True)
        start = time.monotonic()
        before = inventory()
        try:
            result = subprocess.run([python, "-m", *command], env=env, timeout=remaining)
            success = result.returncode == 0
        except subprocess.TimeoutExpired:
            success = False
        state.setdefault("stage_seconds", {})[name] = round(time.monotonic() - start, 1)
        state["completed" if success else "failed"].append(name)
        if success:
            for path, stamp in inventory().items():
                if stamp != before.get(path):
                    state.setdefault("output_sizes", {})[path] = stamp[0]
        save(marker, state)
        if not success and (name == "tests" or not args.keep_going):
            break
    state["status"] = "incomplete" if state["failed"] or state["skipped"] else "complete"
    save(marker, state)
    # Kaggle can now retain completed artifacts even when an independent stage failed.
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
