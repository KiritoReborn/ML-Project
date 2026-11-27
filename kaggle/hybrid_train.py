"""Run the hybrid experiment from verified private Kaggle inputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

SETTINGS = None  # Replaced by hybrid_package.py.
RESULTS = ("selection.json", "development.csv", "evaluation.csv", "paired.csv",
           "manifest.json", "model.joblib", "history.parquet", "interval.json",
           "features.json", "predictions.parquet", "leaderboard.csv", "lag_sensitivity.csv")
BLOCKED_FEATURES = {
    "prox_num_foreclosure_in_half_mile_past_5_years",
    "prox_num_foreclosure_per_1000_pin_past_5_years",
    "prox_nearest_new_construction_km",
    "prox_nearest_vacant_land_km",
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_input(root, slug, filename, expected):
    matches = [path for path in root.rglob(filename) if slug in path.relative_to(root).parts[:-1]]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} in {slug}, found {matches}")
    actual = digest(matches[0])
    if actual != expected:
        raise RuntimeError(f"{slug}/{filename} SHA-256 was {actual}, expected {expected}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--skip-install", action="store_true", help="Use the current Python for local smoke tests")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if SETTINGS is None:
        parser.error("Build the upload script with hybrid_package.py")
    work = args.work.resolve()
    output = work / "hybrid-v1"
    marker = work / "hybrid_run.json"
    if output.exists() or marker.exists():
        parser.error("Choose an unused working directory")
    work.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    state = {"status": "running", "stage": "verify_inputs", "smoke": args.smoke,
             "signature": SETTINGS, "python": sys.version}

    def save():
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(marker)

    save()
    try:
        paths = {
            name: verified_input(args.input, spec["ref"].split("/")[1], spec["filename"], spec["sha256"])
            for name, spec in SETTINGS["inputs"].items()
        }
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", RE_QUICK="0",
                   OMP_NUM_THREADS=str(SETTINGS["threads"]), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="housing-hybrid-") as folder:
            project = Path(folder)
            with zipfile.ZipFile(paths["code"]) as bundle:
                bundle.extractall(project)
            for name in ("joined", "fred"):
                target = project / SETTINGS["inputs"][name]["destination"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(paths[name], target)

            def run(*command):
                subprocess.run(command, cwd=project, env=env, check=True)

            state["stage"] = "dependencies"
            save()
            if not args.skip_install:
                run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", "requirements.txt")
            inventory = json.loads(subprocess.check_output(
                [sys.executable, "-m", "src.models.hybrid", "--inventory"], cwd=project, env=env,
            ))
            if not inventory or any(BLOCKED_FEATURES.intersection(features) for features in inventory.values()):
                raise RuntimeError("Candidate inventory is missing or includes ineligible predictors")
            state["candidate_features"] = {name: len(features) for name, features in inventory.items()}
            if SETTINGS["gpu"]:
                state["gpu_probe"] = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                run(sys.executable, "-c",
                    "import json, numpy as np; "
                    "from src.models.hybrid import estimator; "
                    "x = np.random.default_rng(42).normal(size=(256, 4)); "
                    "y = x[:, 0] + 1; "
                    "xgb = estimator('xgb_abs', True, 4, True).fit(x, y); "
                    "device = json.loads(xgb.get_booster().save_config())['learner']['generic_param']['device']; "
                    "assert device.startswith('cuda'), device; "
                    "cat = estimator('cat_abs', True, 4, True).fit(x, y); "
                    "assert cat.get_param('task_type') == 'GPU'; "
                    "print(f'GPU fits checked: XGBoost absolute-loss {device}, CatBoost MAE GPU')")
            state["stage"] = "features"
            save()
            run(sys.executable, "-c",
                "from src.config import CFG, PROCESSED; "
                "from src.features.engineer import base_table, market_features; "
                "first, last = CFG['years']['train']; "
                "df = market_features(base_table(verbose=False), f'{last}-12-31'); "
                "df = df[df['sale_year'] >= first]; "
                "df.to_parquet(PROCESSED / 'model_table_val.parquet', index=False); "
                "print(f'Feature table rows: {len(df):,}')")
            state["model_table_sha256"] = digest(project / "data/processed/model_table_val.parquet")
            run(sys.executable, "-c",
                "import numpy as np, pandas as pd, sys; "
                "from src.models.data import split_of; "
                "p = pd.read_parquet('data/processed/model_table_val.parquet', "
                "columns=['sale_id', 'sale_date', 'sale_price']); "
                "p['split'] = split_of(p.sale_date); "
                "p = p[p.split.isin(['test', 'drift'])]; "
                "v = pd.read_parquet(sys.argv[1], columns=['sale_id', 'split', 'y']); "
                "m = p.merge(v, on=['sale_id', 'split'], how='outer', indicator=True, validate='one_to_one'); "
                "assert m._merge.eq('both').all() and np.allclose(m.sale_price, np.exp(m.y), rtol=0, atol=1e-5); "
                "assert m.groupby('split').size().to_dict() == {'drift': 16396, 'test': 73756}; "
                "print('Matched rebuilt cohorts to v3: 73,756 test and 16,396 drift sales')",
                str(paths["v3"].resolve()))
            state["dependencies"] = json.loads(subprocess.check_output(
                [sys.executable, "-m", "pip", "list", "--format", "json"], cwd=project, env=env,
            ))
            state["stage"] = "experiment"
            save()
            command = [
                sys.executable, "-m", "src.models.hybrid", "--out", str(output),
                "--threads", str(SETTINGS["threads"]),
            ]
            if SETTINGS["gpu"]:
                command.append("--gpu")
            if args.smoke:
                command.append("--smoke")
            else:
                command.extend(("--reference", f"v3={paths['v3'].resolve()}"))
            run(*command)

        state["stage"] = "verify_outputs"
        missing = sorted(name for name in RESULTS if not (output / name).is_file())
        if missing:
            raise RuntimeError(f"Hybrid experiment did not produce {missing}")
        state.update(
            status="complete",
            outputs={path.relative_to(work).as_posix(): digest(path)
                     for path in sorted(output.rglob("*")) if path.is_file()},
        )
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["elapsed_seconds"] = round(time.monotonic() - start, 2)
        save()


if __name__ == "__main__":
    main()
