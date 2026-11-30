"""Refit the selected Cook County blend on the archived Kaggle inputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from kaggle.hybrid_train import digest
from src.config import ROOT, read_manifest

CANDIDATE = "Cat_LGBM_XGB_blend"
INPUTS = {
    "joined.parquet": (
        "data/interim/joined.parquet",
        "9947c5a225e1bf6201221648c2ebe311cfeb368cea696ccb8f0c79bf36013e48",
    ),
    "model_table_val.parquet": (
        "data/processed/model_table_val.parquet",
        "c89006fee3b383f4bf816a80f5763e24b49a1950c2e332c2596dfee34a331f5a",
    ),
}


def restore_inputs(source):
    for name, (relative, expected) in INPUTS.items():
        target = ROOT / relative
        if target.is_file():
            if digest(target) != expected:
                raise ValueError(f"Existing {relative} differs from the archived evaluation input")
            continue
        candidates = sorted(source.rglob(name))
        match = next((file for file in candidates if digest(file) == expected), None)
        if match is None:
            raise ValueError(f"Attach the pinned input for {name}. Found {len(candidates)} files with that name.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(match, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.exists():
        parser.error("Choose a fresh output directory")
    restore_inputs(args.input)

    command = [sys.executable, "-m", "src.models.hybrid", "--candidate", CANDIDATE, "--out", str(output),
               "--threads", str(args.threads)]
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1"), check=True)

    import pandas as pd

    manifest = read_manifest(output / "manifest.json")
    if manifest["candidate"] != CANDIDATE or manifest["feature_count"] != 102 or manifest["smoke"] != args.smoke:
        raise ValueError("Model manifest does not match the run specification")
    evaluation = pd.read_csv(output / "evaluation.csv")
    checks = {
        "test": 800 if args.smoke else 73_756,
        "drift_2026": 800 if args.smoke else 16_396,
    }
    scored = evaluation.loc[evaluation["period"].isin(checks) & evaluation["history"].isin(
        ["rolling", "fixed_June_2023"])]
    counts = scored.set_index(["period", "history"])["n"].to_dict()
    if counts != {(period, policy): n for period, n in checks.items()
                  for policy in ("rolling", "fixed_June_2023")}:
        raise ValueError(f"Unexpected scoring cohorts: {counts}")
    marker = {
        "status": "complete",
        "smoke": args.smoke,
        "candidate": CANDIDATE,
        "bundle_id": manifest["id"],
        "fit_rows": manifest["fit_rows"],
        "input_sha256": {name: spec[1] for name, spec in INPUTS.items()},
        "results": scored[["period", "history", "n", "MAE", "RMSE", "R2", "MedAPE", "coverage"]].to_dict("records"),
    }
    (output / "final_run_status.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(marker, indent=2), flush=True)


if __name__ == "__main__":
    main()

