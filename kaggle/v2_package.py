"""Write the private Kaggle upload folders for a v2 search or final fit.

    python kaggle/v2_package.py data   --out DIR [--include-later]
    python kaggle/v2_package.py kernel --out DIR --name re-price-v2-cat --jobs jobs.json
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

OWNER = "kiritoreborn"
ROOT = Path(__file__).resolve().parents[1]
MATRICES = ROOT / "data/processed/v2"
DEV_END = pd.Timestamp("2023-07-01")


def data(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rolling = pd.read_parquet(MATRICES / "rolling.parquet")
    if not args.include_later:  # search kernels never receive calibration, test or drift sales
        rolling = rolling[rolling.sale_date < DEV_END]
    rolling.to_parquet(out / "rolling.parquet", index=False)
    names = ["frozen_2021", "frozen_2022", "frozen_2023H1"] + (["frozen_later"] if args.include_later else [])
    for name in names:
        shutil.copy(MATRICES / f"{name}.parquet", out / f"{name}.parquet")
    shutil.copy(MATRICES / "feature_sets.json", out / "feature_sets.json")
    slug = "re-price-v2-all" if args.include_later else "re-price-v2-dev"
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"id": f"{OWNER}/{slug}", "title": slug, "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(slug, f"{len(rolling):,} rolling rows")


def kernel(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.jobs.read_text())
    code = (ROOT / "kaggle/v2_train.py").read_text(encoding="utf-8")
    marker = "EMBEDDED_JOBS = []  # replaced when a Kaggle kernel is packaged"
    if marker not in code:
        raise ValueError("Job marker missing from v2_train.py")
    code = code.replace(marker, f"EMBEDDED_JOBS = json.loads(r'''{json.dumps(jobs)}''')")
    (out / "main.py").write_text(code, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{args.name}", "title": args.name, "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
        "enable_internet": False, "dataset_sources": [f"{OWNER}/{args.dataset}"]}), encoding="utf-8")
    print(args.name, len(jobs), "jobs")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("data")
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--include-later", action="store_true")
    two = commands.add_parser("kernel")
    two.add_argument("--out", type=Path, required=True)
    two.add_argument("--name", required=True)
    two.add_argument("--jobs", type=Path, required=True)
    two.add_argument("--dataset", default="re-price-v2-dev")
    args = parser.parse_args()
    {"data": data, "kernel": kernel}[args.command](args)


if __name__ == "__main__":
    main()
