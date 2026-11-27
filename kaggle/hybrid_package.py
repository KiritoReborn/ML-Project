"""Build a deterministic private hybrid Kaggle package without API calls."""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

if __package__:
    from .hybrid_train import digest
else:
    from hybrid_train import digest

ROOT = Path(__file__).resolve().parents[1]
OWNER = "kiritoreborn"
CODE = f"{OWNER}/re-price-hybrid-code"
PREPARED = f"{OWNER}/re-price-prepared-data/1"
V3 = f"{OWNER}/re-price-train/3"
KERNEL = f"{OWNER}/re-price-hybrid"


def bundle_members():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "src", "configs"], cwd=ROOT)
    paths = {name for name in tracked.decode().split("\0") if name.endswith((".py", ".yaml"))}
    paths.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "src").rglob("hybrid*.py"))
    paths.update({
        "requirements.txt",
        "reports/hybrid_protocol.md",
        "reports/metrics/compact_features.csv",
        "data/processed/feature_registry.csv",
        "research_notes/Best methods for house price prediction/chicago_hpi_releases.py",
    })
    if "src/models/hybrid.py" not in paths:
        raise FileNotFoundError("Hybrid experiment source is required")
    return sorted(paths)


def package(output, gpu=False, threads=4, code_version=1):
    members = [(name, (ROOT / name).read_bytes()) for name in bundle_members()]
    output.mkdir(parents=True, exist_ok=False)
    dataset, kernel = output / "dataset", output / "kernel"
    dataset.mkdir()
    kernel.mkdir()
    bundle = dataset / "project.bundle"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name, contents in members:
            archive.writestr(zipfile.ZipInfo(name), contents, compress_type=zipfile.ZIP_DEFLATED)

    def metadata(path, values):
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    code = f"{CODE}/{code_version}"
    metadata(dataset / "dataset-metadata.json",
             {"id": CODE, "title": "RE Price Hybrid Code", "licenses": [{"name": "other"}]})
    kernel_metadata = {
        "id": KERNEL, "title": "RE Price Hybrid", "code_file": "train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
        "dataset_sources": [code, PREPARED], "kernel_sources": [V3],
    }
    if gpu:
        kernel_metadata["machine_shape"] = "NvidiaTeslaT4"
    metadata(kernel / "kernel-metadata.json", kernel_metadata)
    settings = {
        "gpu": gpu, "threads": threads,
        "inputs": {
            "code": {"ref": code, "filename": "project.bundle", "sha256": digest(bundle)},
            "joined": {"ref": PREPARED, "filename": "joined.parquet", "destination": "data/interim/joined.parquet",
                       "sha256": "9947c5a225e1bf6201221648c2ebe311cfeb368cea696ccb8f0c79bf36013e48"},
            "fred": {"ref": PREPARED, "filename": "fred.parquet", "destination": "data/raw/macro/fred.parquet",
                     "sha256": "263bc7067a7625a9c1018f58e93f3fc593610ee0cdf69695ffef11700c286b6f"},
            "v3": {"ref": V3, "filename": "predictions_test.parquet",
                   "sha256": "1a975d32eb76f72974de74b298bce1c13339e709474126a48858e60c3ccfb8bf"},
        },
    }
    source = Path(__file__).with_name("hybrid_train.py").read_text(encoding="utf-8")
    token = "SETTINGS = None  # Replaced by hybrid_package.py."
    if source.count(token) != 1:
        raise ValueError("Expected one hybrid settings template marker")
    (kernel / "train.py").write_text(source.replace(token, f"SETTINGS = {settings!r}"), encoding="utf-8")
    print(f"Built {len(members)} bundle members, SHA-256 {settings['inputs']['code']['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--code-version", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.code_version < 1:
        parser.error("--threads and --code-version must be positive")
    package(args.output, args.gpu, args.threads, args.code_version)
