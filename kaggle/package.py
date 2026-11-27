"""Build offline upload folders. Never contacts Kaggle."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "kiritoreborn"


def package(output, quick=False, resume_dataset=None):
    # Restrict the bundle to version-controlled code, including current working-tree edits.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src", "app", "configs", "tests"], cwd=ROOT)
    files = [Path(p) for p in tracked.decode().split("\0") if p]
    files = [p for p in files if p.suffix in {".py", ".yaml"} or p == Path("app/methodology.md")]
    files.extend(map(Path, ["requirements.txt", "data/processed/feature_registry.csv"]))
    dataset, kernel = output / "dataset", output / "kernel"
    output.mkdir(parents=True, exist_ok=True)
    if any(p.exists() and any(p.iterdir()) for p in (dataset, kernel)):
        raise SystemExit("Choose an empty output directory to avoid including stale upload files.")
    dataset.mkdir(exist_ok=True)
    kernel.mkdir(exist_ok=True)
    with zipfile.ZipFile(dataset / "project.bundle", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            # Stable bytes let a repaired session resume with the same bundle.
            entry = zipfile.ZipInfo(path.as_posix())
            archive.writestr(entry, (ROOT / path).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    def metadata(path, values):
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    metadata(dataset / "dataset-metadata.json", {"id": f"{OWNER}/re-price-code",
             "title": "RE Price Code", "licenses": [{"name": "other"}]})
    data = [f"{OWNER}/re-price-code", f"{OWNER}/re-price-prepared-data"]
    if resume_dataset:
        data.append(resume_dataset)
    metadata(kernel / "kernel-metadata.json", {"id": f"{OWNER}/re-price-train", "title": "RE Price Train",
             "code_file": "train.py", "language": "python", "kernel_type": "script", "is_private": True,
             "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
             "dataset_sources": data})
    source = (Path(__file__).parent / "train.py").read_text(encoding="utf-8")
    source = source.replace("DEFAULT_QUICK = False", f"DEFAULT_QUICK = {quick!r}")
    source = source.replace("RESUME_DATASET = None", f"RESUME_DATASET = {resume_dataset!r}")
    (kernel / "train.py").write_text(source, encoding="utf-8")
    print(f"Prepared {len(files)} files in {dataset} and a private GPU script in {kernel}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume-dataset", help="Private dataset of a previous run's entire working folder")
    args = parser.parse_args()
    package(args.output, args.quick, args.resume_dataset)
