"""Run the whole project end to end, or a slice of it.

    python -m src.pipeline                      # everything except downloads
    python -m src.pipeline --download           # include the (slow) data downloads
    python -m src.pipeline --from benchmark     # resume from a stage
    python -m src.pipeline --only eda,explain   # run selected stages
    python -m src.pipeline --list
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src.config import ROOT

DOWNLOAD = [
    ("download_sales", ["src.data.download", "--what", "sales"]),
    ("download_chars", ["src.data.download", "--what", "chars", "--years", "2014-2026"]),
    ("download_universe", ["src.data.download", "--what", "universe", "--years", "2014-2025"]),
    ("download_proximity_a", ["src.data.download", "--what", "proximity", "--years", "2014-2018"]),
    ("download_proximity_b", ["src.data.download", "--what", "proximity", "--years", "2020-2020"]),
    ("download_proximity_c", ["src.data.download", "--what", "proximity", "--years", "2022-2022"]),
    ("download_proximity_d", ["src.data.download", "--what", "proximity", "--years", "2024-2024"]),
    ("download_external", ["src.data.external"]),
]
STAGES = [
    ("tests", ["pytest", "-q", "tests"]),
    ("build_dataset", ["src.data.build_dataset"]),
    ("features", ["src.features.engineer"]),
    ("data_dictionary", ["src.features.data_dictionary"]),
    ("eda", ["src.analysis.eda"]),
    ("benchmark", ["src.models.benchmark"]),
    ("classification", ["src.evaluation.classification"]),
    ("generalisation", ["src.evaluation.generalisation"]),
    ("discrepancy", ["src.analysis.discrepancy"]),
    ("ablation", ["src.analysis.ablation"]),
    ("error_analysis", ["src.analysis.error_analysis"]),
    ("explain", ["src.analysis.explain"]),
    ("report_figures", ["src.analysis.report_figures"]),
    ("feature_store", ["src.inference.feature_store"]),
]


def run(name: str, args: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"stage '{name}' failed (exit {r.returncode})")
    print(f"--- {name} done in {time.time() - t:.0f}s", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    stages = (DOWNLOAD if a.download else []) + STAGES
    names = [n for n, _ in stages]
    if a.list:
        print("\n".join(n for n, _ in DOWNLOAD + STAGES))
        return
    if a.only:
        wanted = a.only.split(",")
        unknown = set(wanted) - set(n for n, _ in DOWNLOAD + STAGES)
        if unknown:
            sys.exit(f"unknown stage(s): {', '.join(sorted(unknown))}")
        stages = [s for s in DOWNLOAD + STAGES if s[0] in wanted]
    elif a.start:
        if a.start not in names:
            sys.exit(f"unknown stage: {a.start}")
        stages = stages[names.index(a.start):]
    for name, args in stages:
        run(name, args)
    print("\nDone. Launch the UI with: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
