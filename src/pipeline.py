"""Run the whole project end to end, or a slice of it.

    python -m src.pipeline                      # everything except downloads
    python -m src.pipeline --download           # include the (slow) data downloads
    python -m src.pipeline --from benchmark     # resume from a stage
    python -m src.pipeline --only eda,explain   # run selected stages
    python -m src.pipeline --quick              # small samples and grids, for a fast end-to-end check
    python -m src.pipeline --keep-going         # on failure, skip only the stages that depend on it
    python -m src.pipeline --list
"""
from __future__ import annotations

import argparse
import os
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
# stage -> stages whose outputs it reads
NEEDS = {
    "features": ["build_dataset"],
    "data_dictionary": ["features"],
    "eda": ["features"],
    "benchmark": ["features"],
    "classification": ["benchmark"],
    "generalisation": ["features"],
    "discrepancy": ["benchmark"],
    "ablation": ["benchmark"],
    "error_analysis": ["benchmark"],
    "explain": ["benchmark"],
    "report_figures": ["benchmark"],
    "feature_store": ["features"],
}


def run(name: str, args: list[str], env: dict) -> bool:
    print(f"\n=== {name} === {time.strftime('%H:%M:%S')}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env)
    ok = r.returncode == 0
    print(f"--- {name} {'done' if ok else f'FAILED (exit {r.returncode})'} in {time.time() - t:.0f}s", flush=True)
    return ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--only")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    every = DOWNLOAD + STAGES
    if a.list:
        print("\n".join(n for n, _ in every))
        return
    stages = (DOWNLOAD if a.download else []) + STAGES
    names = [n for n, _ in stages]
    if a.only:
        wanted = a.only.split(",")
        unknown = set(wanted) - {n for n, _ in every}
        if unknown:
            sys.exit(f"unknown stage(s): {', '.join(sorted(unknown))}")
        stages = [s for s in every if s[0] in wanted]
    elif a.start:
        if a.start not in names:
            sys.exit(f"unknown stage: {a.start}")
        stages = stages[names.index(a.start):]

    # stage output goes to log files on Windows too, where the default code page cannot print
    # characters such as arrows; force UTF-8 for every child process
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if a.quick:
        env["RE_QUICK"] = "1"
    failed, skipped = [], []
    for name, args in stages:
        blocked = [d for d in NEEDS.get(name, []) if d in failed or d in skipped]
        if blocked:
            print(f"\n=== {name} === skipped (needs {', '.join(blocked)})", flush=True)
            skipped.append(name)
            continue
        if not run(name, args, env):
            failed.append(name)
            if not a.keep_going:
                sys.exit(f"stage '{name}' failed; resume with: python -m src.pipeline --from {name}")
    if failed or skipped:
        print(f"\nFailed: {', '.join(failed) or '-'}   Skipped: {', '.join(skipped) or '-'}")
        sys.exit(1)
    print("\nDone. Launch the UI with: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
