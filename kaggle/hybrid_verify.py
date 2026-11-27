"""Verify a downloaded full hybrid run and print its locked result."""

import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from xgboost import Booster

if __package__:
    from .hybrid_train import BLOCKED_FEATURES, RESULTS, digest
else:
    from hybrid_train import BLOCKED_FEATURES, RESULTS, digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(root, files):
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise RuntimeError(f"File failed SHA-256 verification: {name}")


def load_cpu_model(path):
    """Recover GPU-trained trees from the model portion of XGBoost's snapshot."""
    original = Booster.__setstate__

    def restore(booster, state):
        raw = state.get("handle")
        if not raw:
            return original(booster, state)
        raw = bytes(raw)
        # The pinned XGBoost version uses a length-prefixed UBJSON key.
        key = b"\x00\x00\x00\x05Model"
        start = raw.find(key, 26)
        if start == -1 or raw[start + len(key):start + len(key) + 1] != b"{":
            return original(booster, state)
        restored = Booster()
        restored.load_model(bytearray(raw[start + len(key):-1]))
        restored.set_param({"device": "cpu"})
        booster.__dict__.update(state, handle=restored.handle)
        restored.handle = None

    with patch.object(Booster, "__setstate__", restore):
        model = joblib.load(path)
    return model


def verify(root, bundle, cpu_output=None):
    marker = read(root / "hybrid_run.json")
    if marker["status"] != "complete" or marker["smoke"]:
        raise RuntimeError(f"Expected a completed full experiment, got {marker['status']!r}")
    if marker["signature"]["inputs"]["code"]["sha256"] != digest(bundle):
        raise RuntimeError("Kaggle executed a different code bundle")
    verify_files(root, marker["outputs"])
    output = root / "hybrid-v1"
    manifest = read(output / "manifest.json")
    verify_files(output, manifest["files"])
    if not set(RESULTS).difference({"manifest.json"}).issubset(manifest["files"]):
        raise RuntimeError("The model manifest omits required experiment files")
    selection = read(output / "selection.json")
    if selection["candidate"] != manifest["candidate"] or selection["smoke"] or manifest["smoke"]:
        raise RuntimeError("Locked selection and full model manifest disagree")
    if manifest["references"]["v3"] != marker["signature"]["inputs"]["v3"]["sha256"]:
        raise RuntimeError("Model paired against a different v3 prediction file")
    feature_list = sum(read(output / "features.json").values(), [])
    if BLOCKED_FEATURES.intersection(feature_list) or len(feature_list) != selection["features"]:
        raise RuntimeError("Selected model feature inventory failed verification")
    model = (load_cpu_model(output / "model.joblib") if cpu_output
             else joblib.load(output / "model.joblib"))
    interval = read(output / "interval.json")
    if (model["candidate"] != selection["candidate"] or sum(model["groups"], []) != feature_list
            or interval["model"] != selection["candidate"]
            or interval["calibration_rows"] != manifest["calibration_rows"]):
        raise RuntimeError("Saved model or calibration interval disagrees with the selection manifest")

    metrics = pd.read_csv(output / "evaluation.csv")
    sensitivity = pd.read_csv(output / "lag_sensitivity.csv")
    expected_replays = {("2022", 180), ("2022", 270), ("2023H1", 180), ("2023H1", 270)}
    if set(zip(sensitivity.fold, sensitivity.lag_days)) != expected_replays or len(sensitivity) != 4:
        raise RuntimeError("Development lag replays are incomplete")
    predictions = pd.read_parquet(output / "predictions.parquet")
    paired = pd.read_csv(output / "paired.csv")
    v3 = paired.loc[paired.reference.eq("v3")].set_index("period")
    for period, count in {"test": 73_756, "drift_2026": 16_396}.items():
        cohort = predictions.loc[predictions.period.eq(period)]
        recorded = metrics.loc[metrics.period.eq(period) & metrics.history.eq(manifest["history_mode"])]
        mae = (cohort.prediction - cohort.sale_price).abs().mean()
        if (len(cohort) != count or not cohort.sale_id.is_unique or len(recorded) != 1
                or not np.isclose(mae, recorded.MAE.iloc[0]) or v3.loc[period, "n"] != count
                or not np.isclose(mae, v3.loc[period, "hybrid_MAE"])):
            raise RuntimeError(f"{period} metrics or paired cohort failed verification")

    print(f"Verified {len(marker['outputs'])} runner hashes and {len(manifest['files'])} model hashes")
    print(f"{selection['candidate']}, {len(feature_list)} predictors, fit {manifest['fit_rows']:,} sales")
    print(metrics.loc[metrics.period.isin(v3.index), ["period", "history", "MAE", "MedAPE",
                                                     "within_10pct", "coverage"]].to_string(index=False))
    print(v3.to_string())
    print(sensitivity[["fold", "lag_days", "delta_MAE", "ci_low", "ci_high"]].to_string(index=False))
    if cpu_output:
        from src.models.hybrid import MarketHistory, predict_valuation, read_prepared

        history = MarketHistory(pd.read_parquet(output / "history.parquet"), manifest["snapshot"],
                                manifest["lag_days"])
        matrix = read_prepared("2024-01-01").set_index("sale_id", drop=False)
        rows = matrix.loc[predictions.sale_id]
        if not np.array_equal(rows.sale_price.to_numpy(), predictions.sale_price.to_numpy()):
            raise RuntimeError("Local prepared sales disagree with the Kaggle scoring cohort")
        predicted = predict_valuation(model, history, rows.reset_index(drop=True))
        relative_error = np.abs(predicted / predictions.prediction.to_numpy() - 1.0).max()
        if relative_error > 1e-4 or not np.isfinite(relative_error):
            raise RuntimeError(f"CPU replay failed prediction parity: {relative_error:.3g}")
        cpu_output.mkdir(parents=True, exist_ok=False)
        for name in manifest["files"]:
            if name != "model.joblib":
                shutil.copyfile(output / name, cpu_output / name)
        portable_path = cpu_output / "model.joblib"
        joblib.dump(model, portable_path, compress=3)
        joblib.load(portable_path)
        original_sha = manifest["files"]["model.joblib"]
        manifest["files"]["model.joblib"] = digest(portable_path)
        manifest["cpu_export"] = {"original_model_sha256": original_sha,
                                  "verified_rows": len(predictions),
                                  "max_relative_prediction_difference": float(relative_error)}
        (cpu_output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_files(cpu_output, manifest["files"])
        print(f"CPU bundle verified on {len(predictions):,} sales, maximum relative difference {relative_error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--cpu-output", type=Path, help="Export and replay-check a CPU-compatible copy")
    args = parser.parse_args()
    verify(args.download, args.bundle, args.cpu_output)
