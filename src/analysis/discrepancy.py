"""Calibrated 90% intervals and over/under-valuation flags.

Calibrate on July–December 2023 predictions from the same final fit used for testing and serving.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (FIGS, INTERVAL_MANIFEST, METRICS, MODELS, PREDICTIONS, RUN_MANIFEST,
                        publish_manifest, read_manifest)
from src.models.benchmark import CAL_PREDICTIONS, TEST_PREDICTIONS


def residual_bands(pred, residual):
    cuts = np.unique(np.quantile(pred, np.arange(1, 10) / 10, method="inverted_cdf"))
    edges = cuts[cuts > np.min(pred)]
    buckets = np.digitize(pred, edges)
    global_band = np.quantile(residual, [.05, .95])
    bands = []
    for i in range(len(edges) + 1):
        r = residual[buckets == i]
        bands.append(np.quantile(r, [.05, .95]) if len(r) >= 30 else global_band)
    lo, hi = np.asarray(bands).T
    return edges.tolist(), lo.tolist(), hi.tolist()


def main() -> None:
    INTERVAL_MANIFEST.unlink(missing_ok=True)
    run = read_manifest(RUN_MANIFEST, [CAL_PREDICTIONS, TEST_PREDICTIONS])
    name = run["production"]
    cal = pd.read_parquet(CAL_PREDICTIONS)
    edges, lo, hi = residual_bands(cal["pred"].to_numpy(), (cal["y"] - cal["pred"]).to_numpy())
    interval = {"model": name, "level": 0.90, "pred_log_edges": edges, "res_q05": lo, "res_q95": hi,
                "calibration_period": "July–December 2023", "calibration_rows": len(cal)}

    # Apply the fixed calibration bands to the final model's test and drift predictions.
    p = pd.read_parquet(TEST_PREDICTIONS)
    p["pred"] = p[f"pred_{name}"]
    d = np.digitize(p["pred"], interval["pred_log_edges"])
    p["lo"] = p["pred"] + np.array(lo)[d]
    p["hi"] = p["pred"] + np.array(hi)[d]
    p["upper_miss"] = p["y"] > p["hi"]
    p["lower_miss"] = p["y"] < p["lo"]
    p["covered"] = (p["y"] >= p["lo"]) & (p["y"] <= p["hi"])
    p["width_usd"] = np.exp(p["hi"]) - np.exp(p["lo"])
    p["relative_width"] = p["width_usd"] / np.exp(p["pred"])
    p["predicted_price_bucket"] = d + 1
    p["property_type"] = np.where(p["is_multifamily"] == 1, "multi-family", "single-family")
    p["overall"] = "all"
    cov = pd.concat([
        p.groupby(["split", col]).agg(coverage=("covered", "mean"), n=("y", "size"),
                                     upper_miss_rate=("upper_miss", "mean"),
                                     lower_miss_rate=("lower_miss", "mean"),
                                     median_width_usd=("width_usd", "median"),
                                     median_relative_width=("relative_width", "median"))
         .reset_index().rename(columns={col: "group"}).assign(by=col)
        for col in ["overall", "predicted_price_bucket", "township_code", "sale_year", "property_type"]
    ], ignore_index=True)
    cov.to_csv(METRICS / "interval_coverage.csv", index=False)

    p = p[p.split == "test"].copy()
    p["residual"] = p["y"] - p["pred"]
    p["flag"] = np.select([p["upper_miss"], p["lower_miss"]],
                          ["sold above model value", "sold below model value"], "within expected range")
    p["pred_usd"] = np.exp(p["pred"]).round(-2)
    p["actual_usd"] = np.exp(p["y"]).round(-2)
    p["gap_pct"] = (p["actual_usd"] / p["pred_usd"] - 1).round(3)
    keep = ["sale_id", "sale_date", "township_code", "nbhd", "class", "lat", "lon", "char_bldg_sf",
            "age_at_sale", "flag_distressed", "actual_usd", "pred_usd", "gap_pct", "flag"]
    p[keep].to_parquet(PREDICTIONS / "discrepancy_flags.parquet", index=False)

    print(f"90% interval empirical test coverage: {p.covered.mean():.3f}")
    print(p["flag"].value_counts(normalize=True))
    print("distressed share among 'sold below' flags:",
          p.loc[p.flag == "sold below model value", "flag_distressed"].mean().round(3),
          "vs overall", p.flag_distressed.mean().round(3))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    c = cov[(cov.split == "test") & (cov.by == "predicted_price_bucket")]
    ax[0].bar(c.group.astype(str), c.coverage); ax[0].axhline(.9, color="r", ls="--")
    ax[0].set_ylim(0, 1); ax[0].set_title("Test coverage of 90% interval by predicted-price bucket")
    s = p.sample(min(8000, len(p)), random_state=0)
    colors = s.flag.map({"sold above model value": "C3", "sold below model value": "C0", "within expected range": "0.7"})
    ax[1].scatter(s.pred, s.y, c=colors, s=2); ax[1].set_xlabel("predicted log price"); ax[1].set_ylabel("actual log price")
    ax[1].set_title("Flagged discrepancies (red: above, blue: below)")
    fig.tight_layout(); fig.savefig(FIGS / "P_interval_and_flags.png", dpi=120); plt.close(fig)
    (MODELS / "interval.json").write_text(json.dumps(interval, indent=2))
    publish_manifest(INTERVAL_MANIFEST, [RUN_MANIFEST, MODELS / "interval.json",
                                        PREDICTIONS / "discrepancy_flags.parquet",
                                        METRICS / "interval_coverage.csv", FIGS / "P_interval_and_flags.png"],
                     benchmark_id=run["id"])


if __name__ == "__main__":
    main()
