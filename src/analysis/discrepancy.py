"""Calibrated 90% intervals and over/under-valuation flags.

The interval uses the 5th/95th percentiles of 2023 validation residuals within each predicted-price
decile (model fit on 2015-22). Flags are applied to 2024-25 test predictions of the final model.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGS, METRICS, MODELS, PREDICTIONS
from src.models.data import feature_lists, load
from src.models.zoo import BASELINES, make_pipeline, zoo


def main() -> None:
    val = pd.read_csv(METRICS / "benchmark_val.csv")
    val = val[~val.model.isin(BASELINES)]
    best_row = val.sort_values("MAE").iloc[0]
    name, params = best_row["model"], json.loads(best_row["params"])
    print("production model:", name, params)

    df = load("val")
    feats = feature_lists()
    cols = sum(feats, [])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    kind, scale, factory, _ = zoo(False)[name]
    pipe = make_pipeline(kind, scale, factory(**params), feats).fit(tr[cols], tr["y"])
    smear = float(np.mean(np.exp(tr["y"] - pipe.predict(tr[cols]))))
    pv = pipe.predict(va[cols]) + np.log(smear)
    res = va["y"].to_numpy() - pv
    edges = np.quantile(pv, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    dec = np.digitize(pv, edges[1:-1])
    lo = [float(np.quantile(res[dec == d], 0.05)) for d in range(10)]
    hi = [float(np.quantile(res[dec == d], 0.95)) for d in range(10)]
    interval = {"model": name, "level": 0.90, "pred_log_edges": edges[1:-1].tolist(),
                "res_q05": lo, "res_q95": hi, "global_q05": float(np.quantile(res, .05)),
                "global_q95": float(np.quantile(res, .95)), "calibration_period": "2023 (validation)"}
    (MODELS / "interval.json").write_text(json.dumps(interval, indent=2))

    # apply to test predictions of the final model
    p = pd.read_parquet(PREDICTIONS / "predictions_test.parquet")
    p = p[p.split == "test"].copy()
    p["pred"] = p[f"pred_{name}"]
    d = np.digitize(p["pred"], interval["pred_log_edges"])
    p["lo"] = p["pred"] + np.array(lo)[d]
    p["hi"] = p["pred"] + np.array(hi)[d]
    p["covered"] = (p["y"] >= p["lo"]) & (p["y"] <= p["hi"])
    p["residual"] = p["y"] - p["pred"]
    p["flag"] = np.select([p["y"] > p["hi"], p["y"] < p["lo"]],
                          ["sold above model value", "sold below model value"], "within expected range")
    p["pred_usd"] = np.exp(p["pred"]).round(-2)
    p["actual_usd"] = np.exp(p["y"]).round(-2)
    p["gap_pct"] = (p["actual_usd"] / p["pred_usd"] - 1).round(3)
    keep = ["sale_id", "sale_date", "township_code", "nbhd", "class", "lat", "lon", "char_bldg_sf",
            "age_at_sale", "flag_distressed", "actual_usd", "pred_usd", "gap_pct", "flag"]
    p[keep].to_parquet(PREDICTIONS / "discrepancy_flags.parquet", index=False)

    p["pred_decile"] = d
    cov = pd.concat([
        pd.DataFrame({"by": "overall", "group": ["all"], "coverage": [p.covered.mean()], "n": [len(p)]}),
        p.groupby("pred_decile").agg(coverage=("covered", "mean"), n=("y", "size")).reset_index()
         .rename(columns={"pred_decile": "group"}).assign(by="predicted_price_decile"),
        p.groupby("township_code").agg(coverage=("covered", "mean"), n=("y", "size")).reset_index()
         .rename(columns={"township_code": "group"}).assign(by="township"),
    ])
    cov.to_csv(METRICS / "interval_coverage.csv", index=False)
    print(f"90% interval empirical test coverage: {p.covered.mean():.3f}")
    print(p["flag"].value_counts(normalize=True))
    print("distressed share among 'sold below' flags:",
          p.loc[p.flag == "sold below model value", "flag_distressed"].mean().round(3),
          "vs overall", p.flag_distressed.mean().round(3))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    c = cov[cov.by == "predicted_price_decile"]
    ax[0].bar(c.group.astype(str), c.coverage); ax[0].axhline(.9, color="r", ls="--")
    ax[0].set_ylim(.5, 1); ax[0].set_title("Test coverage of 90% interval by predicted-price decile")
    s = p.sample(min(8000, len(p)), random_state=0)
    colors = s.flag.map({"sold above model value": "C3", "sold below model value": "C0", "within expected range": "0.7"})
    ax[1].scatter(s.pred, s.y, c=colors, s=2); ax[1].set_xlabel("predicted log price"); ax[1].set_ylabel("actual log price")
    ax[1].set_title("Flagged discrepancies (red: above, blue: below)")
    fig.tight_layout(); fig.savefig(FIGS / "P_interval_and_flags.png", dpi=120)


if __name__ == "__main__":
    main()
