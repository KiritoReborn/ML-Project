"""Error breakdown of the test-period predictions by segment, for every model.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS, FIGS, METRICS, RUN_MANIFEST, read_manifest
from src.evaluation.metrics import ratio_metrics
from src.models.benchmark import TEST_PREDICTIONS
from src.models.data import price_deciles

sns.set_theme(style="whitegrid")
BLEND = "Blend_rolling"  # served blend; its market history keeps updating through the test period


def add_served_blend(p):
    """Join the served blend's test predictions by sale ID when a full bundle is present."""
    folder = Path(os.environ.get("RE_HYBRID_BUNDLE", ARTIFACTS / "hybrid-v1"))
    try:
        manifest = read_manifest(folder / "manifest.json", [folder / "predictions.parquet"])
    except (RuntimeError, OSError, ValueError):
        return p
    if manifest.get("smoke") is not False:
        return p
    blend = pd.read_parquet(folder / "predictions.parquet", columns=["sale_id", "period", "prediction"])
    blend = blend.loc[blend.period.eq("test")].set_index("sale_id").prediction
    matched = p.sale_id.map(blend)
    if matched.isna().any():
        print(f"skip {BLEND}: {int(matched.isna().sum())} test sales have no blend prediction")
        return p
    return p.assign(**{f"pred_{BLEND}": np.log(matched.to_numpy())})


SEGMENT_TITLES = {"price_decile": "price decile", "price_segment": "price segment", "sale_type": "sale type",
                  "age_band": "building age", "dist_band": "distance to downtown", "property_type": "property type"}


def segment_heatmaps(seg, models):
    for by, title in SEGMENT_TITLES.items():
        t = seg[seg.by == by].set_index("segment")[models]
        if t.empty or t.isna().all().all():
            print(f"skip heatmap {by}: no data")
            continue
        # the extra height leaves room for the rotated model names under the cells
        fig, ax = plt.subplots(figsize=(13, .55 * len(t) + 3.5))
        sns.heatmap(t * 100, annot=True, fmt=".0f", cmap="Reds", ax=ax, cbar_kws={"label": "MedAPE %"})
        ax.set_ylabel(""); ax.tick_params(axis="y", rotation=0)
        ax.set_title(f"Median absolute % error by {title} (test 2024-25)")
        fig.tight_layout(); fig.savefig(FIGS / f"E_medape_by_{by}.png", dpi=120); plt.close(fig)


def main() -> None:
    run = read_manifest(RUN_MANIFEST, [TEST_PREDICTIONS])
    p = pd.read_parquet(TEST_PREDICTIONS)
    p = add_served_blend(p[p["split"] == "test"].copy())
    models = [c.removeprefix("pred_") for c in p.columns if c.startswith("pred_")]
    y = np.exp(p["y"])
    for m in models:
        pr = np.exp(p[f"pred_{m}"])
        p[f"ape_{m}"] = (pr - y).abs() / y
        p[f"res_{m}"] = p["y"] - p[f"pred_{m}"]  # log residual: + => sold above prediction
    p["price_decile"] = price_deciles(y)
    p["price_segment"] = np.select([y >= y.quantile(.99), y >= y.quantile(.95), y <= y.quantile(.05)],
                                   ["top 1% (luxury)", "top 1-5%", "bottom 5%"], "middle 90%")
    p["age_band"] = pd.cut(p["age_at_sale"], [-np.inf, 10, 30, 60, 90, np.inf], labels=["0-10", "11-30", "31-60", "61-90", "90+"])
    p["sale_type"] = np.where(p["flag_distressed"], "distress proxy (judicial/sheriff/special warranty)", "regular")
    p["property_type"] = np.where(p["is_multifamily"] == 1, "multi-family (2-6 units)", "single-family")
    p["dist_band"] = pd.cut(p["dist_loop_km"], [-np.inf, 10, 20, 30, 45, np.inf], labels=["<10km", "10-20", "20-30", "30-45", "45+"])

    # segment tables (MedAPE) for every model
    seg_tables, ratio_rows = [], []
    for by in ["sale_year", "price_decile", "price_segment", "property_type", "class", "age_band",
               "sale_type", "dist_band", "township_code"]:
        g = p.groupby(by, observed=True, dropna=False)
        for label, group in g:
            actual = y.loc[group.index].to_numpy()
            for m in models:
                prediction = np.exp(group[f"pred_{m}"].to_numpy())
                ratio_rows.append({"by": by, "segment": str(label), "model": m, "n": len(group),
                                   "within_10pct": (group[f"ape_{m}"] <= 0.10).mean(),
                                   **ratio_metrics(actual, prediction)})
        t = pd.DataFrame({m: g[f"ape_{m}"].median() for m in models})
        t["n"] = g.size()
        t.insert(0, "segment", t.index.astype(str))
        t.insert(0, "by", by)
        seg_tables.append(t.reset_index(drop=True))
    seg = pd.concat(seg_tables, ignore_index=True)
    seg.to_csv(METRICS / "E_segment_medape.csv", index=False)
    pd.DataFrame(ratio_rows).to_csv(METRICS / "E_segment_ratios.csv", index=False)

    segment_heatmaps(seg, models)

    # Held-out errors for the model selected on validation.
    best = run["production"]
    tw = p.groupby("township_code").agg(lat=("lat", "median"), lon=("lon", "median"),
                                        medape=(f"ape_{best}", "median"), n=("y", "size"))
    fig, ax = plt.subplots(figsize=(7, 8))
    sc = ax.scatter(tw.lon, tw.lat, c=tw.medape * 100, s=tw.n / 20, cmap="Reds")
    fig.colorbar(sc, label="MedAPE %"); ax.set_title(f"{best}: error by township (size = #sales)")
    fig.tight_layout(); fig.savefig(FIGS / "E_township_error_map.png", dpi=120); plt.close(fig)

    # actual vs predicted & residuals for each model
    s = p.sample(min(15000, len(p)), random_state=0)
    high = p.loc[y >= y.quantile(.95)]
    for sample, name, title in [(s, "E_actual_vs_pred_all_models", "Test sales"),
                                (high, "B_high_value_actual_vs_pred", "Highest 5% of observed test prices")]:
        rows = int(np.ceil(len(models) / 4))
        fig, axes = plt.subplots(rows, 4, figsize=(16, 3.5 * rows), sharex=True, sharey=True)
        actual = np.exp(sample["y"]) / 1e6
        for axis, model in zip(axes.flat, models):
            axis.scatter(actual, np.exp(sample[f"pred_{model}"]) / 1e6, s=2, alpha=.25)
            axis.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "r--", lw=1)
            axis.set(xscale="log", yscale="log", title=model)
        for axis in list(axes.flat)[len(models):]:
            axis.set_visible(False)
        fig.suptitle(title)
        fig.supxlabel("Observed price ($ millions, log scale)")
        fig.supylabel("Predicted price ($ millions, log scale)")
        fig.tight_layout()
        fig.savefig(FIGS / f"{name}.png", dpi=110)
        plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].scatter(s[f"pred_{best}"], s[f"res_{best}"], s=1, alpha=.25); ax[0].axhline(0, color="r")
    ax[0].set_xlabel("predicted log price"); ax[0].set_ylabel("log residual"); ax[0].set_title(f"{best}: residuals vs predicted")
    for m in ["NbhdMedian", "Ridge", "RandomForest", best]:
        if f"ape_{m}" in p:
            sns.ecdfplot(p[f"ape_{m}"].clip(upper=1), ax=ax[1], label=m)
    ax[1].set_xlabel("absolute % error (clipped at 100%)"); ax[1].legend(); ax[1].set_title("Error distribution (ECDF)")
    fig.tight_layout(); fig.savefig(FIGS / "E_residuals_best.png", dpi=120); plt.close(fig)

    # Jaccard overlap of each model's worst-5% errors
    worst = {m: set(p.index[p[f"ape_{m}"] >= p[f"ape_{m}"].quantile(.95)]) for m in models}
    J = pd.DataFrame([[len(worst[a] & worst[b]) / len(worst[a] | worst[b]) for b in models] for a in models],
                     index=models, columns=models)
    J.to_csv(METRICS / "E_worst5_overlap_jaccard.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(J, annot=True, fmt=".2f", cmap="Blues", ax=ax); ax.set_title("Overlap (Jaccard) of each model's worst-5% errors")
    fig.tight_layout(); fig.savefig(FIGS / "E_worst_overlap.png", dpi=120); plt.close(fig)

    # records that are in the worst 5% for most models
    p["n_models_worst"] = sum(p.index.isin(list(w)).astype(int) for w in worst.values())
    hard = p["n_models_worst"] >= 0.75 * len(models)
    prof_cols = ["char_bldg_sf", "age_at_sale", "dist_loop_km", "flag_distressed", "flag_extreme_low",
                 "flag_extreme_high", "is_multifamily"]
    prof = pd.DataFrame({"hard_cases": p.loc[hard, prof_cols].mean(), "all_test": p[prof_cols].mean()})
    prof.loc["actual_price_median"] = [y[hard].median(), y.median()]
    prof.loc["n"] = [hard.sum(), len(p)]
    prof.loc["share_sold_above_prediction"] = [(p.loc[hard, f"res_{best}"] > 0).mean(), (p[f"res_{best}"] > 0).mean()]
    prof.to_csv(METRICS / "E_hard_case_profile.csv")

    # largest errors, without identifiers
    top = p.sort_values(f"ape_{best}", ascending=False).head(25)
    top_tbl = pd.DataFrame({
        "sale_year": top.sale_year, "township": top.township_code, "class": top["class"],
        "bldg_sqft": top.char_bldg_sf, "age": top.age_at_sale, "distressed": top.flag_distressed,
        "actual_usd": np.exp(top.y).round(-3), f"pred_{best}_usd": np.exp(top[f"pred_{best}"]).round(-3),
        "APE": top[f"ape_{best}"].round(2), "n_models_in_worst5": top.n_models_worst})
    top_tbl.to_csv(METRICS / "E_top_errors.csv", index=False)
    print(seg[seg.by.isin(["price_segment", "sale_type"])].to_string())
    print(prof)


if __name__ == "__main__":
    main()
