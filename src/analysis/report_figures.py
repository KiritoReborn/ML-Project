"""Benchmark figures (reports/figures/B_*.png) and reports/results_digest.md.
"""
from __future__ import annotations

import os
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGS, METRICS, REPORTS, RUN_MANIFEST, read_manifest
from src.evaluation.generalisation import WALK_YEARS

sns.set_theme(style="whitegrid")


def _save(fig, name):
    fig.tight_layout(); fig.savefig(FIGS / f"B_{name}.png", dpi=130); plt.close(fig)


def period_comparison(per):
    periods = ["train_insample", "val_2023", "test", "drift_2026"]
    piv = per.pivot_table(index="model", columns="split", values="MedAPE")
    return piv.reindex(columns=[s for s in periods if s in piv])


def spatial_summary(folds):
    averages = folds.groupby("model")[["MAE", "MedAPE", "R2"]].mean().sort_values("MAE")
    fig, ax = plt.subplots(figsize=(10, 4))
    (averages["MedAPE"] * 100).plot.barh(ax=ax)
    ax.set_xlabel("Mean fold MedAPE (%)")
    ax.set_title("Five township holdouts with fold-specific price history")
    _save(fig, "spatial_cv")
    return [
        "## Spatial generalisation (5-fold GroupKFold by township, training period)\n",
        "Each fold rebuilds price history from fitting rows and excludes any fitting sale whose "
        "parcel appears in validation. The table gives the unweighted mean of each fold metric.\n",
        averages.to_markdown(floatfmt=",.3f"), "",
    ]


def main() -> None:
    run = read_manifest(RUN_MANIFEST, [METRICS / "benchmark_test.csv"])
    mode = "Quick" if run["quick"] else "Full"
    md = [f"# {mode} run results digest\n"]
    b = pd.read_csv(METRICS / "benchmark_test.csv")
    test = b[b.split == "test"].sort_values("MAE")
    cols = ["model", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "log_RMSE", "log_R2",
            "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "top1_MAE", "fit_s",
            "median_ratio", "COD", "PRD", "PRB"]
    md += ["## Test period 2024–2025\n",
           f"Final fit: {run['fit_rows']:,} rows from sampled 2015–2022 plus January–June 2023.\n",
           test[[col for col in cols if col in test]].to_markdown(index=False, floatfmt=",.3f"), ""]
    nb = test.set_index("model").loc["NbhdMedian", "MAE"]
    beat = test[test.MAE < nb].model.tolist()
    md.append(f"Models beating the neighbourhood-median baseline (MAE ${nb:,.0f}): {', '.join(beat)}\n")

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, m, fmt in zip(ax, ["MAE", "MedAPE", "top5_MedAPE"], ["$", "%", "%"]):
        t = test.sort_values(m)
        a.barh(t.model, t[m] * (100 if fmt == "%" else 1)); a.invert_yaxis()
        a.set_title(f"Test {m}" + (" (%)" if fmt == "%" else " ($)"))
    _save(fig, "test_metrics")

    # period comparison: train in-sample vs validation (tuning) vs test vs 2026 drift
    v = pd.read_csv(METRICS / "benchmark_val.csv").sort_values("MAE").groupby("model").first().reset_index()
    v["split"] = "val_2023"
    per = pd.concat([b[b.split.isin(["train_insample", "test", "drift_2026"])], v])
    piv = period_comparison(per)
    piv = piv.loc[test.model]
    md += ["## MedAPE by period (train in-sample → later periods)\n", piv.to_markdown(floatfmt=".3f"), ""]
    fig, ax = plt.subplots(figsize=(13, 5)); (piv * 100).plot.bar(ax=ax)
    ax.set_ylabel("MedAPE %"); ax.set_title("Performance decay from training period to later periods"); _save(fig, "period_decay")

    p = METRICS / "pca_variance.csv"
    if p.exists():
        ev = pd.read_csv(p)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ax[0].bar(ev.component[:40], ev.explained_variance_ratio[:40]); ax[0].set_title("PCA scree (first 40 components)")
        ax[1].plot(ev.component, ev.cumulative); [ax[1].axhline(t, ls="--", c="gray") for t in (.9, .95, .99)]
        ax[1].set_title("Cumulative explained variance (fit on training period only)"); _save(fig, "pca_scree")
        pc = pd.read_csv(METRICS / "pca_comparison.csv")
        fig, ax = plt.subplots(figsize=(11, 4.5))
        pc.pivot(index="model", columns="pca", values="MAE").plot.bar(ax=ax); ax.set_ylabel("validation MAE ($)")
        ax.set_title("With vs without PCA (95% variance)"); _save(fig, "pca_with_without")
        n95 = int((ev.cumulative < .95).sum() + 1)
        md += [f"## PCA\n{len(ev)} transformed inputs; {n95} components explain 95% of variance.\n",
               pc[["model", "pca", "n_inputs", "MAE", "MedAPE", "R2", "fit_s"]].to_markdown(index=False, floatfmt=",.3f"), ""]

    p = METRICS / "imputation_comparison.csv"
    if p.exists():
        im = pd.read_csv(p)
        md += ["## Imputation strategies (validation)\n", im[["imputer", "model", "MAE", "MedAPE", "R2", "fit_s"]].to_markdown(index=False, floatfmt=",.3f"), ""]

        for model, scores in im.groupby("model"):
            winner = scores.loc[scores.MAE.idxmin()]
            median = scores.loc[scores.imputer == "median"].iloc[0]
            md.append(f"{model}: the lowest validation MAE came from {winner.imputer} "
                      f"(${winner.MAE:,.0f}, {winner.fit_s:.1f} s to fit). Median imputation "
                      f"gave ${median.MAE:,.0f} in {median.fit_s:.1f} s.\n")
        md.append("The common benchmark uses training medians, explicit indicators for key missing "
                  "fields and categorical missing levels. This keeps the inputs comparable for PCA, "
                  "linear models and trees, and avoids iterative regression during app inference. "
                  "The median baselines use their own fallback rules.\n")

    p = METRICS / "walkforward.csv"
    if p.exists():
        w = pd.read_csv(p)
        w = w[w["test_year"].isin(WALK_YEARS)]
        if len(w):
            fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
            for a, metric in zip(ax, ["MedAPE", "MAE"]):
                sns.lineplot(data=w, x="test_year", y=metric, hue="model", marker="o", ax=a)
                a.set_title(f"Development walk-forward {metric}")
            _save(fig, "walkforward")
            md += ["## Development walk-forward (fit on earlier years, score on year Y)\n",
                   w.pivot(index="test_year", columns="model", values="MedAPE").to_markdown(floatfmt=".3f"), ""]

    spatial = METRICS / "spatial_cv.csv"
    if spatial.exists():
        md += spatial_summary(pd.read_csv(spatial))

    p = METRICS / "classification_benchmark.csv"
    if p.exists():
        c = pd.read_csv(p).sort_values("F1", ascending=False)
        fig, ax = plt.subplots(figsize=(12, 5))
        c.set_index(c.approach.str[:7] + " · " + c.model)[["precision", "recall", "F1", "PR_AUC"]].plot.bar(ax=ax)
        ax.set_title(f"Top-quartile price band (≥ ${c.threshold_usd.iloc[0]:,.0f}) on test"); _save(fig, "classification")
        md += ["## Price-band classification (test)\n",
               "The threshold is the 75th percentile of final fitting prices. PR_AUC is "
               "average precision. Test prevalence is the constant-score reference for average precision.\n",
               c.to_markdown(index=False, floatfmt=".3f"), ""]
        ce = pd.read_csv(METRICS / "classification_efficiency.csv").merge(
            c.loc[c.approach == "direct_classifier", ["model", "F1", "PR_AUC"]], on="model")
        md += ["### Direct-classifier efficiency\n", ce.to_markdown(index=False, floatfmt=".3f"), ""]
        quickest = ce.loc[ce.fit_s.idxmin()]
        best_ap = ce.loc[ce.PR_AUC.idxmax()]
        md.append(f"The fastest direct classifier to fit ({quickest.model}, {quickest.fit_s:.2f} s) "
                  f"scored {quickest.PR_AUC:.3f} average precision. The highest observed test "
                  f"average precision was {best_ap.PR_AUC:.3f} for {best_ap.model} "
                  f"({best_ap.fit_s:.2f} s fit, {best_ap.predict_ms_per_1k:.2f} ms per 1,000 rows).\n")
        errs = pd.read_csv(METRICS / "classification_segment_errors.csv")
        tail = errs[errs.by == "price_segment"].pivot(index=["approach", "model"],
                                                     columns="segment", values="error_rate")
        md += ["### Price-band error rate by observed price segment\n",
               tail.to_markdown(floatfmt=".3f"), ""]
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.heatmap(tail * 100, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "Error (%)"})
        ax.set_title("Price-band classification errors on test sales")
        _save(fig, "class_band_errors")
        md.append("For the highest observed prices these errors are missed positives. "
                  "For the lowest prices they are false positives when below the fitting threshold. "
                  "The segment CSV includes the four confusion counts for every model.\n")

    p = METRICS / "efficiency.csv"
    if p.exists():
        e = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(e.fit_s, e.test_MAE, s=40 + 20 * e.size_mb)
        for r in e.itertuples():
            ax.annotate(r.model, (r.fit_s, r.test_MAE), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel("training time (s, log)"); ax.set_ylabel("test MAE ($)")
        ax.set_title("Accuracy vs computational cost (bubble = model size)"); _save(fig, "efficiency")
        md += ["## Efficiency\n", e.to_markdown(index=False, floatfmt=",.3f"), ""]
        md.append(f"Run host: {platform.system()} {platform.machine()}, {os.cpu_count()} visible logical "
                  "CPUs. GPU-enabled estimators are XGBoost and CatBoost when the CUDA probe passes.\n")
        prod = e.set_index("model").loc[run["production"]]
        fast = e.loc[e.fit_s.idxmin()]
        md.append(f"The validation-selected {run['production']} took {prod.fit_s:.2f} s to fit "
                  f"and {prod.predict_ms_per_1k:.2f} ms per 1,000 test rows. The fastest fit "
                  f"({fast.model}) gave test MAE ${fast.test_MAE:,.0f} versus ${prod.test_MAE:,.0f}. "
                  "Timings include preprocessing, exclude disk I/O, and measure batched predictions. "
                  "Size is the compressed fitted pipeline in decimal MB.\n")
    ratios = pd.read_csv(METRICS / "E_segment_ratios.csv")
    tail = ratios[(ratios.by == "price_segment") & (ratios.segment == "top 1% (luxury)")]
    md += ["## High-value sales and segment errors\n",
           "On the high-value actual-versus-predicted plot, points below the diagonal have "
           "underpredicted prices. A median predicted/actual ratio below one indicates the same "
           "direction for a typical sale in this segment. Conditioning on high observed prices "
           "can itself produce apparent underprediction. The `Blend_rolling` row comes from an "
           "earlier fit of the blend; final-model segment results are in "
           "`reports/metrics/served_segment_errors.csv`.\n",
           tail[["model", "n", "median_ratio", "within_10pct"]].to_markdown(index=False, floatfmt=".3f"), ""]
    for model in ["Median", run["production"]]:
        r = tail[tail.model == model].iloc[0]
        md.append(f"For {model}, the median predicted-to-observed price ratio in the luxury "
                  f"tail was {r.median_ratio:.2f}, and {r.within_10pct:.1%} of predictions "
                  "were within 10% of the observed price.\n")
    seg = pd.read_csv(METRICS / "E_segment_medape.csv")
    for by in ["property_type", "sale_type", "sale_year", "township_code"]:
        sub = seg[(seg.by == by) & (seg.n >= 30)]
        if not sub.empty:
            r = sub.loc[sub[run["production"]].idxmax()]
            md.append(f"For {run['production']}, {r.segment} had the largest median percentage "
                      f"error among {by} groups with at least 30 observations "
                      f"({r[run['production']]:.1%}, n={int(r.n):,}).\n")
    md.append("Differences by place or deed type can reflect market composition, condition and "
              "the age of comparable sales. These observational comparisons cannot isolate their causes.")
    (REPORTS / "results_digest.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)[:4000])


if __name__ == "__main__":
    main()
