"""Benchmark figures (reports/figures/B_*.png) and reports/results_digest.md.
"""
from __future__ import annotations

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


def main() -> None:
    run = read_manifest(RUN_MANIFEST, [METRICS / "benchmark_test.csv"])
    md = ["# Results digest\n"]
    b = pd.read_csv(METRICS / "benchmark_test.csv")
    test = b[b.split == "test"].sort_values("MAE")
    cols = ["model", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "log_RMSE", "log_R2",
            "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "top1_MAE", "fit_s"]
    md += ["## Test period 2024–2025\n",
           f"Final fit: {run['fit_rows']:,} rows from sampled 2015–2022 plus January–June 2023.\n",
           test[cols].to_markdown(index=False, floatfmt=",.3f"), ""]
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

    p = METRICS / "spatial_cv.csv"
    if p.exists():
        s = pd.read_csv(p).groupby("model")[["MAE", "MedAPE", "R2"]].mean().sort_values("MAE")
        fig, ax = plt.subplots(figsize=(10, 4)); (s["MedAPE"] * 100).plot.barh(ax=ax); ax.set_xlabel("MedAPE %")
        ax.set_title("GroupKFold by township (unseen townships)"); _save(fig, "spatial_cv")
        md += ["## Spatial generalisation (5-fold GroupKFold by township, training period)\n", s.to_markdown(floatfmt=",.3f"), ""]

    p = METRICS / "classification_benchmark.csv"
    if p.exists():
        c = pd.read_csv(p).sort_values("F1", ascending=False)
        fig, ax = plt.subplots(figsize=(12, 5))
        c.set_index(c.approach.str[:7] + " · " + c.model)[["precision", "recall", "F1", "PR_AUC"]].plot.bar(ax=ax)
        ax.set_title(f"Top-quartile price band (≥ ${c.threshold_usd.iloc[0]:,.0f}) on test"); _save(fig, "classification")
        md += ["## Price-band classification (test)\n", c.to_markdown(index=False, floatfmt=".3f"), ""]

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
    (REPORTS / "results_digest.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)[:4000])


if __name__ == "__main__":
    main()
