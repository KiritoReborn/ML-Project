"""Feature-group ablation and PCA vs feature selection for each model.

Ablation fits use a fixed 60k subsample (10k in quick mode) of the training rows (same rows for every run).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import FIGS, METRICS, QUICK, SEED
from src.models.benchmark import fit_eval
from src.models.data import feature_lists, load, registry
from src.models.preprocessing import preprocessor
from src.models.zoo import make_pipeline, zoo

MODELS = ["Ridge", "Lasso", "DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting",
          "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]


def main() -> None:
    best = json.loads((METRICS / "best_params.json").read_text())
    df = load("val")
    n = 10_000 if QUICK else 60_000
    tr = df[df["split"] == "train"].pipe(lambda t: t.sample(min(n, len(t)), random_state=SEED))
    va = df[df["split"] == "val"]
    groups = sorted(registry()["group"].unique())
    z = zoo(QUICK)
    rows = []
    for drop in ["(none - control)"] + groups:
        feats = feature_lists(exclude_groups=() if drop.startswith("(") else (drop,))
        cols = sum(feats, [])
        for name in MODELS:
            kind, scale, factory, _ = z[name]
            pipe = make_pipeline(kind, scale, factory(**dict(best[name]["params"])), feats)
            m, _ = fit_eval(pipe, tr[cols], tr["y"].to_numpy(), va[cols], va["y"].to_numpy())
            rows.append({"dropped_group": drop, "model": name, "n_features": len(cols), **m})
            print(f"drop={drop:20s} {name:22s} MAE={m['MAE']:,.0f}")
        pd.DataFrame(rows).to_csv(METRICS / "ablation.csv", index=False)
    res = pd.DataFrame(rows)
    ctrl = res[res.dropped_group.str.startswith("(")].set_index("model")
    res["delta_MAE"] = res["MAE"] - res["model"].map(ctrl["MAE"])
    res["delta_MedAPE_pp"] = 100 * (res["MedAPE"] - res["model"].map(ctrl["MedAPE"]))
    res.to_csv(METRICS / "ablation.csv", index=False)
    piv = res[~res.dropped_group.str.startswith("(")].pivot(index="dropped_group", columns="model", values="delta_MAE")
    fig, ax = plt.subplots(figsize=(14, 5))
    piv.plot.bar(ax=ax); ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("Δ validation MAE ($) when group removed"); ax.set_title("Feature-group ablation (higher = group more useful)")
    ax.legend(ncol=5, fontsize=8); fig.tight_layout(); fig.savefig(FIGS / "A_ablation_delta_mae.png", dpi=130)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(piv / 1000, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Δ MAE ($k)"})
    ax.set_title("Δ MAE ($k) by removed group × model"); fig.tight_layout(); fig.savefig(FIGS / "A_ablation_heatmap.png", dpi=130)

    feature_selection(tr, va, best, z)


def feature_selection(tr, va, best, z) -> None:
    """All features vs top-k (permutation importance on a LightGBM fit to TRAIN) vs PCA(95%)."""
    feats = feature_lists()
    cols = sum(feats, [])
    sel = Pipeline([("pre", preprocessor(*feats, scale=False)),
                    ("m", LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1,
                                        random_state=SEED))]).fit(tr[cols], tr["y"])
    hold = tr.sample(min(10_000, len(tr)), random_state=1)  # importance computed on training rows only
    pi = permutation_importance(sel, hold[cols], hold["y"], n_repeats=3, random_state=SEED, n_jobs=1)
    order = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
    order.to_csv(METRICS / "selection_importance.csv")
    num, cl, ch = feats
    rows = []
    for name in ["Ridge", "DecisionTree", "RandomForest", "XGBoost", "LightGBM"]:
        kind, scale, factory, _ = z[name]
        variants = {"all": (feats, None), "PCA(95%)": (feats, 0.95)}
        for k in [15, 30]:
            keep = set(order.index[:k])
            variants[f"top{k}_perm_importance"] = ([c for c in num if c in keep], [c for c in cl if c in keep],
                                                   [c for c in ch if c in keep], ), None
        for vname, (fs, pca) in variants.items():
            fs = list(fs)
            c = sum(fs, [])
            pipe = make_pipeline(kind, scale, factory(**dict(best[name]["params"])), fs, pca=pca)
            m, _ = fit_eval(pipe, tr[c], tr["y"].to_numpy(), va[c], va["y"].to_numpy())
            rows.append({"model": name, "variant": vname, "n_input_features": len(c), **m})
            print(f"selection {name:14s} {vname:24s} MAE={m['MAE']:,.0f}")
    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "feature_selection.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    out.pivot(index="model", columns="variant", values="MAE").plot.bar(ax=ax)
    ax.set_ylabel("validation MAE ($)"); ax.set_title("All features vs PCA vs permutation-importance selection")
    fig.tight_layout(); fig.savefig(FIGS / "A_pca_vs_selection.png", dpi=130)


if __name__ == "__main__":
    main()
