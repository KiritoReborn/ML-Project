"""Permutation importance, SHAP, partial dependence and local explanations for the final models.
"""
from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import partial_dependence, permutation_importance

from src.config import FIGS, METRICS, MODELS, QUICK, SEED
from src.models.data import load, registry

PDP_FEATURES = {"char_bldg_sf": +1, "age_at_sale": -1, "dist_loop_km": -1, "prox_lake_michigan_km": -1,
                "baths_total": +1, "nbhd_med_logp_12m": +1, "macro_mortgage30": -1}


def main() -> None:
    df = load("test")
    te = df[df["split"] == "test"]
    S = te.sample(1000 if QUICK else 5000, random_state=SEED)
    arts = {f.stem: joblib.load(f) for f in sorted(MODELS.glob("*.joblib"))}
    arts = {k: v for k, v in arts.items() if k not in ("Median", "NbhdMedian")}
    cols = next(iter(arts.values()))["features"]
    reg = registry().set_index("feature")

    # permutation importance
    rows = []
    for name, a in arts.items():
        pipe = a["pipeline"]
        pi = permutation_importance(pipe, S[cols], S["y"], n_repeats=3, random_state=SEED, n_jobs=1,
                                    scoring="neg_mean_absolute_error")
        for f, imp in zip(cols, pi.importances_mean):
            rows.append({"model": name, "feature": f, "group": reg["group"].get(f, "?"), "importance": imp})
        print(f"permutation importance done: {name}")
    imp = pd.DataFrame(rows)
    imp.to_csv(METRICS / "F_permutation_importance.csv", index=False)
    top = imp.groupby("feature")["importance"].mean().sort_values(ascending=False).head(20).index
    piv = imp[imp.feature.isin(top)].pivot(index="feature", columns="model", values="importance").loc[top]
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(piv, cmap="viridis", ax=ax, annot=True, fmt=".3f", annot_kws={"size": 7})
    ax.set_title("Permutation importance (Δ log-MAE when shuffled), top-20 features × model")
    fig.tight_layout(); fig.savefig(FIGS / "F_permutation_importance_heatmap.png", dpi=120); plt.close(fig)
    gimp = imp.groupby(["model", "group"])["importance"].sum().unstack()
    fig, ax = plt.subplots(figsize=(13, 5)); gimp.plot.bar(stacked=True, ax=ax)
    ax.set_title("Permutation importance summed by feature group"); fig.tight_layout()
    fig.savefig(FIGS / "F_group_importance.png", dpi=120); plt.close(fig)

    # SHAP
    bench = pd.read_csv(METRICS / "benchmark_test.csv")
    shap_ok = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "GradientBoosting", "DecisionTree"]
    bench = bench[(bench.split == "test") & bench.model.isin(shap_ok)].sort_values("MAE")
    best_tree = bench.iloc[0]["model"]
    shap_top = {}
    for name in [best_tree] + [m for m in ["RandomForest", "XGBoost"] if m != best_tree]:
        pipe = arts[name]["pipeline"]
        pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
        # exact TreeSHAP cost grows with leaves x depth^2; full-size forests have very deep trees
        n_rows = 100 if name == "RandomForest" else (2000 if name == best_tree else 400)
        Z = pd.DataFrame(pre.transform(S[cols].iloc[:n_rows]), columns=pre.get_feature_names_out())
        try:
            expl = shap.TreeExplainer(model)
            sv = expl.shap_values(Z, check_additivity=False)
        except Exception as e:  # e.g. estimator not supported by TreeExplainer
            print(f"SHAP skipped for {name}: {e}")
            continue
        shap_top[name] = pd.Series(np.abs(sv).mean(0), index=Z.columns).sort_values(ascending=False).head(15)
        plt.figure(); shap.summary_plot(sv, Z, show=False, max_display=20)
        plt.title(f"SHAP summary - {name}"); plt.tight_layout()
        plt.savefig(FIGS / f"F_shap_summary_{name}.png", dpi=120); plt.close("all")
        if name == best_tree:
            for f in ["char_bldg_sf", "age_at_sale", "dist_loop_km", "nbhd_med_logp_12m"]:
                if f in Z.columns:
                    plt.figure(); shap.dependence_plot(f, sv, Z, show=False, interaction_index=None)
                    plt.title(f"SHAP dependence: {f} ({name})"); plt.tight_layout()
                    plt.savefig(FIGS / f"F_shap_dependence_{f}.png", dpi=120); plt.close("all")
            # local explanations
            raw = S.iloc[:n_rows]
            y = np.exp(raw["y"].to_numpy())
            cases = {"typical_home": int(np.argmin(np.abs(y - np.median(y)))),
                     "expensive_outlier": int(np.argmax(y))}
            if raw["flag_distressed"].any():
                cases["distressed_sale"] = int(np.flatnonzero(raw["flag_distressed"].to_numpy())[0])
            base = expl.expected_value if np.isscalar(expl.expected_value) else expl.expected_value[0]
            log_smear = np.log(arts[name]["smear"])
            for cname, i in cases.items():
                e = shap.Explanation(values=sv[i], base_values=base, data=Z.iloc[i].values,
                                     feature_names=list(Z.columns))
                plt.figure(); shap.plots.waterfall(e, max_display=12, show=False)
                plt.title(f"{cname}: actual ${y[i]:,.0f}, predicted ${np.exp(base + sv[i].sum() + log_smear):,.0f}")
                plt.tight_layout(); plt.savefig(FIGS / f"F_local_{cname}.png", dpi=120); plt.close("all")
    pd.DataFrame(shap_top).to_csv(METRICS / "F_shap_top_features.csv")

    # partial dependence and sign check
    rows = []
    feats_pdp = [f for f in PDP_FEATURES if f in cols]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8)); axes = axes.ravel()
    P = S.sample(min(2000, len(S)), random_state=1)[cols]
    for name in ["Ridge", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]:
        if name not in arts:
            continue
        pipe = arts[name]["pipeline"]
        for ax, f in zip(axes, feats_pdp):
            pdr = partial_dependence(pipe, P, [f], grid_resolution=20, percentiles=(0.05, 0.95), kind="average")
            grid, avg = pdr["grid_values"][0], pdr["average"][0]
            ok = np.isfinite(grid) & np.isfinite(avg)
            if ok.sum() < 2 or np.ptp(grid[ok]) == 0:
                print(f"skip PDP {name}/{f}: degenerate grid")
                continue
            grid, avg = grid[ok], avg[ok]
            ax.plot(grid, avg, label=name); ax.set_title(f)
            slope = np.polyfit(grid, avg, 1)[0]
            rows.append({"model": name, "feature": f, "pdp_slope": slope,
                         "expected_sign": PDP_FEATURES[f], "pdp_range_log": avg.max() - avg.min(),
                         "economically_sensible": bool(np.sign(slope) == PDP_FEATURES[f])})
    axes[0].legend(fontsize=8)
    for ax in axes[len(feats_pdp):]:
        ax.axis("off")
    fig.suptitle("Partial dependence of predicted log price"); fig.tight_layout()
    fig.savefig(FIGS / "F_partial_dependence.png", dpi=120); plt.close(fig)
    chk = pd.DataFrame(rows)
    chk.to_csv(METRICS / "F_economic_sanity.csv", index=False)

    # individual conditional expectation for the best tree model: is the average effect shared?
    ice_feats = [f for f in ["char_bldg_sf", "age_at_sale", "dist_loop_km"] if f in cols]
    fig, axes = plt.subplots(1, len(ice_feats), figsize=(6 * len(ice_feats), 4.5), squeeze=False)
    Q = P.sample(300, random_state=2)
    for ax, f in zip(axes[0], ice_feats):
        Qf = Q.dropna(subset=[f])
        if len(Qf) < 20:
            ax.axis("off")
            continue
        pdr = partial_dependence(arts[best_tree]["pipeline"], Qf, [f], grid_resolution=20,
                                 percentiles=(0.05, 0.95), kind="both")
        grid = pdr["grid_values"][0]
        ice = pdr["individual"][0]
        ax.plot(grid, (ice - ice[:, :1]).T, color="C0", alpha=0.08, lw=0.8)
        avg = pdr["average"][0]
        ax.plot(grid, avg - avg[0], color="C3", lw=2.5, label="average (PDP)")
        ax.set_title(f); ax.set_ylabel("change in predicted log price")
    axes[0][0].legend()
    fig.suptitle(f"ICE curves, centred at the lowest grid value ({best_tree}, 300 test sales)")
    fig.tight_layout(); fig.savefig(FIGS / "F_ice_curves.png", dpi=120); plt.close(fig)
    print(chk.to_string())


if __name__ == "__main__":
    main()
