"""Figures for the v2 model: feature-group ablation, model families and test errors by price.

    python -m src.analysis.v2_figures

The first two use development folds only. The third needs artifacts/valuation-v2 (src.models.v2_final).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ARTIFACTS, FIGS, METRICS

HYBRID_DEV_MAE = 70_498  # hybrid-v1 blend, pooled 2022 and 2023H1


def pooled(run):
    """Pooled rolling-history dev MAE per job (smeared), weighted by sales."""
    r = pd.read_csv(ARTIFACTS / run / "results.csv").query("view == 'rolling' and back == 'smear'")
    r = r.drop_duplicates(["job", "fold"], keep="last")
    return r.assign(total=r.MAE * r.n).groupby("job")[["total", "n"]].sum().eval("total / n")


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGS / f"{name}.png", dpi=150)
    plt.close(figure)


def ablation():
    first, second = pooled("v2-search"), pooled("v2-search2")
    names = {"history": "Parcel and area history", "nearby": "Nearby sales", "av_strict": "Assessed value, 2 years old",
             "av_recent": "Assessed value, 1 year old", "permits": "Chicago permits", "violations": "Violations"}
    change = pd.Series({label: first[f"L_base+{key}"] - first["L_base"] for key, label in names.items()})
    peers = pd.Series({"Assessment vs neighbours, 2 years old": second["L2_core+av2_strict"] - second["L2_core"],
                       "Assessment vs neighbours, 1 year old": second["L2_core+av2_recent"] - second["L2_core"]})
    change = pd.concat([change, peers]).sort_values(ascending=False)
    change.rename("delta_MAE").to_csv(METRICS / "v2_ablation.csv", index_label="added_group")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(change.index, change, color=["#2a78d6" if v < 0 else "#b4553d" for v in change])
    axis.axvline(0, color="black", linewidth=.8)
    axis.set_xlabel("Change in development MAE when added (USD, below zero is better)")
    axis.set_title("v2 data groups added one at a time (LightGBM)")
    save(figure, "A_v2_data_groups")


def families():
    table = pd.read_csv(METRICS / "v2_dev_members.csv").query("view == 'rolling'")
    kinds = {"L": "LightGBM", "X": "XGBoost", "C": "CatBoost", "N": "Neural net"}
    best = table.assign(family=table.member.str[0].map(kinds)).groupby("family").MAE.min()
    blend = pd.read_json(METRICS / "v2_blend_locked.json", typ="series")["dev"]["rolling"]["MAE"]
    best = pd.concat([pd.Series({"Previous hybrid blend": HYBRID_DEV_MAE}), best.sort_values(ascending=False),
                      pd.Series({"v2 blend": blend})])
    figure, axis = plt.subplots(figsize=(8, 4))
    bars = axis.barh(best.index, best, color=["#8d8c85", *["#7aa9e0"] * (len(best) - 2), "#2a78d6"])
    axis.bar_label(bars, labels=[f"${v:,.0f}" for v in best], padding=3)
    axis.invert_yaxis()
    axis.set_xlim(0, best.max() * 1.15)
    axis.set_xlabel("Development MAE, 2022 and January-June 2023 (USD)")
    axis.set_title("Best single model per family, and the blends")
    save(figure, "B_v2_model_families")


def errors():
    new = pd.read_parquet(ARTIFACTS / "valuation-v2/predictions.parquet")
    new = new.query("history == 'rolling' and period == 'test'")
    old = pd.read_parquet(ARTIFACTS / "hybrid-v1/predictions.parquet").query("period == 'test'")
    both = new.merge(old[["sale_id", "prediction"]], on="sale_id", suffixes=("", "_old"), validate="one_to_one")
    both["decile"] = pd.qcut(both.sale_price, 10, labels=False) + 1
    for column, name in [("prediction", "v2"), ("prediction_old", "hybrid")]:
        both[f"{name}_ape"] = (both[column] - both.sale_price).abs() / both.sale_price
        both[f"{name}_ratio"] = both[column] / both.sale_price
    table = both.groupby("decile").agg(n=("sale_id", "size"), median_price=("sale_price", "median"),
                                       v2_MedAPE=("v2_ape", "median"), hybrid_MedAPE=("hybrid_ape", "median"),
                                       v2_median_ratio=("v2_ratio", "median"),
                                       hybrid_median_ratio=("hybrid_ratio", "median"))
    table.to_csv(METRICS / "v2_error_by_price_decile.csv")
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for name, label, colour in [("hybrid", "Previous hybrid", "#8d8c85"), ("v2", "v2", "#2a78d6")]:
        left.plot(table.index, table[f"{name}_MedAPE"], marker="o", label=label, color=colour)
        right.plot(table.index, table[f"{name}_median_ratio"], marker="o", label=label, color=colour)
    left.set(xlabel="Sale price decile", ylabel="Median absolute percentage error", title="Error by price, 2024-25, rolling history")
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    right.axhline(1, color="black", linewidth=.8)
    right.set(xlabel="Sale price decile", ylabel="Median predicted / sale price", title="Over- and under-valuation")
    left.legend()
    save(figure, "E_v2_error_by_price")


if __name__ == "__main__":
    ablation()
    families()
    if (ARTIFACTS / "valuation-v2/predictions.parquet").exists():
        errors()
