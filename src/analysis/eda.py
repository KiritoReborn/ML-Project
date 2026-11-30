"""EDA figures (reports/figures/eda_*.png) and reports/eda_summary.md.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial import cKDTree
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import FIGS, METRICS, REPORTS
from src.models.data import feature_lists, load, price_deciles, stratified_train_sample

sns.set_theme(style="whitegrid", context="notebook")
OUT = []


def note(s: str) -> None:
    print(s)
    OUT.append(s)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / f"eda_{name}.png", dpi=130)
    plt.close(fig)


def morans_i(values: np.ndarray, coords: np.ndarray, k: int = 8, n_perm: int = 199,
              seed: int = 0) -> tuple[float, float]:
    """Moran's I with row-standardised k-nearest-neighbour weights and a permutation p-value."""
    if len(values) < 2 or np.ptp(values) == 0:
        return np.nan, np.nan
    k = min(k, len(values) - 1)
    _, idx = cKDTree(coords).query(coords, k=k + 1)
    nb = idx[:, 1:]
    z = values - values.mean()

    def stat(v):
        return float((v * v[nb].mean(axis=1)).sum() / (v ** 2).sum())

    obs = stat(z)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
    return obs, float((np.sum(perm >= obs) + 1) / (n_perm + 1))


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    used_train = len(stratified_train_sample(df))
    rows = []
    for s in ["train", "val", "cal", "test", "drift"]:
        sub = df[df["split"] == s]
        if not len(sub):
            continue
        rows.append({"split": s, "first_sale": sub.sale_date.min().date(),
                     "last_sale": sub.sale_date.max().date(), "rows": len(sub),
                     "rows_used_for_fitting": used_train if s == "train" else (len(sub) if s == "val" else 0),
                     "median_price": float(sub.sale_price.median()), "townships": sub.township_code.nunique(),
                     "neighbourhoods": sub.nbhd.nunique()})
    return pd.DataFrame(rows)


def vif_table(X):
    X = X.dropna()
    X = X.loc[:, X.nunique() > 1]
    if X.shape[1] < 2 or len(X) <= X.shape[1] + 1:
        return pd.DataFrame(columns=["feature", "VIF"])
    X = X.sample(min(50_000, len(X)), random_state=0)
    X = (X - X.mean()) / X.std()
    X["const"] = 1.0
    return pd.DataFrame({"feature": X.columns[:-1],
                         "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1] - 1)]})


MISSING_KEYS = ["char_bldg_sf", "char_yrblt", "char_beds", "char_land_sf", "char_air", "lat",
                "prox_lake_michigan_km", "prox_nearest_cta_stop_km", "env_flood_fs_factor",
                "access_cmap_walk_total_score", "nbhd_med_logp_12m", "prev_logp", "macro_mortgage30",
                "flood_fema_sfha", "ohare_noise_contour", "in_tax_tif_district", "in_tax_special_service_area",
                "in_econ_qualified_opportunity_zone", "in_econ_enterprise_zone", "in_econ_central_business_district"]


def missing_heatmaps(df: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in MISSING_KEYS if k in df.columns]
    miss = df[keys].isna() | (df[keys].astype(str) == "missing")
    for by, label in [("sale_year", "Sale year"), ("township_name", "Township"), ("class", "Property class")]:
        groups = df[by].astype("Int64") if by == "sale_year" else df[by]
        # features as rows keep their names horizontal; groups run along the x-axis
        m = (miss.groupby(groups).mean() * 100).T
        fig, ax = plt.subplots(figsize=(max(9, .5 * m.shape[1] + 6), .4 * len(m) + 2))
        sns.heatmap(m, annot=m.shape[1] <= 20, fmt=".0f", annot_kws={"size": 8}, cmap="Reds", vmin=0, vmax=100,
                    linewidths=.4, linecolor="white", ax=ax, cbar_kws={"label": "% missing"})
        ax.set_xlabel(label); ax.set_ylabel("")
        ax.set_title(f"Missing values by {label.lower()} (% of sales)"); save(fig, f"missing_by_{by}")
    return miss


def main() -> None:
    df = load("test", sample=False)  # full cleaned data, all periods
    note("# EDA summary\n")
    note(f"- Clean modelling rows 2015-2026: **{len(df):,}** sales; period {df.sale_date.min():%Y-%m-%d} to {df.sale_date.max():%Y-%m-%d}")
    note("- Splits: " + ", ".join(f"{k} {v:,}" for k, v in df["split"].value_counts().items()))
    sp = split_summary(df)
    sp.to_csv(METRICS / "split_summary.csv", index=False)
    note("- Train rows are a stratified sample (year x township x property type x price decile): "
         f"{int(sp.loc[sp.split == 'train', 'rows_used_for_fitting'].iloc[0]):,} of "
         f"{int(sp.loc[sp.split == 'train', 'rows'].iloc[0]):,}")
    tr = df[df.split == "train"].copy()
    tr["price_decile"] = price_deciles(tr["sale_price"])
    sample = tr.loc[stratified_train_sample(tr)]
    shares = []
    for by in ["sale_year", "township_code", "class", "price_decile"]:
        share = pd.concat([tr[by].value_counts(normalize=True, dropna=False).rename("original_share"),
                           sample[by].value_counts(normalize=True, dropna=False).rename("sample_share")], axis=1)
        shares.append(share.fillna(0).rename_axis("group").reset_index().assign(by=by))
    pd.concat(shares, ignore_index=True).to_csv(METRICS / "train_sample_shares.csv", index=False)
    note(f"- Townships: {df.township_code.nunique()}, assessor neighbourhoods: {df.nbhd.nunique()}, "
         f"municipalities: {df.cook_municipality_name.nunique()}, classes: {df['class'].nunique()}")

    # coverage
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    df.set_index("sale_date").resample("MS").size().plot(ax=ax[0])
    ax[0].set_title("Screened residential sales per month"); ax[0].set_ylabel("sales")
    df["class"].value_counts().sort_index().plot.bar(ax=ax[1]); ax[1].set_title("Sales by assessor class")
    save(fig, "coverage_time_class")
    fig, ax = plt.subplots(figsize=(14, 4))
    df.groupby("township_name")["sale_id"].size().sort_values(ascending=False).plot.bar(ax=ax)
    ax.set_title("Sales by township"); save(fig, "coverage_township")

    # target distribution
    sk_raw, sk_log = stats.skew(df["sale_price"]), stats.skew(df["y"])
    lam = np.nan
    fit_prices = tr["sale_price"]
    if fit_prices.nunique() > 1:
        _, lam = stats.boxcox(fit_prices.sample(min(100_000, len(tr)), random_state=0))
    note(f"- Sale price: median ${df.sale_price.median():,.0f}, mean ${df.sale_price.mean():,.0f}, "
         f"skewness raw={sk_raw:.2f}, log={sk_log:.2f}. Training-only Box-Cox lambda={lam:.3f} "
         "(zero corresponds to the log transform).")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    sns.histplot(df["sale_price"].clip(upper=df.sale_price.quantile(.995)), bins=100, ax=ax[0])
    ax[0].set_title(f"Sale price (skew {sk_raw:.1f}, clipped at 99.5%)")
    sns.histplot(df["y"], bins=100, ax=ax[1]); ax[1].set_title(f"log(sale price) (skew {sk_log:.2f})")
    save(fig, "target_distribution")

    # seasonality & trend
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    g = df.groupby("sale_month").agg(n=("sale_id", "size"), med=("sale_price", "median"))
    g["n"].plot.bar(ax=ax[0]); ax[0].set_title("Sales count by calendar month")
    g["med"].plot(marker="o", ax=ax[1]); ax[1].set_title("Median price by calendar month")
    q = df.set_index("sale_date").resample("QS")["sale_price"].median()
    q.plot(ax=ax[2], label="median sale price"); ax2 = ax[2].twinx()
    df.set_index("sale_date").resample("QS")["macro_mortgage30"].mean().plot(ax=ax2, color="C3", label="30y mortgage rate (lagged)")
    ax[2].set_title("Quarterly median price vs mortgage rate"); ax2.set_ylabel("%")
    save(fig, "seasonality_trend")

    # observed prices vs published house-price indices, all rebased to 2015 = 100
    idx = pd.DataFrame({"median sale price": q})
    for c, lab in [("macro_caseshiller_chi", "Case-Shiller Chicago"), ("macro_fhfa_hpi", "FHFA Chicago HPI")]:
        if c in df.columns:
            idx[lab] = df.set_index("sale_date").resample("QS")[c].mean()
    idx = idx.dropna(how="all")
    idx = 100 * idx / idx.iloc[:4].mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    idx.plot(ax=ax); ax.set_ylabel("2015 = 100"); ax.set_title("Sale prices vs published price indices (lagged)")
    save(fig, "price_vs_hpi")
    growth = idx.iloc[-5:-1].mean() / 100 - 1
    note("- Nominal growth since 2015: " + ", ".join(f"{k} {v:+.0%}" for k, v in growth.items()))

    # geographic pattern
    fig, ax = plt.subplots(figsize=(8, 9))
    d = df.dropna(subset=["lat", "lon"])
    hb = ax.hexbin(d["lon"], d["lat"], C=d["y"], reduce_C_function=np.median, gridsize=70, cmap="viridis")
    fig.colorbar(hb, label="median log price"); ax.set_title("Geographic price pattern (median log price)")
    save(fig, "price_map")
    towns = d.groupby("township_name")["sale_price"].agg(["size", "median"]).query("size >= 30")
    if not towns.empty:
        low, high = towns["median"].idxmin(), towns["median"].idxmax()
        note(f"- Among townships with at least 30 geocoded sales, pooled median prices range "
             f"from ${towns.loc[low, 'median']:,.0f} in {low} to ${towns.loc[high, 'median']:,.0f} "
             f"in {high}. Differences include the mix of properties and sale years.")
    fig, ax = plt.subplots(figsize=(8, 5))
    d2 = d.sample(min(50000, len(d)), random_state=0)
    ax.scatter(d2["dist_loop_km"], d2["y"], s=2, alpha=.2); ax.set_xlabel("distance to Loop (km)"); ax.set_ylabel("log price")
    ax.set_title("Price vs distance to city centre"); save(fig, "price_vs_distance")

    # outliers
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.boxplot(data=df, x="class", y="y", ax=ax[0], fliersize=1); ax[0].set_title("log price by class")
    d3 = df.sample(min(50_000, len(df)), random_state=0)
    ax[1].scatter(d3["char_bldg_sf"], d3["sale_price"], s=2, alpha=.2); ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("building sqft"); ax[1].set_ylabel("price"); ax[1].set_title("Price vs building area (log-log)")
    save(fig, "outliers_relationships")
    note(f"- Extreme prices flagged (kept): low {int(df.flag_extreme_low.sum()):,}, high {int(df.flag_extreme_high.sum()):,}; "
         f"distressed (judicial / special-warranty) sales flagged: {int(df.flag_distressed.sum()):,} ({df.flag_distressed.mean():.1%})")
    checks = pd.read_csv(METRICS / "parcel_consistency_checks.csv").groupby("check")[["eligible", "flagged"]].sum()
    for check, counts in checks.iterrows():
        note(f"- Parcel check `{check}` flagged {counts.flagged:,} of {counts.eligible:,} eligible "
             "consecutive same-parcel observations, including 2014 warm-up records.")

    # multicollinearity
    num, _, _ = feature_lists()
    tr = df[df.split == "train"]
    top = tr[num].corrwith(tr["y"]).abs().sort_values(ascending=False).head(30).index.tolist()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(tr[top].corr(), cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": .6})
    ax.set_title("Correlation of 30 features most correlated with log price"); save(fig, "correlation")
    vif_cols = ["char_bldg_sf", "char_rooms", "char_beds", "char_fbath", "baths_total", "char_land_sf",
                "age_at_sale", "dist_loop_km", "prox_lake_michigan_km", "prox_nearest_cta_stop_km",
                "prox_nearest_metra_stop_km", "nbhd_med_logp_12m", "town_med_logp_12m", "macro_mortgage30",
                "macro_caseshiller_chi", "time_index_months"]
    vif_cols = [c for c in vif_cols if c in tr.columns]
    vif = vif_table(tr[vif_cols])
    vif.sort_values("VIF", ascending=False).to_csv(METRICS / "vif.csv", index=False)
    note("- VIF skipped (insufficient complete rows or variation)." if vif.empty else
         "- VIF (top): " + ", ".join(f"{r.feature}={r.VIF:.1f}" for r in vif.sort_values("VIF", ascending=False).head(6).itertuples()))

    miss = missing_heatmaps(df)
    note("- Overall missing %: " + ", ".join(f"{k}={v:.1f}" for k, v in (miss.mean() * 100).items()))
    note("  (prev_logp is structurally missing for first-time sales in the window; indicator `has_prev_sale` added)")

    # repeat sales across splits
    pins_train = set(df.loc[df.split == "train", "pin"])
    for s in ["val", "test"]:
        sub = df[df.split == s]
        note(f"- Repeat sales: {sub.pin.isin(pins_train).mean():.1%} of {s} sales are PINs also sold in training (2015–22) "
             f"(handled by time-ordering: only earlier sales feed `prev_logp`; no row appears in two splits)")

    # spatial autocorrelation
    nb = (df[df.split == "train"].dropna(subset=["lat", "lon"])
          .groupby("nbhd").agg(y=("y", "median"), lat=("lat", "median"), lon=("lon", "median"), n=("y", "size")))
    nb = nb[nb["n"] >= 20]
    coords = np.column_stack([nb["lat"], nb["lon"] * np.cos(np.radians(nb["lat"].mean()))])
    I, p_val = morans_i(nb["y"].to_numpy(), coords)
    r = df[["y", "nbhd_med_logp_12m"]].dropna().corr().iloc[0, 1]
    k = max(0, min(8, len(nb) - 1))
    pd.DataFrame([{"level": "neighbourhood median log price (train)", "n_units": len(nb), "k_neighbours": k,
                   "morans_I": I, "p_value_perm": p_val, "corr_y_prior_nbhd_median": r}]
                 ).to_csv(METRICS / "spatial_autocorrelation.csv", index=False)
    note(f"- Spatial structure: Moran's I of neighbourhood median log price = {I:.2f} (perm. p = {p_val:.3f}, "
         f"{len(nb)} neighbourhoods, {k}-NN weights); corr(log price, prior neighbourhood median) = {r:.3f}. "
         "Nearby sales share information, so validation is chronological and also grouped by township.")
    (REPORTS / "eda_summary.md").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
