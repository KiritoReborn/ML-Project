"""Streamlit UI.  Run from the project root: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import FIGS, METRICS, PREDICTIONS
from src.inference.predict import build_row, comparables, interval_for, models, predict_all, store
from src.models.benchmark import validation_winner

st.set_page_config(page_title="Real Estate Price Prediction", layout="wide")

CLASS_LABELS = {"202": "202 · 1-story, < 1,000 sqft", "203": "203 · 1-story, 1,000-1,800 sqft",
                "204": "204 · 1-story, > 1,800 sqft", "205": "205 · 2+ story, > 62 yrs, < 2,200 sqft",
                "206": "206 · 2+ story, > 62 yrs, 2,201-4,999 sqft", "207": "207 · 2+ story, ≤ 62 yrs, < 2,000 sqft",
                "208": "208 · 2+ story, ≤ 62 yrs, 3,801-4,999 sqft", "209": "209 · 2+ story, any age, ≥ 5,000 sqft",
                "210": "210 · townhouse / row house", "211": "211 · apartment building 2-6 units",
                "212": "212 · mixed-use ≤ 6 units", "234": "234 · split level", "278": "278 · 2+ story, ≤ 62 yrs, 2,001-3,800 sqft",
                "295": "295 · individually-owned townhome"}
TYPICAL = "typical for the neighbourhood"
# values as coded in the assessor characteristics
OPTIONAL_DETAILS = [
    ("char_type_resd", "Storeys", ["1 Story", "1.5 Story", "2 Story", "3 Story +", "Split Level"]),
    ("char_ext_wall", "Exterior wall", ["Frame", "Masonry", "Frame + Masonry", "Stucco"]),
    ("char_air", "Air conditioning", ["Central A/C", "No Central A/C"]),
    ("char_bsmt", "Basement", ["Full", "Partial", "Slab", "Crawl"]),
    ("char_gar1_size", "Garage", ["0 cars", "1 cars", "1.5 cars", "2 cars", "2.5 cars", "3 cars", "3.5 cars", "4 cars"]),
    ("char_cnst_qlty", "Construction quality", ["Poor", "Average", "Deluxe"]),
]


def bench():
    return pd.read_csv(METRICS / "benchmark_test.csv")


def flags():
    p = PREDICTIONS / "discrepancy_flags.parquet"
    return pd.read_parquet(p) if p.exists() else None


try:
    arts, interval = models()
    S = store()
except RuntimeError as exc:
    st.error(f"{exc} To rebuild everything, run `python -m src.pipeline`.")
    st.stop()

TREE_MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "GradientBoosting", "DecisionTree"]


def explain_model(name: str) -> str:
    """SHAP TreeExplainer needs a tree model; use validation to pick the fallback."""
    if name in TREE_MODELS:
        return name
    best = json.loads((METRICS / "best_params.json").read_text())
    trees = [m for m in TREE_MODELS if m in arts]
    return validation_winner(best, trees) if trees else name

prof = S["profile"]
prod = interval["model"]

st.title("🏠 Real Estate Price Prediction")
st.caption(f"Local reference data include {len(S['comps']):,} screened residential sales. "
           f"Main model: **{prod}** (lowest January–June 2023 validation MAE among candidate regressors).")

tabs = st.tabs(["Valuation", "Model comparison", "Explanation", "Comparable sales map",
                "Over / under-valued explorer", "Analyses", "Methodology"])

with st.sidebar:
    st.header("Property details")
    towns = sorted(prof["township_name"].dropna().unique())
    town = st.selectbox("Township", towns)
    nb_opts = prof[prof["township_name"] == town].sort_values("n_recent_sales", ascending=False)
    nbhd = st.selectbox("Assessor neighbourhood", nb_opts.index.tolist(),
                        format_func=lambda n: f"{n} · {prof.loc[n, 'municipality']} · median ${prof.loc[n, 'median_price_recent']:,.0f}")
    pclass = st.selectbox("Property class", list(CLASS_LABELS), index=1, format_func=CLASS_LABELS.get)
    c1, c2 = st.columns(2)
    bldg = c1.number_input("Building area (sqft)", 400, 15000, 1400, 50)
    land = c2.number_input("Land area (sqft)", 600, 200000, 4500, 100)
    yb = c1.number_input("Year built", 1850, 2026, 1955)
    rooms = c2.number_input("Total rooms", 2, 30, 6)
    beds = c1.number_input("Bedrooms", 0, 15, 3)
    fb = c2.number_input("Full baths", 0, 10, 1)
    hb = c1.number_input("Half baths", 0, 5, 1)
    vdate = c2.date_input("Valuation date", pd.Timestamp("2025-06-01"),
                          min_value=pd.Timestamp("2016-01-01"), max_value=pd.Timestamp("2026-12-31"))
    with st.expander("More building details (optional)"):
        st.caption("Left at 'typical', a detail takes the most common value in the neighbourhood.")
        overrides = {}
        for col, label, opts in OPTIONAL_DETAILS:
            v = st.selectbox(label, [TYPICAL] + opts)
            if v != TYPICAL:
                overrides[col] = v
        prev_price = st.number_input("Previous sale price of this home ($, 0 = unknown)", 0, 20_000_000, 0, 5000)
        prev_date = st.date_input("Previous sale date", pd.Timestamp("2018-06-01"))

ts = pd.Timestamp(vdate)
try:
    X = build_row(nbhd, ts, bldg, land, yb, beds, rooms, fb, hb, pclass,
                  overrides=overrides, prev_sale_price=prev_price or None,
                  prev_sale_date=pd.Timestamp(prev_date) if prev_price else None)
except ValueError as exc:
    st.sidebar.error(str(exc))
    st.stop()
preds = predict_all(X)
main_pred = preds.set_index("model").loc[prod]
iv = interval_for(main_pred["pred_log"])

with tabs[0]:
    a, b, c = st.columns(3)
    a.metric("Estimated sale price", f"${main_pred['pred_usd']:,.0f}")
    if iv:
        b.metric("90% range (calibrated)", f"${iv[0]:,.0f} – ${iv[1]:,.0f}")
    bt = bench()
    row = bt[(bt.model == prod) & (bt.split == "test")]
    if len(row):
        c.metric("Typical error on 2024-25 test sales", f"±{row['MedAPE'].iloc[0]:.1%} (median)")
    st.caption("The range uses July–December 2023 residuals from the fitted model. The Methodology tab "
               "shows empirical coverage on 2024–25 test sales.")
    st.subheader("Neighbourhood context")
    nm = S["nbhd_mkt"]; nm = nm[nm.nbhd == nbhd].copy()
    nm["date"] = pd.to_datetime("2014-01-01") + nm["mi"].apply(lambda m: pd.DateOffset(months=int(m)))
    nm["median_price_prior_12m"] = np.exp(nm["nbhd_med_logp_12m"])
    fig = px.line(nm, x="date", y="median_price_prior_12m", title=f"Neighbourhood {nbhd}: median price of prior 12 months' sales")
    fig.add_hline(y=main_pred["pred_usd"], line_dash="dash", annotation_text="this estimate")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Model input row (all engineered features)"):
        st.dataframe(X.T.rename(columns={0: "value"}).astype(str))

with tabs[1]:
    st.subheader("All models on this property")
    p2 = preds.sort_values("pred_usd")
    fig = px.bar(p2, x="pred_usd", y="model", orientation="h", text=p2["pred_usd"].map("${:,.0f}".format))
    if iv:
        fig.add_vrect(x0=iv[0], x1=iv[1], fillcolor="green", opacity=.08, annotation_text="90% range")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Benchmark on held-out test sales (2024-2025)")
    t = bench()
    t = t[t.split == "test"][["model", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "log_RMSE",
                               "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "fit_s"]].sort_values("MAE")
    st.dataframe(t.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R2": "{:.3f}", "MedAPE": "{:.1%}",
                                 "within_10pct": "{:.1%}", "log_RMSE": "{:.3f}", "bottom10_MedAPE": "{:.1%}",
                                 "top5_MedAPE": "{:.1%}", "top1_MedAPE": "{:.1%}", "fit_s": "{:.0f}s"}),
                 use_container_width=True)
    eff = METRICS / "efficiency.csv"
    if eff.exists():
        e = pd.read_csv(eff)
        st.plotly_chart(px.scatter(e, x="fit_s", y="test_MAE", size="size_mb", text="model", log_x=True,
                                   title="Accuracy vs training cost (bubble = model size)"), use_container_width=True)

with tabs[2]:
    explained = explain_model(prod)
    st.subheader(f"Why {explained} predicts this value")
    if explained != prod:
        st.caption(f"{prod} is not a tree model, so the best tree model is explained instead.")
    try:
        import shap
        import matplotlib.pyplot as plt
        pipe = arts[explained]["pipeline"]
        pre, mdl = pipe.named_steps["pre"], pipe.named_steps["model"]
        Z = pd.DataFrame(pre.transform(X[arts[explained]["features"]]), columns=pre.get_feature_names_out())
        ex = shap.TreeExplainer(mdl)
        sv = ex.shap_values(Z, check_additivity=False)
        base = ex.expected_value if np.isscalar(ex.expected_value) else ex.expected_value[0]
        e = shap.Explanation(values=sv[0], base_values=base, data=Z.iloc[0].values, feature_names=list(Z.columns))
        fig = plt.figure(); shap.plots.waterfall(e, max_display=14, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("Bars show each feature's contribution in log-price units (≈ % change for small values) "
                   "relative to the average training prediction.")
    except Exception as err:
        st.info(f"SHAP explanation unavailable for {explained}: {err}")
    imp = METRICS / "F_permutation_importance.csv"
    if imp.exists():
        d = pd.read_csv(imp)
        d = d[d.model == prod].sort_values("importance", ascending=False).head(20)
        st.plotly_chart(px.bar(d, x="importance", y="feature", color="group", orientation="h",
                               title="Global permutation importance (test data)"), use_container_width=True)

with tabs[3]:
    comp = comparables(nbhd, ts, bldg)
    st.subheader(f"Comparable earlier sales in neighbourhood {nbhd} (24 months before valuation date)")
    if len(comp):
        st.caption("Only sales recorded at least 30 days before the valuation date; coordinates rounded to ~100 m.")
        fig = px.scatter_map(comp.dropna(subset=["lat", "lon", "char_bldg_sf"]), lat="lat", lon="lon", color="sale_price", size="char_bldg_sf",
                                hover_data=["sale_date", "sale_price", "char_bldg_sf", "char_yrblt", "char_beds"],
                                zoom=13, height=500, color_continuous_scale="Viridis")
        fig.update_layout(map_style="open-street-map")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(comp[["sale_date", "sale_price", "char_bldg_sf", "char_yrblt", "char_beds", "baths_total", "class"]],
                     use_container_width=True)
        st.write(f"Median comparable price: **${comp.sale_price.median():,.0f}**  ·  "
                 f"median $/sqft: **${(comp.sale_price / comp.char_bldg_sf).median():,.0f}** "
                 f"→ implied value for {bldg:,} sqft: **${(comp.sale_price / comp.char_bldg_sf).median() * bldg:,.0f}**")
    else:
        st.info("No earlier sales found in this neighbourhood for the window.")

with tabs[4]:
    f = flags()
    if f is None:
        st.info("Run `python -m src.analysis.discrepancy` to generate flags.")
    elif f.empty:
        st.info("No test sales are available in the flag explorer.")
    else:
        st.subheader("Test-period sales (2024-25) whose price diverges from the model value")
        st.caption("A sale is flagged when its price is outside the calibrated 90% range. "
                   "'Sold below' often coincides with distressed sales or poor condition not in the data; "
                   "'sold above' with renovations or unrecorded quality.")
        c1, c2 = st.columns(2)
        options = sorted(f.flag.unique())
        defaults = [f for f in options if f in ("sold above model value", "sold below model value")]
        which = c1.multiselect("Flag", options, default=defaults or options)
        tw_sel = c2.multiselect("Township code", sorted(f.township_code.unique()))
        g = f[f.flag.isin(which)]
        if tw_sel:
            g = g[g.township_code.isin(tw_sel)]
        st.write(f"{len(g):,} sales ({len(g) / len(f):.1%} of test sales)")
        st.plotly_chart(px.histogram(f, x="gap_pct", color="flag", nbins=120, range_x=[-1, 2],
                                     title="Actual / predicted − 1"), use_container_width=True)
        if g.empty:
            st.info("No test sales match these filters.")
        else:
            gg = g.dropna(subset=["lat", "lon"])
            if len(gg):
                gg = gg.sample(min(5000, len(gg)), random_state=0)
                fig = px.scatter_map(gg, lat="lat", lon="lon", color="flag",
                                     hover_data=["actual_usd", "pred_usd", "gap_pct"], zoom=9, height=550)
                fig.update_layout(map_style="open-street-map")
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(g.drop(columns=["sale_id", "lat", "lon"]).sort_values("gap_pct").head(500), use_container_width=True)

with tabs[5]:
    groups = {"EDA": "eda_", "Ablation": "A_", "Error analysis": "E_",
              "Explainability": "F_", "Intervals & flags": "P_", "Benchmark": "B_"}
    sel = st.radio("Section", list(groups), horizontal=True)
    for fp in sorted(FIGS.glob(f"{groups[sel]}*.png")):
        st.image(str(fp), caption=fp.stem, use_container_width=True)

with tabs[6]:
    md = ROOT / "app" / "methodology.md"
    st.markdown(md.read_text(encoding="utf-8") if md.exists() else "See docs/decisions.md")
    cov = METRICS / "interval_coverage.csv"
    if cov.exists():
        cv = pd.read_csv(cov)
        st.write("**Interval coverage on test sales (target 90%)**")
        st.dataframe(cv[cv.by != "township_code"], use_container_width=True)
