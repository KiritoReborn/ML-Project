"""Streamlit UI.  Run from the project root: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURE_STORE, FIGS, METRICS, MODELS, PREDICTIONS
from src.inference.predict import build_row, comparables, interval_for, models, predict_all, store

st.set_page_config(page_title="Real Estate Price Prediction", layout="wide")

# colours: one accent for the main model, neutral grey for everything else
ACCENT, ACCENT_DARK = "#2a78d6", "#184f95"
UP, DOWN = "#2a78d6", "#e34948"            # raises / lowers price
GREY, GREY_LIGHT = "#8d8c85", "#c9c8c1"
INK, INK_MUTED, GRID = "#1f1f1d", "#6b6a64", "#ebe9e4"
SEQ_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
FLAG_COLORS = {"within expected range": GREY_LIGHT, "sold above model value": UP, "sold below model value": DOWN}
MAP_STYLE = "carto-positron"

CLASS_LABELS = {"202": "1-storey house, under 1,000 sq ft", "203": "1-storey house, 1,000–1,800 sq ft",
                "204": "1-storey house, over 1,800 sq ft", "205": "2+ storey house, over 62 yrs old, under 2,200 sq ft",
                "206": "2+ storey house, over 62 yrs old, 2,200–4,999 sq ft",
                "207": "2+ storey house, up to 62 yrs old, under 2,000 sq ft",
                "208": "2+ storey house, up to 62 yrs old, 3,800–4,999 sq ft", "209": "2+ storey house, 5,000 sq ft or more",
                "210": "Townhouse / row house", "211": "Apartment building, 2–6 units",
                "212": "Mixed-use building, up to 6 units", "234": "Split-level house",
                "278": "2+ storey house, up to 62 yrs old, 2,000–3,800 sq ft", "295": "Individually owned townhome"}
MODEL_LABELS = {"Median": "Overall median price", "NbhdMedian": "Neighbourhood median price",
                "OLS_core": "Linear regression (5 core features)", "Ridge": "Ridge regression",
                "Lasso": "Lasso regression", "DecisionTree": "Decision tree", "RandomForest": "Random forest",
                "AdaBoost": "AdaBoost", "GradientBoosting": "Gradient boosting",
                "HistGradientBoosting": "Histogram gradient boosting", "XGBoost": "XGBoost",
                "LightGBM": "LightGBM", "CatBoost": "CatBoost"}
BASELINES = ["Median", "NbhdMedian", "OLS_core"]
TREE_MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "GradientBoosting", "DecisionTree"]
TYPICAL = "Typical for the area"
# values as coded in the assessor characteristics
OPTIONAL_DETAILS = [
    ("char_type_resd", "Storeys", ["1 Story", "1.5 Story", "2 Story", "3 Story +", "Split Level"]),
    ("char_ext_wall", "Exterior wall", ["Frame", "Masonry", "Frame + Masonry", "Stucco"]),
    ("char_air", "Air conditioning", ["Central A/C", "No Central A/C"]),
    ("char_bsmt", "Basement", ["Full", "Partial", "Slab", "Crawl"]),
    ("char_gar1_size", "Garage", ["0 cars", "1 cars", "1.5 cars", "2 cars", "2.5 cars", "3 cars", "3.5 cars", "4 cars"]),
    ("char_cnst_qlty", "Construction quality", ["Poor", "Average", "Deluxe"]),
]
FEATURE_LABELS = {
    "char_bldg_sf": "Building area", "log_bldg_sf": "Building area", "char_land_sf": "Land area",
    "log_land_sf": "Land area", "char_yrblt": "Year built", "age_at_sale": "Building age", "age_sq": "Building age",
    "char_beds": "Bedrooms", "char_rooms": "Rooms", "char_fbath": "Full baths", "char_hbath": "Half baths",
    "baths_total": "Bathrooms", "char_frpl": "Fireplaces", "sqft_per_room": "Area per room",
    "beds_per_room": "Bedrooms per room", "baths_per_bed": "Bathrooms per bedroom",
    "bldg_to_land_ratio": "Building-to-land ratio", "is_multifamily": "Multi-unit building",
    "class": "Property type", "lat": "Latitude", "lon": "Longitude", "dist_loop_km": "Distance to downtown",
    "bearing_loop": "Direction from downtown", "in_chicago": "Inside the city", "township_code": "Township",
    "nbhd": "Neighbourhood", "zip_code": "ZIP code", "cook_municipality_name": "Municipality",
    "school_elementary_district_name": "Elementary school district",
    "school_secondary_district_name": "High school district", "sale_year": "Year of sale",
    "sale_month": "Month of sale", "sale_quarter": "Quarter of sale", "month_sin": "Season of sale",
    "month_cos": "Season of sale", "time_index_months": "Date of sale",
    "nbhd_med_logp_12m": "Area median price (12 months)", "nbhd_mean_logp_12m": "Area average price (12 months)",
    "nbhd_med_logp_6m": "Area median price (6 months)", "nbhd_med_ppsf_12m": "Area price per sq ft",
    "nbhd_iqr_logp_12m": "Area price spread", "nbhd_growth_6m": "Area price growth (6 months)",
    "nbhd_n_12m": "Area sales count (12 months)", "nbhd_n_3m": "Area sales count (3 months)",
    "town_med_logp_12m": "Township median price", "town_mean_logp_12m": "Township average price",
    "town_med_logp_6m": "Township median price (6 months)", "town_med_ppsf_12m": "Township price per sq ft",
    "town_iqr_logp_12m": "Township price spread", "town_growth_6m": "Township price growth",
    "town_n_12m": "Township sales count", "town_n_3m": "Township sales count (3 months)",
    "prev_logp": "Previous sale price", "months_since_prev_sale": "Time since previous sale",
    "has_prev_sale": "Has a previous sale", "nbhd_rel_prev": "Previous price vs area",
    "char_type_resd": "Storeys", "char_ext_wall": "Exterior wall", "char_air": "Air conditioning",
    "char_bsmt": "Basement", "char_gar1_size": "Garage", "char_cnst_qlty": "Construction quality",
    "char_repair_cnd": "Repair condition", "char_heat": "Heating", "char_attic_type": "Attic",
    "char_bsmt_fin": "Basement finish", "char_roof_cnst": "Roof", "char_apts": "Apartments",
    "access_cmap_walk_nta_score": "Walkability", "access_cmap_walk_total_score": "Walkability",
    "flood_fema_sfha": "Flood zone", "env_flood_fs_factor": "Flood risk", "env_airport_noise_dnl": "Airport noise",
    "prox_airport_dnl_total": "Airport noise", "prox_lake_michigan_km": "Distance to the lake",
    "prox_nearest_neighbor_1_km": "Distance to nearest house", "prox_nearest_neighbor_2_km": "Distance to 2nd nearest house",
    "prox_nearest_neighbor_3_km": "Distance to 3rd nearest house",
    "prox_nearest_cta_route_km": "Distance to nearest CTA line", "prox_nearest_cta_stop_km": "Distance to nearest CTA stop",
    "prox_nearest_metra_route_km": "Distance to nearest Metra line",
    "prox_nearest_metra_stop_km": "Distance to nearest Metra stop",
    "prox_nearest_road_arterial_daily_traffic": "Traffic on nearest main road",
    "prox_nearest_road_highway_daily_traffic": "Traffic on nearest highway",
    "prox_nearest_road_arterial_km": "Distance to nearest main road",
    "prox_nearest_road_collector_km": "Distance to nearest collector road",
    "prox_nearest_road_highway_km": "Distance to nearest highway",
    "prox_num_bus_stop_in_half_mile": "Bus stops within half a mile",
    "prox_num_foreclosure_in_half_mile_past_5_years": "Foreclosures within half a mile (5 yrs)",
    "prox_num_foreclosure_per_1000_pin_past_5_years": "Foreclosure rate in the area (5 yrs)",
    "prox_num_pin_in_half_mile": "Properties within half a mile",
    "prox_num_school_in_half_mile": "Schools within half a mile",
    "macro_caseshiller_chi": "Chicago house price index", "macro_caseshiller_chi_chg12m": "House price index, 1-yr change",
    "macro_fhfa_hpi": "Regional house price index", "macro_fhfa_hpi_chg4q": "Regional price index, 1-yr change",
    "macro_mortgage30": "30-year mortgage rate", "macro_mortgage30_chg12m": "Mortgage rate, 1-yr change",
    "macro_cpi": "Consumer prices", "macro_cpi_chg12m": "Inflation", "macro_fedfunds": "Interest rate",
    "macro_fedfunds_chg12m": "Interest rate, 1-yr change", "macro_unemp_cook": "Unemployment rate",
    "macro_unemp_cook_chg12m": "Unemployment, 1-yr change", "in_tax_tif_district": "In a TIF district",
    "in_tax_special_service_area": "In a special service area",
    "in_econ_qualified_opportunity_zone": "In an opportunity zone", "in_econ_enterprise_zone": "In an enterprise zone",
    "in_econ_central_business_district": "In the central business district",
}
GROUP_LABELS = {"building": "Building", "location": "Location", "amenity_distance": "Nearby amenities",
                "temporal": "Timing", "market_history": "Local market", "macro": "Economy", "census": "Census"}
GROUP_COLORS = {"Building": "#2a78d6", "Local market": "#eb6834", "Location": "#1baf7a",
                "Nearby amenities": "#eda100", "Economy": "#6250d6", "Timing": "#e87ba4", "Census": "#008300"}
FIGURE_SECTIONS = {
    "Data exploration": ("eda_", "How prices, coverage and missing values look in the data."),
    "Model benchmark": ("B_", "Accuracy across models, over time and across areas."),
    "Error analysis": ("E_", "Where the models make their largest errors."),
    "Explainability": ("F_", "Which features drive the predictions."),
    "Feature groups": ("A_", "What happens when groups of features are removed."),
    "Price ranges": ("P_", "How well the 90% ranges and flags behave."),
}


def label(feature: str) -> str:
    """Readable name for a model input, including one-hot columns such as class_203."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    for base in sorted(FEATURE_LABELS, key=len, reverse=True):
        if feature.startswith(base + "_"):
            return f"{FEATURE_LABELS[base]}: {feature[len(base) + 1:].replace('infrequent_sklearn', 'other')}"
    m = re.match(r"prox_(?:avg_school_rating_in_half_mile|num_|nearest_)?(.*?)(?:_km)?$", feature)
    if feature.startswith("prox_num_") and m:
        return "Number of " + m.group(1).replace("_", " ")
    if feature.startswith("prox_nearest_") and m:
        return "Distance to nearest " + m.group(1).replace("_", " ")
    if feature.startswith("prox_"):
        return feature[5:].replace("_", " ").capitalize()
    if feature.startswith("macro_"):
        return "Economy: " + feature[6:].replace("_", " ")
    if feature.startswith("miss_"):
        return "Missing " + label(feature[5:]).lower()
    if feature.startswith("in_"):
        return "Inside " + feature[3:].replace("_", " ").replace("econ ", "").replace("tax ", "")
    return feature.replace("_", " ").capitalize()


def money(v: float) -> str:
    return f"${v:,.0f}"


def short_money(v: float) -> str:
    return f"${v / 1e6:.2f}M" if abs(v) >= 1e6 else f"${v / 1e3:,.0f}k"


def style(fig: go.Figure, height: int = 380, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="none", height=height, margin=dict(l=8, r=24, t=16, b=8),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_MUTED))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove":
                                                   ["lasso2d", "select2d", "autoScale2d"]})


@st.cache_data
def bench() -> pd.DataFrame:
    return pd.read_csv(METRICS / "benchmark_test.csv")


@st.cache_data
def flags():
    p = PREDICTIONS / "discrepancy_flags.parquet"
    return pd.read_parquet(p) if p.exists() else None


st.html("""<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1 {font-weight: 650; letter-spacing: -0.02em;}
  h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
  [data-testid="stMetric"] {background: #ffffff; border: 1px solid #e4e2dc; border-radius: 10px;
                            padding: 12px 14px;}
  [data-testid="stMetricLabel"] p {color: #6b6a64; font-size: 0.8rem;}
  [data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600;}
  .hero {background: #ffffff; border: 1px solid #e4e2dc; border-radius: 12px; padding: 22px 26px;}
  .hero .k {color: #6b6a64; font-size: 0.9rem; margin-bottom: 2px;}
  .hero .v {font-size: 2.6rem; font-weight: 650; letter-spacing: -0.02em; color: #1f1f1d; line-height: 1.15;}
  .hero .r {color: #3d3c38; font-size: 1.02rem; margin-top: 6px;}
  .hero .bar {position: relative; height: 8px; background: #ebe9e4; border-radius: 4px; margin: 16px 0 6px;}
  .hero .fill {position: absolute; height: 8px; background: #b7d3f6; border-radius: 4px;}
  .hero .dot {position: absolute; top: -4px; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%;
              background: #2a78d6; border: 3px solid #ffffff; box-shadow: 0 0 0 1px #2a78d6;}
  .hero .ends {display: flex; justify-content: space-between; color: #6b6a64; font-size: 0.82rem;}
  .note {color: #6b6a64; font-size: 0.88rem;}
</style>""")

if not any(MODELS.glob("*.joblib")) or not (FEATURE_STORE / "nbhd_profile.parquet").exists():
    st.error("No trained models or feature store found. Run `python -m src.pipeline` first.")
    st.stop()

st.title("Real Estate Price Prediction")
with st.spinner("Loading the trained models. The first start takes about half a minute..."):
    arts, interval = models()
    S = store()
prof = S["profile"]
prod = interval["model"] if interval else "LightGBM"

# ---- sidebar inputs
with st.sidebar:
    st.subheader("Describe the property")
    st.caption("Location")
    towns = sorted(prof["township_name"].dropna().unique())
    town = st.selectbox("Township", towns, index=towns.index("Chicago") if "Chicago" in towns else 0)
    nb_opts = prof[prof["township_name"] == town].sort_values("n_recent_sales", ascending=False)
    nbhd = st.selectbox("Neighbourhood", nb_opts.index.tolist(),
                        format_func=lambda n: f"{(prof.loc[n, 'municipality'] or 'Area').title()} · {n} · "
                                              f"median {short_money(prof.loc[n, 'median_price_recent'])}",
                        help="Assessor neighbourhood. The median is the recent sale price in that area.")
    st.caption("Building")
    pclass = st.selectbox("Property type", list(CLASS_LABELS), index=1, format_func=CLASS_LABELS.get)
    c1, c2 = st.columns(2)
    bldg = c1.number_input("Building area (sq ft)", 400, 15000, 1400, 50)
    land = c2.number_input("Land area (sq ft)", 600, 200000, 4500, 100)
    yb = c1.number_input("Year built", 1850, 2026, 1955)
    rooms = c2.number_input("Total rooms", 2, 30, 6)
    beds = c1.number_input("Bedrooms", 0, 15, 3)
    fb = c2.number_input("Full baths", 0, 10, 1)
    hb = c1.number_input("Half baths", 0, 5, 1)
    vdate = c2.date_input("Valuation date", pd.Timestamp("2025-06-01"),
                          min_value=pd.Timestamp("2016-01-01"), max_value=pd.Timestamp("2026-12-31"))
    with st.expander("More details (optional)"):
        st.caption("Anything left as 'typical' uses the most common value in the neighbourhood.")
        overrides = {}
        for col, lab, opts in OPTIONAL_DETAILS:
            v = st.selectbox(lab, [TYPICAL] + opts)
            if v != TYPICAL:
                overrides[col] = v
        prev_price = st.number_input("Previous sale price ($, 0 if unknown)", 0, 20_000_000, 0, 5000)
        prev_date = st.date_input("Previous sale date", pd.Timestamp("2018-06-01"))

ts = pd.Timestamp(vdate)
X = build_row(nbhd, ts, bldg, land, yb, beds, rooms, fb, hb, pclass, overrides=overrides,
              prev_sale_price=prev_price or None, prev_sale_date=pd.Timestamp(prev_date))
preds = predict_all(X)
main = preds.set_index("model").loc[prod]
iv = interval_for(main["pred_log"])
bt = bench()
test = bt[bt.split == "test"].set_index("model")

# ---- header and navigation
st.markdown(f"<span class='note'>Estimates a home's sale price from its size, age, location and the recent local "
            f"market, using machine-learning models trained on {len(S['comps']):,} past sales.</span>",
            unsafe_allow_html=True)
PAGES = ["Valuation", "Why this price", "Comparable sales", "Model comparison", "Price check",
         "Analysis figures", "How it works"]
SLUGS = {p.lower().replace(" ", "-"): p for p in PAGES}  # ?page=comparable-sales opens that section
page = st.segmented_control("Section", PAGES, default=SLUGS.get(st.query_params.get("page", ""), PAGES[0]),
                            label_visibility="collapsed") or PAGES[0]
st.write("")

if page == "Valuation":
    price = main["pred_usd"]
    if iv:
        lo, hi = iv
        pos = 100 * (price - lo) / (hi - lo) if hi > lo else 50
        band = (f"<div class='bar'><div class='fill' style='left:0;width:100%'></div>"
                f"<div class='dot' style='left:{pos:.1f}%'></div></div>"
                f"<div class='ends'><span>{money(lo)}</span><span>{money(hi)}</span></div>")
        rng = f"Likely range {money(lo)} – {money(hi)} (90% of similar homes sell in this range)"
    else:
        band, rng = "", ""
    st.html(f"<div class='hero'><div class='k'>Estimated sale price · {ts:%B %Y}</div>"
            f"<div class='v'>{money(price)}</div><div class='r'>{rng}</div>{band}</div>")
    a, b, c, d = st.columns(4)
    a.metric("Price per sq ft", f"${price / bldg:,.0f}")
    nb_med = prof.loc[nbhd, "median_price_recent"]
    b.metric("Vs. area median", f"{price / nb_med - 1:+.0%}",
             help=f"Recent median sale price in this neighbourhood: {money(nb_med)}")
    if prod in test.index:
        c.metric("Typical error", f"±{test.loc[prod, 'MedAPE']:.0%}",
                 help="Median error on 2024–25 sales the model never saw during training.")
        d.metric("Within 10%", f"{test.loc[prod, 'within_10pct']:.0%}",
                 help="Share of 2024–25 test sales predicted within 10% of the actual price.")
    st.caption(f"Model: {MODEL_LABELS.get(prod, prod)} (most accurate on the 2023 validation year).")

    st.subheader("Neighbourhood price trend")
    nm = S["nbhd_mkt"]
    nm = nm[nm.nbhd == nbhd].copy()
    nm["date"] = pd.Timestamp("2014-01-01") + pd.to_timedelta(nm["mi"] * 30.4375, unit="D")
    nm["median"] = np.exp(nm["nbhd_med_logp_12m"])
    fig = go.Figure()
    fig.add_scatter(x=nm["date"], y=nm["median"], mode="lines", line=dict(color=GREY, width=2),
                    name="Median sale price, previous 12 months",
                    hovertemplate="%{x|%b %Y}<br>Median %{y:$,.0f}<extra></extra>")
    if iv:
        fig.add_scatter(x=[ts, ts], y=[iv[0], iv[1]], mode="lines", line=dict(color="#b7d3f6", width=10),
                        name="Likely range", hoverinfo="skip")
    fig.add_scatter(x=[ts], y=[price], mode="markers", marker=dict(color=ACCENT, size=13, line=dict(color="white", width=2)),
                    name="This estimate", hovertemplate="This estimate<br>%{y:$,.0f}<extra></extra>")
    fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
    show(style(fig, 340, legend=True))
    st.caption("The grey line is the median price of homes sold in this neighbourhood over the previous 12 months.")

elif page == "Why this price":
    explained = prod if prod in TREE_MODELS else next(
        (m for m in test.sort_values("MAE").index if m in TREE_MODELS and m in arts), prod)
    st.subheader("What moves this estimate up or down")
    try:
        import shap
        a = arts[explained]
        pre, mdl = a["pipeline"].named_steps["pre"], a["pipeline"].named_steps["model"]
        Z = pd.DataFrame(pre.transform(X[a["features"]]), columns=pre.get_feature_names_out())
        ex = shap.TreeExplainer(mdl)
        sv = np.asarray(ex.shap_values(Z, check_additivity=False))[0]
        base = float(ex.expected_value if np.isscalar(ex.expected_value) else np.ravel(ex.expected_value)[0])
        contrib = pd.DataFrame({"feature": Z.columns, "shap": sv})
        contrib["name"] = contrib["feature"].map(label)
        # one-hot and transformed columns of the same input are summed under one readable name
        contrib = contrib.groupby("name", as_index=False)["shap"].sum()
        contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index)
        top, rest = contrib.head(12), contrib.iloc[12:]["shap"].sum()
        start = np.exp(base) * a["smear"]
        st.markdown(f"The model starts from an average home at **{money(start)}** and adjusts it for this "
                    f"property. Each bar shows how much one factor changes the price.")
        rows = pd.concat([top, pd.DataFrame({"name": ["All other factors"], "shap": [rest]})])
        rows["pct"] = np.exp(rows["shap"]) - 1
        rows = rows.iloc[::-1]
        colors = [GREY_LIGHT if n == "All other factors" else (UP if v >= 0 else DOWN)
                  for n, v in zip(rows["name"], rows["pct"])]
        fig = go.Figure(go.Bar(x=rows["pct"], y=rows["name"], orientation="h", marker=dict(color=colors),
                               text=[f"{v:+.1%}" for v in rows["pct"]], textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}: %{x:+.1%}<extra></extra>"))
        lo_x, hi_x = min(rows["pct"].min(), 0), max(rows["pct"].max(), 0)
        pad = 0.18 * (hi_x - lo_x)
        fig.update_xaxes(tickformat="+.0%", zeroline=True, zerolinecolor=GREY, zerolinewidth=1,
                         range=[lo_x - pad, hi_x + pad])
        fig.update_yaxes(ticksuffix="  ")
        show(style(fig, 520))
        c1, c2, c3 = st.columns(3)
        c1.metric("Average home", money(start))
        c2.metric("Net effect of this property's features", f"{np.exp(sv.sum()) - 1:+.0%}")
        c3.metric("Estimate", money(start * np.exp(sv.sum())))
        st.caption("Blue raises the price, red lowers it. Effects multiply, so they are shown as percentages. "
                   + (f"{MODEL_LABELS.get(prod, prod)} is not a tree model, so {MODEL_LABELS.get(explained)} "
                      f"is explained instead." if explained != prod else ""))
    except Exception as err:
        st.info(f"The breakdown is not available for this model ({err}).")

    imp = METRICS / "F_permutation_importance.csv"
    if imp.exists():
        st.subheader("What matters most across all homes")
        d = pd.read_csv(imp)
        d = d[d.model == prod].assign(name=lambda x: x["feature"].map(label),
                                      grp=lambda x: x["group"].map(GROUP_LABELS).fillna(x["group"]))
        d = (d.groupby(["name", "grp"], as_index=False)["importance"].sum()
             .sort_values("importance", ascending=False).head(15).iloc[::-1])
        fig = go.Figure()
        for g in [g for g in GROUP_COLORS if g in set(d["grp"])]:
            s = d[d.grp == g]
            fig.add_bar(x=s["importance"], y=s["name"], orientation="h", name=g, marker_color=GROUP_COLORS[g],
                        hovertemplate="%{y}<br>Importance %{x:.3f}<extra>" + g + "</extra>")
        fig.update_layout(barmode="relative", bargap=0.35)
        fig.update_yaxes(categoryorder="array", categoryarray=d["name"].tolist(), ticksuffix="  ")
        fig.update_xaxes(title_text="Increase in error when the feature is scrambled",
                         title_font=dict(color=INK_MUTED, size=12))
        show(style(fig, 480, legend=True))
        st.caption("Importance is how much the model's error grows on 2024–25 sales when a feature is shuffled.")

elif page == "Comparable sales":
    comp = comparables(nbhd, ts, bldg)
    st.subheader("Similar homes sold nearby")
    st.caption(f"Earlier sales in neighbourhood {nbhd} within two years before {ts:%B %Y}, closest in size first. "
               f"Locations are rounded to about 100 m.")
    if len(comp):
        ppsf = (comp.sale_price / comp.char_bldg_sf).median()
        a, b, c = st.columns(3)
        a.metric("Median price of these sales", money(comp.sale_price.median()))
        b.metric("Median price per sq ft", f"${ppsf:,.0f}")
        c.metric(f"Implied value for {bldg:,} sq ft", money(ppsf * bldg))
        m = comp.dropna(subset=["lat", "lon"])
        if len(m):
            fig = go.Figure(go.Scattermap(
                lat=m["lat"], lon=m["lon"], mode="markers",
                marker=dict(size=14, color=m["sale_price"], colorscale=[[i / 5, c] for i, c in enumerate(SEQ_BLUE)],
                            colorbar=dict(title="Price", tickprefix="$", tickformat="~s", thickness=12)),
                customdata=np.c_[m["sale_date"].dt.strftime("%b %Y"), m["char_bldg_sf"].fillna(0)],
                hovertemplate="%{marker.color:$,.0f}<br>Sold %{customdata[0]}<br>%{customdata[1]:,.0f} sq ft<extra></extra>"))
            fig.update_layout(map=dict(style=MAP_STYLE, center=dict(lat=m["lat"].mean(), lon=m["lon"].mean()), zoom=13.5))
            show(style(fig, 460))
        t = comp.rename(columns={"sale_date": "Sold", "sale_price": "Price", "char_bldg_sf": "Area (sq ft)",
                                 "char_yrblt": "Year built", "char_beds": "Bedrooms", "baths_total": "Bathrooms",
                                 "class": "Type"})
        t["Type"] = t["Type"].astype(str).map(CLASS_LABELS).fillna(t["Type"])
        t["Price per sq ft"] = t["Price"] / t["Area (sq ft)"]
        st.dataframe(t[["Sold", "Price", "Price per sq ft", "Area (sq ft)", "Year built", "Bedrooms", "Bathrooms", "Type"]],
                     hide_index=True, width="stretch",
                     column_config={"Sold": st.column_config.DateColumn(format="MMM YYYY"),
                                    "Price": st.column_config.NumberColumn(format="$%,.0f"),
                                    "Price per sq ft": st.column_config.NumberColumn(format="$%,.0f"),
                                    "Area (sq ft)": st.column_config.NumberColumn(format="%,.0f"),
                                    "Year built": st.column_config.NumberColumn(format="%d")})
    else:
        st.info("No earlier sales were found in this neighbourhood in the two years before the valuation date.")

elif page == "Model comparison":
    st.subheader("What each model predicts for this property")
    p = preds.copy()
    p["label"] = p["model"].map(MODEL_LABELS).fillna(p["model"])
    ml = p[~p.model.isin(BASELINES)].sort_values("pred_usd")
    fig = go.Figure()
    if iv:
        fig.add_vrect(x0=iv[0], x1=iv[1], fillcolor="#cde2fb", opacity=0.5, line_width=0, layer="below")
        fig.add_annotation(x=(iv[0] + iv[1]) / 2, y=1.04, yref="paper", text="likely range of the main model",
                           showarrow=False, font=dict(color=INK_MUTED, size=12))
    fig.add_vline(x=main["pred_usd"], line=dict(color=ACCENT, width=1, dash="dot"))
    is_main = ml.model == prod
    fig.add_scatter(x=ml["pred_usd"], y=ml["label"], mode="markers+text",
                    marker=dict(size=[16 if m else 11 for m in is_main], color=[ACCENT if m else GREY for m in is_main],
                                line=dict(color="white", width=2)),
                    text=[f"  {money(v)}  ({v / main['pred_usd'] - 1:+.1%})" if not m else f"  {money(v)}  main model"
                          for v, m in zip(ml["pred_usd"], is_main)],
                    textposition="middle right", textfont=dict(color=INK, size=12), cliponaxis=False,
                    hovertemplate="%{y}<br>%{x:$,.0f}<extra></extra>")
    lo_x = min(ml["pred_usd"].min(), iv[0] if iv else np.inf)
    hi_x = max(ml["pred_usd"].max(), iv[1] if iv else -np.inf)
    pad = (hi_x - lo_x) * 0.12
    fig.update_xaxes(range=[lo_x - pad, hi_x + pad * 3.5], tickprefix="$", tickformat="~s")
    show(style(fig, 44 * len(ml) + 90))
    spread = ml["pred_usd"].max() / ml["pred_usd"].min() - 1
    st.caption(f"The machine-learning models agree to within {spread:.0%} of each other here. Percentages are "
               f"relative to the main model.")
    bl = p[p.model.isin(BASELINES)].set_index("model")
    if len(bl):
        st.markdown("**Simple reference methods** — the models above should beat these:")
        cols = st.columns(len(bl))
        for col, (m, r) in zip(cols, bl.iterrows()):
            col.metric(MODEL_LABELS.get(m, m), money(r["pred_usd"]))

    st.subheader("Accuracy on 2024–25 sales the models never saw")
    t = test.reset_index()
    t["label"] = t["model"].map(MODEL_LABELS).fillna(t["model"])
    t = t.sort_values("MAE", ascending=False)
    colors = [ACCENT if m == prod else (GREY_LIGHT if m in BASELINES else GREY) for m in t.model]
    fig = go.Figure(go.Bar(x=t["MAE"], y=t["label"], orientation="h", marker=dict(color=colors),
                           text=[f"${v / 1e3:,.1f}k" for v in t["MAE"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>Average error %{x:$,.0f}<extra></extra>"))
    fig.update_xaxes(tickprefix="$", tickformat="~s", title_text="Average error per sale (lower is better)",
                     title_font=dict(color=INK_MUTED, size=12))
    show(style(fig, 470))
    st.caption("Blue is the main model; light grey bars are the simple reference methods.")

    tbl = t.sort_values("MAE")[["label", "MAE", "MedAPE", "within_10pct", "R2", "fit_s"]].rename(columns={
        "label": "Model", "MAE": "Average error", "MedAPE": "Typical % error", "within_10pct": "Within 10%",
        "R2": "R²", "fit_s": "Training time (s)"})
    tbl[["Typical % error", "Within 10%"]] *= 100
    st.dataframe(tbl, hide_index=True, width="stretch", height=35 * (len(tbl) + 1) + 3, column_config={
        "Average error": st.column_config.NumberColumn(format="$%,.0f", help="Mean absolute error in dollars"),
        "Typical % error": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=45,
                                                           help="Median absolute percentage error"),
        "Within 10%": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=50,
                                                      help="Share of sales predicted within 10%"),
        "R²": st.column_config.NumberColumn(format="%.3f"),
        "Training time (s)": st.column_config.NumberColumn(format="%,.0f")})

elif page == "Price check":
    f = flags()
    st.subheader("Sales that look over- or under-priced")
    if f is None:
        st.info("Run `python -m src.analysis.discrepancy` to generate this view.")
    else:
        st.caption("Every 2024–25 test sale is compared with the main model's likely range. Sales outside it are "
                   "flagged. 'Sold below' often means a distressed sale or poor condition the data cannot see; "
                   "'sold above' often means a renovation or unrecorded quality.")
        share = f.flag.value_counts(normalize=True)
        a, b, c = st.columns(3)
        a.metric("Within the likely range", f"{share.get('within expected range', 0):.0%}")
        b.metric("Sold above model value", f"{share.get('sold above model value', 0):.0%}")
        c.metric("Sold below model value", f"{share.get('sold below model value', 0):.0%}")

        f1, f2 = st.columns([1, 1])
        which = f1.multiselect("Show", list(FLAG_COLORS)[1:] + list(FLAG_COLORS)[:1],
                               default=["sold above model value", "sold below model value"])
        names = (prof.reset_index().drop_duplicates("township_code").set_index("township_code")["township_name"]
                 if "township_code" in prof.columns else pd.Series(dtype=str))
        f = f.assign(township=f.township_code.astype(str).map(names).fillna(f.township_code.astype(str)))
        tw_sel = f2.multiselect("Townships", sorted(f.township.unique()))
        g = f[f.flag.isin(which)]
        if tw_sel:
            g = g[g.township.isin(tw_sel)]

        fig = go.Figure()
        for fl in [x for x in FLAG_COLORS if x in which]:
            s = f[f.flag == fl]
            if tw_sel:
                s = s[s.township.isin(tw_sel)]
            fig.add_histogram(x=s["gap_pct"].clip(-0.9, 1.5), name=fl.capitalize(), marker_color=FLAG_COLORS[fl],
                              xbins=dict(start=-0.9, end=1.5, size=0.025),
                              hovertemplate="%{x:+.0%}: %{y:,} sales<extra></extra>")
        fig.update_layout(barmode="overlay", bargap=0.05)
        fig.update_xaxes(tickformat="+.0%", title_text="Sale price compared with model value",
                         title_font=dict(color=INK_MUTED, size=12))
        show(style(fig, 300, legend=True))

        gg = g.dropna(subset=["lat"])
        gg = gg.sample(min(4000, len(gg)), random_state=0)
        if len(gg):
            st.markdown(f"**{len(g):,} sales** match the filters" + (" (4,000 shown on the map)." if len(g) > 4000 else "."))
            fig = go.Figure()
            for fl in [x for x in FLAG_COLORS if x in which]:
                s = gg[gg.flag == fl]
                fig.add_scattermap(lat=s["lat"], lon=s["lon"], mode="markers", name=fl.capitalize(),
                                   marker=dict(size=7, color=FLAG_COLORS[fl], opacity=0.75),
                                   customdata=np.c_[s["actual_usd"], s["pred_usd"], s["gap_pct"]],
                                   hovertemplate="Sold %{customdata[0]:$,.0f}<br>Model %{customdata[1]:$,.0f}"
                                                 "<br>Difference %{customdata[2]:+.0%}<extra></extra>")
            fig.update_layout(map=dict(style=MAP_STYLE, center=dict(lat=gg["lat"].mean(), lon=gg["lon"].mean()),
                                       zoom=9 if not tw_sel else 11))
            show(style(fig, 520, legend=True))
            t = g.sort_values("gap_pct")[["sale_date", "township", "actual_usd", "pred_usd", "gap_pct", "char_bldg_sf",
                                          "age_at_sale", "flag_distressed"]].head(500)
            t["gap_pct"] *= 100
            st.dataframe(t.rename(columns={"sale_date": "Sold", "township": "Township", "actual_usd": "Sale price",
                                           "pred_usd": "Model value", "gap_pct": "Difference",
                                           "char_bldg_sf": "Area (sq ft)", "age_at_sale": "Age (years)",
                                           "flag_distressed": "Distressed sale"}),
                         hide_index=True, width="stretch", column_config={
                             "Sold": st.column_config.DateColumn(format="MMM YYYY"),
                             "Sale price": st.column_config.NumberColumn(format="$%,.0f"),
                             "Model value": st.column_config.NumberColumn(format="$%,.0f"),
                             "Difference": st.column_config.NumberColumn(format="%+.0f%%"),
                             "Area (sq ft)": st.column_config.NumberColumn(format="%,.0f"),
                             "Age (years)": st.column_config.NumberColumn(format="%.0f")})
        else:
            st.info("No sales match these filters.")

elif page == "Analysis figures":
    st.subheader("Analysis figures")
    sec = st.radio("Topic", list(FIGURE_SECTIONS), horizontal=True, label_visibility="collapsed")
    prefix, blurb = FIGURE_SECTIONS[sec]
    st.caption(blurb)
    figs = sorted(FIGS.glob(f"{prefix}*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2, gap="large")
        for col, fp in zip(cols, figs[i:i + 2]):
            title = fp.stem[len(prefix):].replace("_", " ").replace("medape", "error").replace("nbhd", "neighbourhood")
            col.markdown(f"**{title[:1].upper() + title[1:]}**")
            col.image(str(fp), width="stretch")

else:
    md = ROOT / "app" / "methodology.md"
    st.markdown(md.read_text(encoding="utf-8") if md.exists() else "See docs/decisions.md")
    cov = METRICS / "interval_coverage.csv"
    if cov.exists():
        cv = pd.read_csv(cov)
        overall = cv[cv.by == "overall"]["coverage"]
        dec = cv[cv.by == "predicted_price_decile"].copy()
        if len(dec):
            st.subheader("Does the 90% range hold up?")
            if len(overall):
                st.markdown(f"On 2024–25 sales, **{overall.iloc[0]:.1%}** of actual prices fell inside the range "
                            f"(target 90%).")
            dec["label"] = "Decile " + (dec["group"].astype(int) + 1).astype(str)
            fig = go.Figure()
            fig.add_hline(y=0.9, line=dict(color=INK_MUTED, dash="dash", width=1))
            fig.add_scatter(x=dec["label"], y=dec["coverage"], mode="markers+text",
                            marker=dict(color=ACCENT, size=13, line=dict(color="white", width=2)),
                            text=[f"{v:.0%}" for v in dec["coverage"]], textposition="top center",
                            hovertemplate="%{x}<br>Coverage %{y:.1%}<extra></extra>")
            fig.update_yaxes(range=[0.75, 1.0], tickformat=".0%")
            fig.update_xaxes(title_text="Predicted price, cheapest to most expensive",
                             title_font=dict(color=INK_MUTED, size=12))
            show(style(fig, 320))
            st.caption("Each dot is the share of actual prices inside the range, for homes grouped by predicted "
                       "price. The dashed line is the 90% target.")
