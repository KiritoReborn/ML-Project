"""Streamlit UI.  Run from the project root: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ARTIFACTS, FIGS, METRICS, PREDICTIONS, RUN_MANIFEST, read_manifest
from src.inference import predict
from src.models import form_adjustment, hybrid
from src.models.data import VAL_END

st.set_page_config(page_title="Real Estate Price Prediction", layout="wide")
st.html("""
<style>
[data-testid="stMetricValue"] > div {
    font-variant-numeric: tabular-nums;
    white-space: normal;
    overflow-wrap: anywhere;
}
[data-testid="stCaptionContainer"] {
    opacity: 1;
    color: #4b5563;
}
</style>
""")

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


MAP_STYLE = "carto-positron"
# one colour per flag, so the histogram and the map agree
FLAG_COLOURS = {"sold above model value": "#0d6cc4", "sold below model value": "#e07b39", "within expected range": "#8d8c85"}
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False}


def chart(fig, **kwargs):
    st.plotly_chart(fig, config=PLOT_CONFIG, **kwargs)


AREA = {"nbhd": "Neighbourhood", "town": "Township"}
STAT = {"mean_logp_12m": "average price, past 12 months", "med_logp_12m": "median price, past 12 months",
        "med_logp_6m": "median price, past 6 months", "med_ppsf_12m": "median price per sqft, past 12 months",
        "iqr_logp_12m": "price spread, past 12 months", "growth_6m": "price growth, past 6 months",
        "n_12m": "sales count, past 12 months", "n_3m": "sales count, past 3 months"}
NAMES = {"char_bldg_sf": "Building area", "char_land_sf": "Land area", "char_yrblt": "Year built",
         "age_at_sale": "Building age", "baths_total": "Bathrooms", "char_rooms": "Rooms", "char_beds": "Bedrooms",
         "char_fbath": "Full baths", "char_hbath": "Half baths", "char_air": "Air conditioning",
         "char_bsmt": "Basement", "char_bsmt_fin": "Basement finish", "char_ext_wall": "Exterior wall",
         "char_cnst_qlty": "Construction quality", "char_repair_cnd": "Repair condition",
         "prev_logp": "Previous sale price", "has_prev_sale": "Has a previous sale",
         "months_since_prev_sale": "Months since previous sale",
         "nbhd_rel_prev": "Previous sale vs neighbourhood median", "time_index_months": "Market date (trend)",
         "sale_month": "Month of sale", "lat": "Latitude", "lon": "Longitude", "dist_loop_km": "Distance to downtown",
         "bearing_loop": "Direction from downtown", "class": "Property class", "nbhd": "Neighbourhood code",
         "township_code": "Township", "zip_code": "ZIP code", "is_multifamily": "Multi-family",
         "bldg_to_land_ratio": "Building-to-land ratio", "sqft_per_room": "Sqft per room"}


def input_label(name):
    if name in NAMES:
        return NAMES[name]
    area, _, stat = name.partition("_")
    if area in AREA and stat in STAT:
        return f"{AREA[area]} {STAT[stat]}"
    if name.startswith("prox_nearest_") and name.endswith("_km"):
        return "Distance to nearest " + name[13:-3].replace("_", " ")
    if name.startswith("char_"):
        return "Building: " + name[5:].replace("_", " ")
    return name.replace("_", " ").capitalize()


def read_table(path):
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def run_caption(name, run):
    mode = "Quick " if run.get("quick") else "Full " if "quick" in run else ""
    rows = f" · {run['fit_rows']:,} fit sales" if "fit_rows" in run else ""
    features = f" · {run['n_features']} original predictors" if "n_features" in run else ""
    return f"{mode}{name} run{rows}{features}"


def map_center(sales):
    return {"lat": float(sales.lat.median()), "lon": float(sales.lon.median())}


@st.cache_resource(show_spinner="Loading verified hybrid valuation")
def load_hybrid(folder, run_id):
    model, history, interval = hybrid.load_bundle(folder)
    evaluation = pd.read_csv(folder / "evaluation.csv")
    sales = pd.read_parquet(folder / "predictions.parquet")
    return model, history, interval, evaluation, sales


@st.cache_resource(show_spinner=False)
def load_form_adjustment(folder, base_id, run_id):
    return form_adjustment.load(folder, base_id)


@st.cache_resource(show_spinner=False)
def tree_explainer(name, _model):
    import shap
    return shap.TreeExplainer(_model)


def hybrid_coverage(evaluation, sales, band):
    overall = evaluation.rename(columns={"period": "split", "median_width": "median_width_usd"})
    overall = overall.assign(by="overall", group="all")[["split", "by", "group", "n", "coverage",
                                                         "median_width_usd", "upper_miss_rate", "lower_miss_rate"]]
    sales = sales.assign(covered=sales.sale_price.between(sales.lower, sales.upper),
                         width=sales.upper - sales.lower,
                         upper_miss=sales.sale_price.gt(sales.upper),
                         lower_miss=sales.sale_price.lt(sales.lower),
                         predicted_price_bucket=np.digitize(np.log(sales.prediction), band["pred_log_edges"]) + 1,
                         sale_year=sales.sale_date.dt.year)
    groups = [overall]
    for key in ("township_code", "predicted_price_bucket", "sale_year"):
        part = sales.groupby(["period", key], dropna=False).agg(
            n=("covered", "size"), coverage=("covered", "mean"), median_width_usd=("width", "median"),
            upper_miss_rate=("upper_miss", "mean"), lower_miss_rate=("lower_miss", "mean"),
        ).reset_index().rename(columns={"period": "split", key: "group"})
        groups.append(part.assign(by=key))
    return pd.concat(groups, ignore_index=True)


st.title("Real Estate Price Prediction")
benchmark_models, benchmark_interval, benchmark_run = {}, None, {}
benchmark_error = None
try:
    benchmark_models, benchmark_interval = predict.models()
    if RUN_MANIFEST.is_file():
        benchmark_run = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
except Exception as exc:  # optional models must not stop the served valuation
    benchmark_error = f"Live benchmark estimates unavailable. {exc}"

compact = None
try:
    compact, compact_interval = predict.compact_model()
except Exception:
    compact_interval = None

hybrid_folder = Path(os.environ.get("RE_HYBRID_BUNDLE", ARTIFACTS / "hybrid-v1")).expanduser().resolve()
hybrid_run, hybrid_model = None, None
hybrid_error = None
if (hybrid_folder / "manifest.json").is_file():
    try:
        manifest = read_manifest(hybrid_folder / "manifest.json",
                                 [hybrid_folder / "evaluation.csv", hybrid_folder / "predictions.parquet"])
        if manifest.get("version") != 1 or manifest.get("smoke") is not False:
            raise ValueError("A completed full hybrid run is required.")
        model, history, band, evaluation, sales = load_hybrid(hybrid_folder, manifest["id"])
        if band["model"] != manifest["candidate"] or len(sum(model["groups"], [])) != manifest["feature_count"]:
            raise ValueError("The selected model, feature inventory and range must come from the same run.")
        if band.get("history_mode", manifest["history_mode"]) != manifest["history_mode"]:
            raise ValueError("The selected prediction range uses a different market-history policy.")
        selection = evaluation.loc[evaluation.history.eq(manifest["history_mode"])
                                   & evaluation.period.isin(["test", "drift_2026"])]
        if selection.period.eq("test").sum() != 1:
            raise ValueError("The selected history policy needs one matched test report.")
        coverage = hybrid_coverage(selection, sales, band)
        hybrid_run, hybrid_model, interval = manifest, model, band
    except Exception as exc:
        hybrid_error = f"Hybrid valuation unavailable. {exc}"

if hybrid_run is None:
    interval = compact_interval or benchmark_interval

try:
    if interval is None:
        raise RuntimeError(benchmark_error or "No validated model bundle is available.")
    S = predict.store()
except RuntimeError as exc:
    st.error(f"{exc} To rebuild everything, run `python -m src.pipeline`.")
    st.stop()

prof = S["profile"]
town_names = prof.set_index("township_code")["township_name"].to_dict() if "township_code" in prof else {}
prod = interval["model"]
level = f"{interval.get('level', .9):.0%}"
if hybrid_run is not None:
    original_count = hybrid_run.get("original_feature_count", hybrid_run["feature_count"])
    run = run_caption("hybrid", {"quick": False, "fit_rows": hybrid_run["fit_rows"],
                                 "n_features": original_count})
    if hybrid_run["feature_count"] != original_count:
        run += f" · {hybrid_run['feature_count']} total predictors"
    lag = hybrid_run["lag_days"]
    cutoff = hybrid_model["freeze"]
    history_policy = (f"History is frozen at {min(pd.Timestamp(cutoff), history.snapshot):%b %d, %Y}."
                      if cutoff else f"History updates as of the valuation date up to {history.snapshot:%b %d, %Y}.")
    lag_caption = (f"{history_policy} The model assumes sales enter the history {lag} days after the recorded sale date. "
                   "Area summaries use the prior 12 completed months of assumed availability.")
    if hybrid_model["extra"] == "hpi":
        lag_caption += " The price index uses original releases available before the valuation month."
else:
    run = run_caption("compact", compact["run"]) if compact is not None else run_caption("benchmark", benchmark_run)
    coverage = read_table(compact["coverage_path"] if compact is not None else METRICS / "interval_coverage.csv")
test_coverage = coverage.query("by == 'overall' and split == 'test'") if not coverage.empty else coverage
# the primary hybrid result keeps history frozen, while the served estimate may use rolling history
frozen_test = pd.DataFrame()
if hybrid_run is not None and hybrid_run["history_mode"] == "rolling":
    frozen_test = evaluation.loc[evaluation.period.eq("test") & evaluation.history.eq("fixed_June_2023")]
flag_path = PREDICTIONS / ("compact_discrepancy_flags.parquet" if compact is not None else "discrepancy_flags.parquet")
benchmark = read_table(METRICS / "benchmark_test.csv")
compact_comparison = read_table(METRICS / "compact_comparison.csv") if compact is not None else pd.DataFrame()

st.caption("Estimate a residential sale price in a supported neighbourhood. "
           f"Reference data include {len(S['comps']):,} screened sales.")
if hybrid_error:
    st.warning(hybrid_error)
if hybrid_run is None and compact is None:
    st.caption(f"{run}. The app is using the benchmark valuation model.")

# one section is rendered at a time; maps built inside hidden tabs initialise at zero size and stay blank
PAGES = ["Valuation", "Model comparison", "Explanation", "Comparable sales", "Price gaps", "Analyses", "Methodology"]
SLUGS = {name.lower().replace(" ", "-"): name for name in PAGES}  # ?page=price-gaps opens that section
page = st.segmented_control("Section", PAGES, default=SLUGS.get(st.query_params.get("page", ""), PAGES[0]),
                            label_visibility="collapsed") or PAGES[0]

with st.sidebar:
    st.header("Property details")
    towns = sorted(prof["township_name"].dropna().unique())
    if not towns:
        st.error("The feature store contains no supported townships.")
        st.stop()
    town = st.selectbox("Township", towns)
    nb_opts = prof[prof["township_name"] == town].sort_values("n_recent_sales", ascending=False)
    municipalities = nb_opts["municipality"].fillna(town).str.title()
    nbhd = st.selectbox("Assessor neighbourhood", nb_opts.index.tolist(),
                        format_func=lambda n: f"{n} · {municipalities.loc[n]}")
    pclass = st.selectbox("Property class", list(CLASS_LABELS), index=1, format_func=CLASS_LABELS.get)
    vdate = st.date_input("Valuation date", pd.Timestamp("2025-06-01"),
                          min_value=VAL_END + pd.Timedelta(days=1), max_value=pd.Timestamp("2026-12-31"),
                          help="Choose a date from July 2023 through December 2026.")
    example = st.checkbox("Start with example building details", value=True)
    if not example:
        st.caption("Enter any measurements you know. Blank fields use the fitted model's missing-value rules.")
    c1, c2 = st.columns(2)

    def measurement(column, label, minimum, maximum, typical, step=1):
        value = column.number_input(label, min_value=minimum, max_value=maximum,
                                    value=typical if example else None, step=step,
                                    key=f"{label}_{example}")
        return np.nan if value is None else value

    bldg = measurement(c1, "Building area (sqft)", 300, 20000, 1400, 50)
    land = measurement(c2, "Land area (sqft)", 500, 500000, 4500, 100)
    yb = measurement(c1, "Year built", 1830, 2026, 1955)
    rooms = measurement(c2, "Total rooms", 1, 40, 6)
    beds = measurement(c1, "Bedrooms", 0, 20, 3)
    fb = measurement(c2, "Full baths", 0, 15, 1)
    hb = measurement(c1, "Half baths", 0, 10, 1)
    with st.expander("More building details (optional)"):
        st.caption("Typical details use the most common recorded value in the neighbourhood.")
        overrides = {}
        for col, label, opts in OPTIONAL_DETAILS:
            v = st.selectbox(label, [TYPICAL] + opts)
            if v != TYPICAL:
                overrides[col] = v
        prev_price, prev_date, latitude, longitude, pin = None, None, None, None, None
        if hybrid_run is not None:
            pin = st.text_input("Parcel PIN", max_chars=24,
                                help="Optional 14-digit parcel PIN for an earlier sale in the verified history.")
            if hybrid_model["extra"] == "comp":
                st.caption("Enter both coordinates for model comparables. Blank coordinates use the neighbourhood location.")
                lat_col, lon_col = st.columns(2)
                latitude = lat_col.number_input("Latitude", 41.45, 42.20, value=None, step=.001, format="%.6f")
                longitude = lon_col.number_input("Longitude", -88.30, -87.50, value=None, step=.001, format="%.6f")
        else:
            prev_price = st.number_input("Previous sale price (USD)", min_value=1, max_value=20_000_000,
                                         value=None, step=5_000, placeholder="Unknown")
            prev_date = st.date_input("Previous sale date", value=None, min_value=pd.Timestamp("1900-01-01"),
                                      max_value=min(VAL_END, pd.Timestamp(vdate) - pd.Timedelta(days=30)) if vdate else VAL_END,
                                      disabled=prev_price is None or vdate is None,
                                      help="Use a sale dated at least 30 days before valuation and by June 30, 2023.")

ts = pd.Timestamp(vdate)
X, input_error = None, None
try:
    if vdate is None:
        raise ValueError("Choose a valuation date.")
    if pin:
        pin = re.sub(r"[\s-]", "", pin)
        if not re.fullmatch(r"[0-9]{14}", pin):
            raise ValueError("Enter the 14 digits of the parcel PIN, or leave it blank.")
    if (latitude is None) != (longitude is None):
        raise ValueError("Enter both latitude and longitude, or leave both blank.")
    if latitude is not None:
        overrides.update(lat=latitude, lon=longitude)
    X = predict.build_row(nbhd, ts, bldg, land, yb, beds, rooms, fb, hb, pclass,
                          overrides=overrides, prev_sale_price=prev_price,
                          prev_sale_date=pd.Timestamp(prev_date) if prev_price is not None else None)
except ValueError as exc:
    input_error = str(exc)

preds, iv, main_pred = pd.DataFrame(), None, None
hybrid_inputs = None
if X is not None:
    if benchmark_models:
        preds = predict.predict_all(X)
    if compact is not None:
        compact_pred = predict.predict_compact(X)
        preds = pd.concat([preds, pd.DataFrame([compact_pred])], ignore_index=True)
    if hybrid_run is not None:
        raw = X.assign(sale_date=ts, pin=pin, nbhd=nbhd, township_code=prof.loc[nbhd, "township_code"])
        hybrid_inputs = hybrid.prepare_valuation(hybrid_model, history, raw)
        amount = float(hybrid.predict_matrix(hybrid_model, hybrid_inputs)[0])
        main_pred = {"model": prod, "pred_log": float(np.log(amount)), "pred_usd": amount}
        preds = pd.concat([preds, pd.DataFrame([main_pred])], ignore_index=True)
        iv = predict.interval_for(main_pred["pred_log"], interval=interval)
    elif compact is not None:
        main_pred = compact_pred
        iv = predict.interval_for(main_pred["pred_log"], interval=interval)
    else:
        main_pred = preds.set_index("model").loc[prod]
        iv = predict.interval_for(main_pred["pred_log"])

if page == "Valuation":
    date_label = f" · {vdate:%b %d, %Y}" if vdate else ""
    st.caption(f"**{prod}** · {run}{date_label} · Neighbourhood {nbhd}")
    if input_error:
        st.error(input_error)
    else:
        a, b, c = st.columns([1, 1.65, 1])
        a.metric("Estimated sale price", f"${main_pred['pred_usd']:,.0f}")
        if iv is not None:
            b.metric(f"Nominal {level} range", f"${iv[0]:,.0f} – ${iv[1]:,.0f}")
        scoring_report = compact_comparison if compact is not None else benchmark
        test_metric = (selection.query("period == 'test'") if hybrid_run is not None else
                       scoring_report.query("model == @prod and split == 'test'") if not scoring_report.empty else scoring_report)
        if not test_coverage.empty:
            c.metric("Range coverage on test sales", f"{test_coverage['coverage'].iloc[0]:.1%}")
        if not test_metric.empty and not frozen_test.empty:
            st.caption(f"Median absolute percentage error on 2024–25 test sales was "
                       f"{frozen_test['MedAPE'].iloc[0]:.1%} with sale history frozen at June 2023 (primary result) and "
                       f"{test_metric['MedAPE'].iloc[0]:.1%} with rolling history, which assumes sales are visible after "
                       f"{lag} days. The range coverage shown is for rolling history.")
        elif not test_metric.empty:
            st.caption(f"Median absolute percentage error on 2024–25 test sales was {test_metric['MedAPE'].iloc[0]:.1%}.")
        if iv is not None:
            st.caption("The range uses July–December 2023 calibration sales. See Methodology for measured "
                       "coverage on 2024–25 test sales and partial 2026 drift sales.")
        if any(pd.isna(value) for value in (bldg, land, yb, rooms, beds, fb, hb)):
            st.info("Blank measurements use the fitted model's missing-value rules. "
                    "Accuracy may differ from the results measured on assessor records.")
        form_folder = hybrid_folder / "form"
        if (hybrid_run is not None and (form_folder / "manifest.json").is_file() and not pin and not overrides
                and hybrid_inputs[list(form_adjustment.MEASUREMENTS)].notna().all(axis=None)):
            try:
                form_run = read_manifest(form_folder / "manifest.json")
                form_model, form_band, form_test = load_form_adjustment(form_folder, hybrid_run["id"], form_run["id"])
                value = float(form_adjustment.estimate(form_model, hybrid_inputs, main_pred["pred_usd"])[0])
                lower, upper = predict.interval_for(np.log(value), interval=form_band)
                with st.container(border=True):
                    estimate, price_range = st.columns([1, 1.65])
                    estimate.metric("Form-adjusted estimate", f"${value:,.0f}")
                    price_range.metric("Form-adjusted 90% range", f"${lower:,.0f} - ${upper:,.0f}")
                    st.caption(f"For complete basic inputs without a PIN. Test MAE ${form_test['MAE']:,.0f} "
                               f"and range coverage {form_test['coverage']:.1%} on {form_test['n']:,} matched sales.")
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                st.info(f"Form-adjusted estimate unavailable. {exc}")
        st.subheader("Neighbourhood price history")
        nm = S["nbhd_mkt"].loc[lambda d: d.nbhd == nbhd].dropna(subset=["nbhd_med_logp_12m"]).copy()
        if hybrid_run is not None:
            st.caption(lag_caption)
            if pin:
                st.caption("Eligible prior sale found for the parcel PIN." if hybrid_inputs["has_prev_sale"].iloc[0]
                           else "No eligible prior sale found for the parcel PIN.")
            log_median = hybrid_inputs["nbhd_med_logp_12m"].iloc[0]
            if pd.notna(log_median):
                st.write(f"Median price in the model's prior 12-month neighbourhood window **${np.exp(log_median):,.0f}**")
            else:
                st.info("The model's prior 12-month neighbourhood summary is unavailable for this selection.")
        elif nm.empty:
            st.info("Historical neighbourhood price summaries are unavailable for this selection.")
        else:
            nm["date"] = pd.Timestamp("2014-01-01") + nm["mi"].apply(lambda m: pd.DateOffset(months=int(m)))
            nm["median_price_prior_12m"] = np.exp(nm["nbhd_med_logp_12m"])
            fig = px.line(nm.sort_values("date"), x="date", y="median_price_prior_12m",
                          labels={"date": "Market window month", "median_price_prior_12m": "Prior 12-month price (USD)"})
            fig.add_hline(y=main_pred["pred_usd"], line_dash="dash", line_color="#2b8c88",
                          annotation_text="Current estimate")
            fig.update_yaxes(tickprefix="$", hoverformat=",.0f")
            fig.update_traces(hovertemplate="%{x|%b %Y}<br>$%{y:,.0f}<extra></extra>")
            fig.update_layout(height=340, margin=dict(t=20, b=24))
            chart(fig, width="stretch")
            st.caption("Market features use sale history frozen at June 30, 2023.")
        with st.expander("Model input row"):
            if hybrid_run is not None:
                display_row = hybrid.inputs(hybrid_inputs, hybrid_model["groups"])
            else:
                display_row = X[compact["features"]] if compact is not None and "features" in compact else X
            st.dataframe(display_row.T.rename(columns={0: "value"}).astype(str))

if page == "Model comparison":
    st.subheader("Estimates for this property")
    if hybrid_run is not None and (compact is not None or benchmark_models):
        st.caption("The selected hybrid estimate uses its own as-of history. Earlier compact and benchmark "
                   "estimates use their frozen 2023 history and neighbourhood profiles.")
    if input_error:
        st.info("Correct the property details to compare estimates.")
    else:
        p2 = preds.sort_values("pred_usd")
        main = p2.model.eq(prod)
        fig = px.scatter(p2, x="pred_usd", y="model", labels={"pred_usd": "Estimated sale price (USD)", "model": "Model"},
                         text=[f"  ${v:,.0f}  ({v / main_pred['pred_usd'] - 1:+.1%})" if not m else f"  ${v:,.0f}  selected"
                               for v, m in zip(p2.pred_usd, main)])
        fig.update_traces(marker=dict(size=[15 if m else 10 for m in main], color=["#2a78d6" if m else "#8d8c85" for m in main],
                                      line=dict(color="white", width=2)),
                          textposition="middle right", cliponaxis=False,
                          hovertemplate="%{y}<br>$%{x:,.0f}<extra></extra>")
        lo_x, hi_x = p2.pred_usd.min(), p2.pred_usd.max()
        if iv is not None:
            fig.add_vrect(x0=iv[0], x1=iv[1], fillcolor="#cde2fb", opacity=.5, line_width=0, layer="below",
                          annotation_text=f"{prod} range", annotation_position="top left", annotation_yshift=22)
            lo_x, hi_x = min(lo_x, iv[0]), max(hi_x, iv[1])
        pad = (hi_x - lo_x) * .1 or hi_x * .05
        fig.update_xaxes(tickprefix="$", range=[lo_x - pad, hi_x + pad * 3.5])
        fig.update_layout(height=46 * len(p2) + 90, margin=dict(t=30, b=24))
        chart(fig, width="stretch")
        st.caption("Percentages are relative to the selected model's estimate.")
    st.subheader("Test sales (2024–25)")
    if benchmark_error and benchmark.empty:
        st.info(benchmark_error)
    elif benchmark_error:
        st.caption("The earlier benchmark rows are saved test results. Live comparison uses the installed models.")
    if benchmark_models:
        st.caption(f"{run_caption('benchmark', benchmark_run)}. The benchmark valuation model was "
                   "selected by January–June 2023 validation MAE.")
    if compact is not None:
        st.caption(f"{run_caption('compact', compact['run'])}. Training sample sizes can differ by run.")
    tables = [benchmark.assign(run="Earlier benchmark"), compact_comparison.assign(run="Earlier compact study")]
    if hybrid_run is not None:
        served_label = "Selected hybrid"
        if not frozen_test.empty:
            tables.append(frozen_test.rename(columns={"period": "split", "features": "n_features"}).assign(
                model=prod, run="Selected hybrid, frozen history (primary)"))
            served_label = f"Selected hybrid, rolling {lag}-day scenario"
        tables.append(selection.rename(columns={"period": "split", "features": "n_features"}).assign(
            model=prod, run=served_label))
    t = pd.concat(tables, ignore_index=True)
    cols = ["model", "run", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "fit_rows", "n_features", "log_RMSE",
            "bottom10_MedAPE", "top5_MedAPE", "top1_MedAPE", "fit_s", "median_ratio", "COD", "PRD", "PRB"]
    if not t.empty:
        t = t.loc[t.split == "test", [col for col in cols if col in t]].sort_values("MAE")
        st.dataframe(t.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R2": "{:.3f}", "MedAPE": "{:.1%}",
                                     "within_10pct": "{:.1%}", "log_RMSE": "{:.3f}", "bottom10_MedAPE": "{:.1%}",
                                     "top5_MedAPE": "{:.1%}", "top1_MedAPE": "{:.1%}", "fit_s": "{:.2f}s",
                                     "median_ratio": "{:.3f}", "COD": "{:.2f}%", "PRD": "{:.3f}", "PRB": "{:.3f}",
                                     "fit_rows": "{:,.0f}", "n_features": "{:,.0f}"}, na_rep="—"),
                     hide_index=True, width="stretch", column_config={
                         "model": "Model", "run": "Run", "R2": "R²", "within_10pct": "Within 10%",
                         "fit_rows": "Fit sales", "n_features": "Inputs", "log_RMSE": "Log RMSE",
                         "bottom10_MedAPE": "Cheapest 10% MedAPE", "top5_MedAPE": "Top 5% MedAPE",
                         "top1_MedAPE": "Top 1% MedAPE", "fit_s": "Fit time", "median_ratio": "Median ratio",
                     })
        if not frozen_test.empty:
            st.caption("Compare the benchmark with the frozen-history hybrid row: both use sale history only to "
                       "June 2023. The hybrid also fits more sales. Earlier project versions had already examined 2024–25.")
    v2 = ARTIFACTS / "valuation-v2"
    if (v2 / "evaluation.csv").is_file() and (v2 / "predictions.parquet").is_file():
        st.subheader("Assessment-enriched model (v2), past sales only")
        st.caption("Adds official assessments, permits and violations matched to each parcel. It is scored on past "
                   "sales and does not drive the live estimate above. Earlier project versions had already examined "
                   "2024–25. Frozen history stops at June 2023 and is the primary result. Rolling history is a scenario "
                   "that assumes sales become visible after 90 days, which is likely optimistic.")
        scores = pd.read_csv(v2 / "evaluation.csv").query("period != 'calibration'")
        scores = scores[["history", "period", "n", "MAE", "RMSE", "R2", "MedAPE", "within_10pct", "coverage"]]
        st.dataframe(scores.style.format({"n": "{:,.0f}", "MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R2": "{:.3f}",
                                          "MedAPE": "{:.1%}", "within_10pct": "{:.1%}", "coverage": "{:.1%}"}),
                     hide_index=True, width="stretch")
        wanted = re.sub(r"[\s-]", "", st.text_input("Look up a 2023–26 sale by parcel PIN", max_chars=24,
                                                    key="v2_pin"))
        if wanted:
            found = pd.read_parquet(v2 / "predictions.parquet", filters=[("pin", "==", wanted)])
            if found.empty:
                st.info("No scored sale has this 14-digit PIN.")
            else:
                st.dataframe(found[["sale_date", "history", "sale_price", "prediction", "lower", "upper"]]
                             .sort_values(["sale_date", "history"])
                             .style.format({"sale_date": "{:%b %d, %Y}", "sale_price": "${:,.0f}",
                                            "prediction": "${:,.0f}", "lower": "${:,.0f}", "upper": "${:,.0f}"}),
                             hide_index=True, width="stretch")
    eff = METRICS / "efficiency.csv"
    if not benchmark.empty and eff.exists():
        e = pd.read_csv(eff)
        fig = px.scatter(e, x="fit_s", y="test_MAE", size="size_mb", text="model", log_x=True,
                         title="Benchmark accuracy vs training time (bubble size shows model size)",
                         labels={"fit_s": "Training time (seconds)", "test_MAE": "Test MAE (USD)"})
        fig.update_traces(hovertemplate="%{text}<br>MAE $%{y:,.0f}<br>Training time %{x:,.3~f}s"
                                        "<br>Model size %{marker.size:,.3~f} MB<extra></extra>")
        fig.update_yaxes(tickprefix="$")
        chart(fig, width="stretch")

if page == "Explanation":
    explain_name = compact_interval["model"] if compact is not None else (
        benchmark_interval["model"] if benchmark_interval is not None else None)
    if hybrid_run is not None:
        st.subheader(f"How {prod} reached this estimate")
        explanation = None
        if input_error:
            st.info("Correct the property details to see an explanation.")
        elif hybrid_model["members"]:
            try:
                explanation = hybrid.explain_matrix(hybrid_model, hybrid_inputs)
            except (ValueError, KeyError, ImportError) as exc:
                st.info(f"A local explanation is unavailable for {prod}. {exc}")
        else:
            st.info(f"{prod} is a history rule without fitted inputs to explain.")
        if explanation is not None:
            base, contributions, blend, served = explanation
            top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
            shown, rest = top.iloc[:12], top.iloc[12:]
            steps = [(input_label(name), value) for name, value in shown.items()]
            steps.append((f"Other {len(rest)} inputs", float(rest.sum())))
            if abs(blend) >= 5e-4:
                steps.append(("Averaging the three models", blend))
            fig = go.Figure(go.Waterfall(
                orientation="h", measure=["absolute"] + ["relative"] * len(steps) + ["total"],
                y=["Typical fitted price"] + [label for label, _ in steps] + ["This estimate"],
                x=[base] + [value for _, value in steps] + [served],
                text=[f"${np.exp(base):,.0f}"] + [f"{np.expm1(value):+.1%}" for _, value in steps]
                     + [f"${np.exp(served):,.0f}"],
                textposition="outside", connector={"line": {"color": "#c9ced6"}},
                increasing={"marker": {"color": "#2a78d6"}}, decreasing={"marker": {"color": "#d65a4a"}},
                totals={"marker": {"color": "#4b5563"}}))
            low, high = min(base, served) - .6, max(base, served) + .6
            ticks = [v for v in (5e4, 1e5, 2e5, 3e5, 5e5, 7.5e5, 1e6, 1.5e6, 2e6, 3e6) if low <= np.log(v) <= high]
            fig.update_layout(height=520, margin={"l": 10, "r": 30, "t": 10, "b": 10}, showlegend=False,
                              yaxis={"autorange": "reversed"},
                              xaxis={"range": [low, high], "tickvals": np.log(ticks).tolist(),
                                     "ticktext": [f"${v / 1000:,.0f}k" for v in ticks], "title": "Price (log scale)"})
            chart(fig, width="stretch")
            st.caption("Each bar is one input's average SHAP contribution across the CatBoost, LightGBM and XGBoost "
                       "members, shown as the percentage change it makes to the price. Inputs built into several "
                       "encoded columns are summed. Correlated inputs can share credit, so read the bars as model "
                       "behaviour rather than causes.")
        st.caption(lag_caption)
        if explain_name:
            st.subheader(f"Earlier model explanation · {explain_name}")
            st.caption("This SHAP chart describes the earlier model's estimate for these property details.")
    else:
        st.subheader(f"How {prod} reached this estimate")
    if input_error:
        if hybrid_run is None:
            st.info("Correct the property details to see an explanation.")
    elif explain_name:
        artifact = compact if compact is not None else benchmark_models[explain_name]
        explained_prediction = preds.set_index("model").loc[explain_name, "pred_log"]
        try:
            import matplotlib.pyplot as plt
            import shap

            pipe = artifact["pipeline"]
            pre, mdl = pipe.named_steps["pre"], pipe.named_steps["model"]
            Z = pd.DataFrame(pre.transform(X[artifact["features"]]), columns=pre.get_feature_names_out())
            explainer = tree_explainer(explain_name, mdl)
            contributions = explainer.shap_values(Z, check_additivity=False)[0]
            base = np.asarray(explainer.expected_value).item() + np.log(artifact["smear"])
            if not np.isclose(base + contributions.sum(), explained_prediction):
                raise ValueError("SHAP contributions do not match the served log price.")
            e = shap.Explanation(values=contributions, base_values=base, data=Z.iloc[0].values,
                                 feature_names=[name.split("__", 1)[-1].replace("_", " ") for name in Z.columns])
            fig = plt.figure()
            try:
                shap.plots.waterfall(e, max_display=12, show=False)
                st.pyplot(fig, width="stretch")
            finally:
                plt.close(fig)
            st.caption("SHAP shows how each input moves the fitted baseline toward this estimate in log-price units. "
                       "Correlated features can share contributions. The bars describe model behaviour.")
        except Exception:
            st.info(f"A local SHAP chart is unavailable for {explain_name}. See Analyses for generated explainability figures.")
    imp = METRICS / "F_permutation_importance.csv"
    if imp.exists() and explain_name:
        d = pd.read_csv(imp).query("model == @explain_name").nlargest(15, "importance").sort_values("importance")
        if not d.empty:
            chart(px.bar(d, x="importance", y="feature", color="group", orientation="h",
                                   title=f"{explain_name} permutation importance (test data)"), width="stretch")

if page == "Comparable sales":
    min_days = lag if hybrid_run is not None else 30
    comp = predict.comparables(nbhd, ts, bldg, min_days=min_days) if vdate else pd.DataFrame()
    st.subheader(f"Earlier sales in neighbourhood {nbhd}")
    if hybrid_run is not None:
        st.caption(f"Sales are shown only once they would be known under the model's {lag}-day availability lag.")
    if not comp.empty:
        ranking = "Ranked by the closest building area, then by most recent sale." if pd.notna(bldg) else (
            "Ranked by most recent sale because the subject's building area is blank.")
        st.caption(f"{len(comp)} sales from {min_days + 1}–730 days before valuation. {ranking} "
                   "Coordinates are rounded to about 100 m.")
        mapped = comp.dropna(subset=["lat", "lon"])
        if not mapped.empty:
            fig = px.scatter_map(mapped, lat="lat", lon="lon", color="sale_price",
                                 hover_data={"sale_date": "|%b %d, %Y", "sale_price": ":$,.0f",
                                             "char_bldg_sf": ":,.0f", "lat": False, "lon": False},
                                 labels={"sale_price": "Sale price (USD)", "sale_date": "Sale date",
                                         "char_bldg_sf": "Building area (sqft)"},
                                 center=map_center(mapped), zoom=13, height=460, color_continuous_scale="Viridis")
            fig.update_layout(map_style=MAP_STYLE, margin=dict(t=8, b=8, l=0, r=0))
            chart(fig, width="stretch")
        else:
            st.info("These sales lack map coordinates. Their details are listed below.")
        st.dataframe(comp[["sale_date", "sale_price", "char_bldg_sf", "char_yrblt", "char_beds", "baths_total", "class"]]
                     .round({"sale_price": 0}),
                     hide_index=True, width="stretch", column_config={
                         "sale_date": st.column_config.DateColumn("Sale date", format="MMM D, YYYY"),
                         "sale_price": st.column_config.NumberColumn("Sale price (USD)", format="localized"),
                         "char_bldg_sf": st.column_config.NumberColumn("Building area (sqft)", format="localized"),
                         "char_yrblt": "Year built", "char_beds": "Bedrooms", "baths_total": "Bathrooms",
                         "class": "Property class",
                     })
        st.write(f"Median comparable price **${comp.sale_price.median():,.0f}**")
        known_area = comp.loc[comp.char_bldg_sf.gt(0)]
        if not known_area.empty:
            st.caption(f"Median comparable price per sqft was "
                       f"${(known_area.sale_price / known_area.char_bldg_sf).median():,.0f} "
                       f"across {len(known_area)} sales with building area.")
    elif vdate:
        st.info(f"No screened sales were recorded in this neighbourhood {min_days + 1}–730 days before the selected date. "
                "Try another valuation date or neighbourhood.")
    else:
        st.info("Choose a valuation date to see earlier sales.")

if page == "Price gaps":
    st.subheader("Observed sale prices outside the model range")
    history_note = f" · rolling history ({lag}-day scenario)" if not frozen_test.empty else ""
    st.caption(f"{prod} · {run} · 2024–25 test sales{history_note}. A flag marks a sale outside the nominal {level} range. "
               "Review the property record, transaction terms and local sales to investigate a gap.")
    if hybrid_run is not None:
        f = (sales.loc[sales.period.eq("test")].drop(columns="period")
             .rename(columns={"sale_price": "actual_usd", "prediction": "pred_usd"}))
        f["gap_pct"] = f.actual_usd / f.pred_usd - 1
    else:
        f = pd.read_parquet(flag_path) if flag_path.is_file() else None
    if f is None:
        st.info("Price-gap results are unavailable for this run.")
    elif f.empty:
        st.info("No test sales are available in the flag explorer.")
    else:
        c1, c2 = st.columns(2)
        options = sorted(f.flag.unique())
        defaults = [flag for flag in options if flag in ("sold above model value", "sold below model value")]
        which = c1.multiselect("Flag", options, default=defaults or options)
        tw_sel = c2.multiselect("Township", sorted(f.township_code.dropna().unique()),
                               format_func=lambda code: town_names.get(code, str(code)))
        g = f[f.flag.isin(which)]
        if tw_sel:
            g = g[g.township_code.isin(tw_sel)]
        st.write(f"{len(g):,} sales ({len(g) / len(f):.1%} of test sales)")
        if g.empty:
            st.info("No test sales match these filters.")
        else:
            labels = {"gap_pct": "Sale price relative to estimate", "flag": "Range flag",
                      "actual_usd": "Sale price (USD)", "pred_usd": "Estimated price (USD)"}
            fig = px.histogram(g, x="gap_pct", color="flag", nbins=100, labels=labels, color_discrete_map=FLAG_COLOURS)
            fig.update_xaxes(tickformat=".0%", hoverformat=".0%")
            fig.update_yaxes(title="Sales")
            fig.update_traces(hovertemplate="%{fullData.name}<br>Gap %{x}<br>%{y:,} sales<extra></extra>")
            chart(fig, width="stretch")
            st.caption("A 50% gap means the sale price was 50% above the model estimate.")
            gg = g.dropna(subset=["lat", "lon"]).round({"lat": 3, "lon": 3})
            if len(gg):
                gg = gg.sample(min(5000, len(gg)), random_state=0)
                fig = px.scatter_map(gg, lat="lat", lon="lon", color="flag", labels=labels,
                                     color_discrete_map=FLAG_COLOURS,
                                     hover_data={"actual_usd": ":$,.0f", "pred_usd": ":$,.0f", "gap_pct": ":.1%",
                                                 "lat": False, "lon": False},
                                     center=map_center(gg), zoom=9, height=460)
                fig.update_layout(map_style=MAP_STYLE, margin=dict(t=8, b=8, l=0, r=0))
                chart(fig, width="stretch")
                st.caption(f"Map shows {len(gg):,} sampled sales with rounded coordinates.")
            st.caption("Sales below are ordered by the largest absolute percentage gaps.")
            display = g.sort_values("gap_pct", key=abs, ascending=False).head(500)
            st.dataframe(display.drop(columns=["sale_id", "lat", "lon"]).round({"pred_usd": 0, "lower": 0, "upper": 0}),
                         hide_index=True, width="stretch",
                         column_config={
                             "sale_date": st.column_config.DateColumn("Sale date", format="MMM D, YYYY"),
                             "actual_usd": st.column_config.NumberColumn("Sale price (USD)", format="localized"),
                             "pred_usd": st.column_config.NumberColumn("Estimated price (USD)", format="localized"),
                             "lower": st.column_config.NumberColumn("Range low (USD)", format="localized"),
                             "upper": st.column_config.NumberColumn("Range high (USD)", format="localized"),
                             "gap_pct": st.column_config.NumberColumn("Price gap", format="percent"),
                             "flag": "Range flag", "township_code": "Township code", "nbhd": "Neighbourhood",
                             "class": "Class", "char_bldg_sf": "Building area (sqft)", "age_at_sale": "Age at sale",
                             "flag_distressed": "Distress indicator",
                         })

if page == "Analyses":
    groups = {"EDA": "eda_", "Ablation": "A_", "Error analysis": "E_",
              "Explainability": "F_", "Intervals & flags": "P_", "Benchmark": "B_"}
    sel = st.radio("Section", list(groups), horizontal=True)
    figures = sorted(FIGS.glob(f"{groups[sel]}*.png"))
    if not figures:
        st.info("This analysis has no generated figures in the current workspace.")
    if (compact is not None or hybrid_run is not None) and sel in {"Intervals & flags", "Benchmark", "Explainability"}:
        st.caption("Figures without v2 in the name come from the earlier benchmark. See Price gaps and Methodology "
                   "for the serving run.")
    if sel == "Error analysis":
        st.caption("Figures without v2 in the name come from the archived benchmark. Their Blend_rolling series is "
                   "an earlier fit of the blend. The table below gives the final served blend on the same 2024–25 "
                   "test sales.")
        served = read_table(METRICS / "served_segment_errors.csv")
        if not served.empty:
            segments = served.loc[served.by.eq("price_segment")].pivot(index=["segment", "n"], columns="history",
                                                                     values="MedAPE").reset_index()
            st.dataframe(segments, hide_index=True, width="stretch",
                         column_config={"segment": "Price segment",
                                        "n": st.column_config.NumberColumn("Sales", format="localized"),
                                        "frozen": st.column_config.NumberColumn("MdAPE, frozen history",
                                                                                format="percent"),
                                        "rolling": st.column_config.NumberColumn("MdAPE, rolling history",
                                                                                 format="percent")})
    for fp in figures:
        st.image(str(fp), caption=fp.stem.split("_", 1)[-1].replace("_", " "), width="stretch")

if page == "Methodology":
    md = ROOT / "app" / "methodology.md"
    st.markdown(md.read_text(encoding="utf-8") if md.exists() else "See docs/decisions.md")
    report = ROOT / "reports" / "Real_Estate_Valuation_Final_Report.pdf"
    if report.is_file():
        st.download_button("Download final project report", report.read_bytes(),
                           file_name=report.name, mime="application/pdf")
    st.subheader("Measured interval coverage")
    st.caption(f"{prod} · {run} · nominal {level} target")
    if hybrid_run is not None:
        st.caption(lag_caption)
    if coverage.empty:
        st.info("Empirical interval coverage is unavailable for this run.")
    else:
        groups = {"overall": "Overall", "predicted_price_bucket": "Predicted price group", "township_code": "Township",
                  "sale_year": "Sale year", "property_type": "Property type"}
        breakdown = st.selectbox("Coverage breakdown", [key for key in groups if key in set(coverage.by)],
                                 format_func=groups.get)
        shown = coverage.loc[coverage.by.eq(breakdown)].drop(columns="by").round({"median_width_usd": 0})
        shown["split"] = shown["split"].replace({"test": "Test 2024–25", "drift_2026": "Drift 2026 (partial)",
                                                 "calibration": "Calibration 2023", "val": "Validation 2023"})
        if breakdown == "township_code":
            shown["group"] = shown["group"].map(lambda code: town_names.get(code, code))
        st.dataframe(shown, hide_index=True, width="stretch",
                     column_config={
                         "split": "Evaluation period", "group": "Group",
                         "n": st.column_config.NumberColumn("Sales", format="localized"),
                         "coverage": st.column_config.NumberColumn("Coverage", format="percent"),
                         "median_width_usd": st.column_config.NumberColumn("Median range width (USD)", format="localized"),
                         "median_relative_width": st.column_config.NumberColumn("Median relative width", format="percent"),
                         "upper_miss_rate": st.column_config.NumberColumn("Above range", format="percent"),
                         "lower_miss_rate": st.column_config.NumberColumn("Below range", format="percent"),
                     })
