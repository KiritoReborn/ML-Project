"""Build reports/7_Ralphh.pdf from the committed tables and figures.

    python -m src.analysis.final_report [--browser PATH]

Writes HTML and prints it to PDF with a Chromium browser (Edge or Chrome), so no PDF library is needed.
"""
import argparse
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from src.config import FIGS, METRICS, REPORTS

OUT = REPORTS / "7_Ralphh.pdf"  # submission format: <Problem ID>_<Team Name>.pdf
REPO = "https://github.com/KiritoReborn/ML-Project"
TEAM = [["Puchakayala Jaya Raghunandhan Reddy", "BT2024029"], ["Polareddy Harshavardhan Reddy", "BT2024064"],
        ["Potturu Pranav Sai", "BT2024099"], ["Bandi Haneesh Reddy", "BT2024126"]]
NAMES = {"Median": "County median", "NbhdMedian": "Neighbourhood median", "OLS_core": "OLS (core features)",
         "DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "GradientBoosting": "Gradient Boosting",
         "HistGradientBoosting": "Hist. Gradient Boosting", "Blend_rolling": "Final blend*",
         "CountyMedian": "County median", "Logistic": "Logistic regression",
         "LightGBM_no_local_history": "LightGBM, no price history", "Ridge_no_local_history": "Ridge, no price history"}
BROWSERS = ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "C:/Program Files/Google/Chrome/Application/chrome.exe", "msedge", "google-chrome", "chromium"]

CSS = """
@page { size: A4; margin: 17mm 16mm 18mm;
        @bottom-left { content: "AIT 511 / Topic 7 / Cook County residential sales"; font: 8pt Arial; color: #777; }
        @bottom-right { content: counter(page) " / " counter(pages); font: 8pt Arial; color: #777; } }
body { font: 10pt/1.45 "Segoe UI", Arial, sans-serif; color: #1f1f1d; margin: 0; }
h1 { font-size: 21pt; margin: 0 0 2mm; } h2 { font-size: 14.5pt; border-bottom: 2px solid #2a78d6;
     padding-bottom: 1mm; margin: 7mm 0 3mm; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 5mm 0 2mm; break-after: avoid; }
p { margin: 0 0 2.5mm; } ul { margin: 0 0 3mm; padding-left: 5mm; }
table { border-collapse: collapse; width: 100%; margin: 1mm 0 4mm; font-size: 8.6pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #ddd; padding: 1.1mm 1.6mm; text-align: right; vertical-align: top; }
th { background: #f1f5fb; } th:first-child, td:first-child { text-align: left; }
table.text th, table.text td { text-align: left; }
figure { margin: 2mm 0 4mm; break-inside: avoid; text-align: center; }
img { max-width: 100%; max-height: 72mm; } img.tall { max-height: 110mm; }
.row { display: flex; gap: 4mm; align-items: center; break-inside: avoid; }
.row > figure, .row > .side { flex: 1; min-width: 0; } .row img { max-height: 62mm; }
.keep { break-inside: avoid; } .row.ui img { max-height: 100mm; }
figcaption, .note { font-size: 8.5pt; color: #555; }
.cover { margin-bottom: 4mm; } a { color: #2a78d6; text-decoration: none; } .tag { color: #2a78d6; font-size: 9pt; letter-spacing: .08em; }
.key { background: #f1f5fb; border-left: 3px solid #2a78d6; padding: 2.5mm 3mm; margin: 3mm 0 4mm; }
"""


def read(name):
    return pd.read_csv(METRICS / name)


def money(value):
    return f"${value:,.0f}"


def signed(value):
    return f"{'+' if value >= 0 else '−'}${abs(value):,.0f}"


def pct(value, digits=2):
    return f"{value:.{digits}%}"


def table(header, rows, text=False):
    cells = lambda row, tag: "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row)
    body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows)
    return f"<table{' class=text' if text else ''}><tr>{cells(header, 'th')}</tr>{body}</table>"


def figure(name, caption, tall=False):
    path = FIGS / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return (f"<figure><img{' class=tall' if tall else ''} src='{path.resolve().as_uri()}'>"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def label(name):
    return NAMES.get(name, name)


def build():
    served = read("served_blend_evaluation.csv").set_index(["period", "history"])
    frozen, rolling = served.loc[("test", "fixed_June_2023")], served.loc[("test", "rolling")]
    drift_frozen, drift_rolling = served.loc[("drift_2026", "fixed_June_2023")], served.loc[("drift_2026", "rolling")]
    bench = read("benchmark_test.csv").query("split == 'test'").sort_values("MAE")
    best = bench.iloc[0]
    nbhd = bench.set_index("model").loc["NbhdMedian"]
    v2 = read("v2_evaluation.csv").set_index(["period", "history"])
    v2f = v2.loc[("test", "frozen")]
    part = []
    add = part.append

    # 1. summary
    add("<div class=cover><div class=tag>FINAL PROJECT REPORT · NOVEMBER 2026</div>"
        "<h1>Predicting residential sale prices</h1>"
        "<div>PID 7: Real Estate Price Prediction · Cook County, Illinois · AIT 511 Machine Learning</div>"
        f"<div>Team Ralphh · Code: <a href='{REPO}'>{REPO}</a></div></div>")
    add(table(["Team member", "Roll number"], TEAM, text=True))
    add("<h2>1. Summary</h2><p>We estimate the nominal USD sale price of a single-family or small multi-family home "
        "at the time of sale, and flag recorded prices that fall outside the model's price range. The final model "
        "averages the dollar estimates of tuned CatBoost, LightGBM and tuned XGBoost on 102 inputs, fitted on "
        "396,105 sales to June 2023.</p>")
    add(f"<div class=key><b>Primary result:</b> {money(frozen.MAE)} mean absolute error and {pct(frozen.MedAPE)} "
        f"median absolute percentage error (MdAPE) on {int(frozen.n):,} sales from 2024–25, with sale history "
        f"frozen at June 2023. The best matched benchmark model, {label(best.model)}, scores {money(best.MAE)}; "
        f"the neighbourhood-median baseline {money(nbhd.MAE)}. With history updated 90 days after each sale "
        f"(the app's scenario) the blend scores {money(rolling.MAE)}.</div>")
    add(table(["Marking component", "Where"], [
        ["EDA and preprocessing", "Section 2"],
        ["Benchmark: Decision Tree, Random Forest, all six boosting types, PCA", "Section 3"],
        ["Selected analyses: B visualisation, C efficiency, E error analysis", "Sections 4–6"],
        ["Supporting analyses: A ablation, F explainability; D robustness (walk-forward, held-out townships)",
         "Sections 3 and 7"],
        ["User interface integrated with the saved models", "Section 9"]], text=True))
    add("<p class=note>The blend fits 396,105 sales and the benchmark 119,110, so they are not a like-for-like "
        "comparison. Earlier versions of this project had already reported on 2024–25, so it is not a fresh "
        "holdout.</p>")

    # 2. data, EDA and preprocessing
    add("<h2>2. Data, EDA and preprocessing</h2><p><b>Setting:</b> hedonic valuation at the moment of sale. "
        "<b>Target:</b> log sale price (skewness 8.06 raw, −0.48 after the log); dollar estimates use Duan's "
        "smearing factor from fitting residuals. <b>Data:</b> 505,335 sales from January 2015 to 14 September 2026 "
        "across 38 townships, 848 assessor neighbourhoods and 14 property classes, with 137 benchmark inputs; 2014 "
        "sales only warm up the price history. Condominiums are excluded (their characteristics come from a "
        "different, sparser table).</p>")
    add(table(["Source (publisher)", "Role", "Alignment"], [
        ["Parcel sales (Cook County Assessor)", "Target, dates, validity flags", "Parcel ID and sale date"],
        ["Residential characteristics (Assessor)", "Size, rooms, age, class, condition", "Parcel ID and tax year"],
        ["Parcel universe and proximity (Assessor)", "Coordinates, areas, flood, noise, distances",
         "Parcel ID and tax or layer year"],
        ["FRED macro series (benchmark only)", "Rates, unemployment, price indices", "Sale month with series lags"]],
        text=True))
    add("<div class=row>" + figure("eda_target_distribution.png", "Sale price before and after the log transform.")
        + figure("eda_seasonality_trend.png", "Monthly volume and prices.") + "</div>")
    add("<ul><li>Median price $280,000, mean $369,360. The nominal median rose 78% from 2015, close to Case-Shiller "
        "Chicago (+71%). Location dominates: Moran's I of neighbourhood median log price is 0.80 and township "
        "medians range from $112,000 to $1,328,500.</li>"
        "<li><b>Cleaning:</b> sales under $10,000, non-warranty deeds, multi-parcel and land-only sales and duplicate "
        "recordings are removed; implausible areas, room counts and coordinates are set to missing. Extreme and "
        "distressed sales are flagged and kept. 1.5-IQR caps on building and land area raised MAE on both "
        "development folds ($76,055 to $76,327; $76,973 to $77,232) and were rejected.</li>"
        "<li><b>Features:</b> building, location, amenity distances, calendar, prior-sales market statistics and "
        "the parcel's previous sale. Bathroom measures have VIF above 15; Ridge shrinks across substitutes.</li>"
        "<li><b>Encoding:</b> one-hot for low-cardinality categories, frequency encoding for areas, scaling inside "
        "the pipeline, all fitted on training rows only.</li></ul>")
    imp = read("imputation_comparison.csv")
    add("<p><b>Missing values</b> follow year and layer coverage (flood factor 37%, previous sale 74% missing), so "
        "indicators are added. Median imputation matches the iterative imputer and native missing handling on "
        "January–June 2023 at a fraction of the cost, so it is the common pipeline:</p>")
    add(table(["Imputation", "Model", "MAE", "MdAPE"],
              [[r.imputer, r.model, money(r.MAE), pct(r.MedAPE)] for r in imp.itertuples()]))
    add(table(["Period", "Sales", "Role"], [
        ["2015–2022", "376,995", "Fitting (stratified sample of 100,000 for the benchmark)"],
        ["Jan–Jun 2023", "19,110", "Model selection, then added to the final fit"],
        ["Jul–Dec 2023", "19,078", "Price-range calibration"],
        ["2024–2025", "73,756", "Test"], ["2026 to 14 Sep", "16,396", "Drift check"]]))
    add("<p><b>Leakage controls.</b> Sale price and anything derived from it, assessed values, mortgage, transfer "
        "tax, names and document IDs are excluded; deed type is used only for filtering and error analysis. "
        "Building and location records use the tax year at or before the sale. Neighbourhood price statistics and "
        "the previous sale use earlier sales only, never the property's own, with history frozen at December 2022 "
        "for tuning and June 2023 for testing. Macro series are lagged but use latest revisions. All preprocessing "
        "is fitted on training rows inside the pipeline.</p>")

    # 3. benchmark
    add("<div class=keep><h2>3. Model benchmarking</h2><p>All 13 models use the same 119,110 fitting sales and "
        "73,756 test sales; the three baselines use fewer inputs by design.</p>" + table(["Model", "MAE", "RMSE", "R²", "MdAPE", "Log RMSE"],
              [[label(r.model), money(r.MAE), money(r.RMSE), f"{r.R2:.3f}", pct(r.MedAPE), f"{r.log_RMSE:.3f}"]
               for r in bench.itertuples()]) + "</div>")
    add(f"<p>{label(best.model)} has the lowest dollar MAE, {1 - best.MAE / nbhd.MAE:.0%} below the "
        "neighbourhood-median baseline. All six boosting types are included; the modern boosters are close to one "
        "another and well ahead of AdaBoost. Random Forest improves on the single Decision Tree. OLS on a few core "
        "features does worse than the neighbourhood median, so local market history and nonlinearity matter. "
        "Dollar R² rewards fit on the luxury tail, so it ranks models differently from MAE.</p>")
    pca = read("pca_comparison.csv")
    wide = pca.pivot_table(index="model", columns="pca", values="MAE", sort=False)
    add("<h3>Principal component analysis</h3><p>PCA, fitted on training rows, needs 77 of 257 encoded columns for "
        "95% of variance. Same estimators, January–June 2023:</p>")
    add(table(["Model", "MAE, all 257 columns", "MAE, 77 components", "Change"],
              [[label(m), money(r["none"]), money(r["PCA(95%)"]), f"{r['PCA(95%)'] / r['none'] - 1:+.1%}"]
               for m, r in wide.iterrows()]))
    add("<p>PCA raises error for every estimator: it keeps high-variance directions, which are not always the "
        "price-relevant ones, and its rotated axes make tree splits less efficient.</p>")
    cls = read("classification_benchmark.csv")
    cls = cls.pivot_table(index="model", columns="approach", values=["F1", "PR_AUC"])
    keep = ["Logistic", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "HistGradientBoosting",
            "NbhdMedian"]
    cls = cls.reindex(keep)
    fmt = lambda v: "—" if pd.isna(v) else f"{v:.3f}"
    add("<h3>Price-band classification</h3><p>Secondary task: is a sale at or above $412,500, the 75th percentile "
        "of the fitting rows? 39.4% of test sales are, because prices rose.</p>")
    add(table(["Model", "F1, from regression", "PR-AUC, from regression", "F1, direct", "PR-AUC, direct"],
              [[label(m), fmt(r[("F1", "derived_from_regression")]), fmt(r[("PR_AUC", "derived_from_regression")]),
                fmt(r[("F1", "direct_classifier")]), fmt(r[("PR_AUC", "direct_classifier")])]
               for m, r in cls.iterrows()]))
    add("<p>Thresholding a good regression prediction matches the direct classifiers on F1; direct LightGBM and "
        "XGBoost rank slightly better on PR-AUC.</p>")
    walk = read("walkforward.csv").pivot_table(index="model", columns="test_year", values="MAE")
    spatial = read("spatial_cv.csv").groupby("model")[["MAE", "MedAPE", "R2"]].mean().sort_values("MAE")
    add("<h3>Stability across years and places</h3>")
    add(table(["Walk-forward MAE"] + [str(y) for y in walk.columns],
              [[label(m)] + [money(v) for v in r] for m, r in walk.iterrows()]))
    add(table(["Held-out townships (mean of 5 folds)", "MAE", "MdAPE", "R²"],
              [[label(m), money(r.MAE), pct(r.MedAPE), f"{r.R2:.3f}"] for m, r in spatial.iterrows()]))
    add("<p>Error grows in later, more expensive years. Unseen townships are much harder, and there the "
        "price-history inputs do not help LightGBM's MAE, so results apply mainly to known neighbourhoods.</p>")

    # 4. analysis B
    add("<h2>4. Analysis B: data and prediction visualisation</h2>")
    add("<div class=row>" + figure("eda_price_map.png", "Median sale price by location.")
        + figure("eda_price_vs_distance.png", "Price against distance from downtown.") + "</div>")
    add(figure("B_high_value_actual_vs_pred.png", "Highest-priced 5% of test sales, archived model comparison. "
               "The Blend_rolling panel is an earlier fit; Section 6 evaluates the final model.", True))
    add("<p>Prices cluster strongly by township and fall unevenly with distance from downtown, with the expensive "
        "northern suburbs breaking a simple distance pattern. At the top end, points below the diagonal are "
        "under-predicted luxury homes: sparse comparable sales and unrecorded finishes limit what the inputs can "
        "explain.</p>")

    # 5. analysis C
    eff = read("efficiency.csv").sort_values("test_MAE")
    add("<h2>5. Analysis C: model efficiency</h2>")
    add(table(["Model", "Fit time (s)", "Predict ms / 1,000", "Size (MB)", "Test MAE"],
              [[label(r.model), f"{r.fit_s:,.2f}", f"{r.predict_ms_per_1k:,.2f}", f"{r.size_mb:,.3f}",
                money(r.test_MAE)] for r in eff.itertuples()]))
    by = eff.set_index("model")
    lgbm, hist = by.loc["LightGBM"], by.loc["HistGradientBoosting"]
    add("<div class=row>" + figure("B_efficiency.png", "Accuracy against fitting time.") + "<div class=side><p>"
        f"LightGBM gives the best trade-off: {money(lgbm.test_MAE - hist.test_MAE)} behind the best MAE while "
        f"fitting in {lgbm.fit_s:.0f} s against {hist.fit_s:.0f} s for Histogram Gradient Boosting. XGBoost and "
        "CatBoost fit five to six times faster than the leader for about $1,200 to $1,800 more error. Random Forest "
        "is by far the largest model, and Gradient Boosting and AdaBoost are slow without being more accurate. "
        "Times come from the benchmark machine and include preprocessing.</p></div></div>")

    # 6. analysis E
    seg = read("E_segment_medape.csv")
    cols = ["NbhdMedian", "Ridge", "RandomForest", "HistGradientBoosting", "LightGBM"]
    current = read("served_segment_errors.csv")
    rows = []
    for by_name, title in [("price_segment", "Price"), ("sale_type", "Sale type"), ("property_type", "Property"),
                           ("age_band", "Age (years)"), ("sale_year", "Year")]:
        sub = seg.loc[seg.by.eq(by_name) & seg.n.ge(100)].dropna(subset=["segment"]).copy()
        blend = current.loc[current.by.eq(by_name)].pivot(index=["segment", "n"], columns="history", values="MedAPE")
        if by_name == "sale_year":
            sub["segment"] = sub.segment.astype(float).astype(int).astype(str)
        sub = sub.join(blend, on=["segment", "n"], validate="one_to_one")
        if sub[["frozen", "rolling"]].isna().any().any():
            raise ValueError(f"Unmatched benchmark and served cohorts for {by_name}")
        short = lambda s: s.replace("distress proxy (judicial/sheriff/special warranty)", "distress proxy")
        rows += [[f"{title}: {short(str(r['segment']))}"] + [pct(r[c], 1) for c in cols + ["frozen", "rolling"]]
                 + [f"{int(r['n']):,}"] for _, r in sub.iterrows()]
    add("<div class=keep><h2>6. Analysis E: error analysis</h2><p>MdAPE on 2024–25 test sales by segment. The blend columns use the "
        "final fitted model on the same sales.</p>"
        + table(["Segment"] + [label(c) for c in cols] + ["Blend frozen", "Blend rolling", "Sales"], rows) + "</div>")
    low = current.query("by == 'price_segment' and segment == 'bottom 5%'").set_index("history")
    pins = current.query("by == 'seen_pin' and history == 'rolling'").set_index("segment")
    pins.index = pins.index.astype(str)
    add("<div class=row>" + figure("E_township_error_map.png", "Where errors concentrate.") + "<div class=side><p>"
        f"The cheapest 5% have {pct(low.loc['frozen', 'MedAPE'])} MdAPE with frozen history and "
        f"{pct(low.loc['rolling', 'MedAPE'])} with rolling history; the rolling estimate exceeds the recorded price "
        f"in {pct(low.loc['rolling', 'overpredicted'])} of them. A small recorded price magnifies percentage error, "
        "and deed terms and interior condition likely explain many gaps. Distressed sales, multi-family homes and "
        f"buildings over 90 years old are also harder. For the most expensive 1%, rolling MAE is "
        f"{money(rolling.top1_MAE)}. Parcels already seen in fitting score {pct(pins.loc['True', 'MedAPE'])} MdAPE "
        f"({int(pins.loc['True', 'n']):,} sales) against {pct(pins.loc['False', 'MedAPE'])} for unseen parcels "
        f"({int(pins.loc['False', 'n']):,}). Every fitted model has its highest errors in the same segments, so they come "
        "from the sales rather than from one learner.</p></div></div>")

    # 7. supporting analyses
    ab = read("ablation.csv")
    models = ["Ridge", "RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
    drop = ab[ab.model.isin(models) & ab.dropped_group.ne("(none - control)")].pivot_table(
        index="dropped_group", columns="model", values="delta_MAE").reindex(columns=models)
    drop = drop.sort_values("LightGBM", ascending=False)
    add("<div class=keep><h2>7. Supporting analyses: ablation and explainability</h2><p>Change in January–June "
        "2023 MAE when a feature group is removed (positive means the group helps):</p>"
        + table(["Removed group"] + [label(m) for m in models],
                [[g.replace("_", " ")] + [signed(v) for v in r] for g, r in drop.iterrows()]) + "</div>")
    add("<p>Building attributes and market history carry most of the signal. Location and macro groups look small "
        "because price history already encodes them. SHAP and permutation importance put neighbourhood price "
        "levels, building area and the previous sale first; tree-model partial dependence has the expected sign "
        "for size, bathrooms, age, distance and neighbourhood price, while Ridge shows two wrong signs (building "
        "area and distance to the lake), a multicollinearity effect. These describe model behaviour, not "
        "causes.</p>")

    # 8. final model and v2
    add("<h2>8. Final model</h2><p>Blends were chosen on pooled MAE for 2022 and January–June 2023: tuned CatBoost "
        "+ LightGBM + tuned XGBoost scored $70,498 against $71,697 for the earlier two-model pair. A "
        "native-categorical CatBoost variant and a low-price correction were tested later and rejected under "
        "preset rules.</p>")
    rows = [[name, money(r.MAE), pct(r.MedAPE), pct(r.within_10pct), pct(r.coverage), money(d.MAE), pct(d.coverage)]
            for name, r, d in [("Frozen at June 2023 (primary)", frozen, drift_frozen),
                               ("Rolling, 90-day delay (scenario)", rolling, drift_rolling)]]
    add(table(["History", "2024–25 MAE", "MdAPE", "Within 10%", "Range coverage", "2026 MAE", "2026 coverage"], rows))
    lag = read("sales_publication_lag.csv").set_index("sale_month").loc["2025-11":"2026-04"]
    weighted = lambda col: (lag[col] * lag.rows).sum() / lag.rows.sum()
    add("<p><b>Why frozen is primary.</b> The county publishes no availability date and says many sales appear "
        f"months after recording. For sales dated November 2025 to April 2026, {weighted('within_90d'):.0%} of "
        f"current portal rows were created within 90 days of the sale and {weighted('within_180d'):.0%} within 180 "
        "days, so the 90-day assumption is not verified.</p>")
    add("<p><b>Price range and gaps.</b> The nominal 90% range uses July–December 2023 log residuals by "
        "predicted-price bucket. The frozen replay reuses the rolling-calibrated range; calibrating it under frozen "
        "history gives 85.94%. Coverage falls as the market moves on. In the rolling replay 7,651 test sales "
        "(10.4%) fall outside the range: leads for investigation, not proof of mispricing.</p>")
    pair = read("v2_frozen_comparison.csv").set_index("period")
    roll = read("v2_rolling_comparison.csv").set_index("period")
    rows = []
    for period, name in [("test", "2024–25"), ("drift_2026", "2026")]:
        for history, source in [("frozen", pair), ("rolling", roll)]:
            r = source.loc[period]
            rows.append([f"{name}, {history}", money(r.hybrid_v1_MAE), money(r.v2_MAE), signed(r.delta_MAE),
                         f"{signed(r.ci_low)} to {signed(r.ci_high)}"])
    add("<h3>Extension: richer data and neural networks (v2)</h3><p>v2 adds assessed values from two years earlier, "
        "Chicago permits and violations, county permits and nearby-sale features, and blends six neural networks, "
        "three CatBoost and one LightGBM model, locked on development folds (MAE $70,498 to $65,704, rolling) "
        "before later sales were scored.</p>")
    add(table(["Later sales", "Final blend MAE", "v2 MAE", "Difference", "95% interval"], rows))
    add(f"<p><b>Not adopted:</b> with frozen history v2 is no better on 2024–25 ({money(v2f.MAE)} against "
        f"{money(frozen.MAE)}) and worse on 2026; it helps only in the rolling scenario, and it partly builds on the "
        "county's own valuation. Connecticut, New York City and Philadelphia sales were also screened; Cook County "
        "stayed the best dataset.</p>")

    # 9. UI
    add("<h2>9. User interface</h2><p>A Streamlit app loads the saved model bundle. A user picks a township, "
        "neighbourhood, class, date and building details and gets an estimate with a range, a form-adjusted "
        "estimate for basic inputs, model comparison, a SHAP explanation, comparable sales on a map, a price-gap "
        "explorer, the analysis gallery and the methodology.</p>")
    add("<div class='row ui'>" + figure("ui_valuation.jpg", "Valuation page.")
        + figure("ui_explanation.jpg", "Explanation page.") + "</div>")

    # 10. limitations, conclusion, reproduction
    add("<h2>10. Limitations and conclusion</h2><ul>"
        "<li>No interior condition, renovation or listing information; the cheapest and most expensive homes are "
        "poorly valued.</li>"
        "<li>Historical availability of sales, assessor records and map layers cannot be verified; this is a "
        "retrospective backtest, and 2024–25 had been examined by earlier project versions.</li>"
        "<li>Ranges under-cover as the market moves; refit and recalibrate before real use. Unseen townships are "
        "much harder.</li>"
        "<li>Several third-party layers (First Street flood factor, CMAP walkability, transit feeds) have "
        "unverified licences; raw data is not redistributed.</li></ul>")
    add("<p>Local price history and building attributes explain most of the predictable variation. Tuned gradient "
        "boosting beats the baselines by a wide margin, a three-model average improves further, and the remaining "
        "error sits mostly in unusual sales whose cause is not in public records.</p>")
    add(table(["Reproduce", "Command or location"], [
        ["Pipeline", "python -m src.pipeline --download"],
        ["Final blend", "python -m src.models.hybrid --out artifacts/hybrid-v1 --candidate Cat_LGBM_XGB_blend"],
        ["App · tests · this report", "streamlit run app/streamlit_app.py · pytest -q · "
         "python -m src.analysis.final_report"],
        ["Evidence", "reports/metrics, reports/figures, docs/leakage_audit.md, docs/data_sources.md, "
         "docs/valuation_v2.md"],
        ["Code", REPO]], text=True))
    link = lambda url, text: f"<a href='{url}'>{html.escape(text)}</a>"
    cook = ", ".join(link(f"https://datacatalog.cookcountyil.gov/d/{i}", f"{name} ({i})") for i, name in [
        ("wvhk-k5uv", "parcel sales"), ("x54s-btds", "residential characteristics"),
        ("nj4t-kc8j", "parcel universe"), ("ydue-e5u3", "parcel proximity"), ("uzyt-m557", "assessed values"),
        ("6yjf-dfxs", "permits")])
    chicago = ", ".join(link(f"https://data.cityofchicago.org/d/{i}", f"{name} ({i})") for i, name in [
        ("ydr8-5enu", "building permits"), ("22u3-xenr", "building violations")])
    fred = ", ".join(link(f"https://fred.stlouisfed.org/series/{s}", s) for s in [
        "MORTGAGE30US", "CHXRSA", "ATNHPIUS16984Q", "ILCOOK1URN", "FEDFUNDS"])
    add(f"<p class=note><b>Links.</b> Code: {link(REPO, REPO)}. Cook County Open Data: {cook}. City of Chicago: "
        f"{chicago}. FRED (Federal Reserve Bank of St. Louis): {fred}. "
        f"{link('https://www.openstreetmap.org/copyright', '© OpenStreetMap contributors')}. AIT 511 lecture "
        "material, IIIT Bangalore.</p>")
    return f"<!doctype html><meta charset=utf-8><style>{CSS}</style><body>{''.join(part)}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    args = parser.parse_args(argv)
    found = [b for b in ([args.browser] if args.browser else BROWSERS) if shutil.which(b) or Path(b).is_file()]
    if not found:
        parser.error("No Edge or Chrome found; pass --browser")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "report.html"
        page.write_text(build(), encoding="utf-8")
        printed = Path(folder) / "report.pdf"
        subprocess.run([found[0], "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(folder) / 'profile'}", "--allow-file-access-from-files",
                        f"--print-to-pdf={printed}", page.as_uri()], check=True, timeout=180,
                       capture_output=True)
        if not printed.is_file():
            raise RuntimeError("The browser did not write the PDF")
        shutil.copyfile(printed, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
