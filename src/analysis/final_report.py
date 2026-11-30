"""Build reports/Real_Estate_Valuation_Final_Report.pdf from the committed tables and figures.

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

OUT = REPORTS / "Real_Estate_Valuation_Final_Report.pdf"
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
img { max-width: 100%; max-height: 82mm; } img.tall { max-height: 130mm; }
figcaption, .note { font-size: 8.5pt; color: #555; }
.cover { margin-bottom: 4mm; } .tag { color: #2a78d6; font-size: 9pt; letter-spacing: .08em; }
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
    v2f, v2r = v2.loc[("test", "frozen")], v2.loc[("test", "rolling")]
    part = []
    add = part.append

    # 1. summary
    add("<div class=cover><div class=tag>FINAL PROJECT REPORT · NOVEMBER 2026</div>"
        "<h1>Predicting residential sale prices</h1>"
        "<div>Cook County, Illinois · AIT 511 Machine Learning · Topic 7</div></div>")
    add("<h2>1. Summary</h2><p>We estimate the nominal USD sale price of a single-family or small multi-family home "
        "at the time of sale, and flag recorded prices that fall outside the model's price range. The final model "
        "averages the dollar estimates of tuned CatBoost, LightGBM and tuned XGBoost on 102 inputs.</p>")
    add(f"<div class=key><b>Primary result:</b> {money(frozen.MAE)} mean absolute error and {pct(frozen.MedAPE)} "
        f"median absolute percentage error (MdAPE) on {int(frozen.n):,} sales from 2024–25, with sale history "
        "frozen at June 2023.</div>")
    row = lambda name, r: [name, money(r.MAE), money(r.RMSE), f"{r.R2:.3f}", pct(r.MedAPE)]
    add(table(["2024–25 test sales", "MAE", "RMSE", "R²", "MdAPE"], [
        row("Final blend, frozen history (primary)", frozen),
        row("Final blend, rolling history (90-day scenario)", rolling),
        row(f"Best matched benchmark: {label(best.model)}", best),
        row("Neighbourhood-median baseline", nbhd),
        row("v2 experiment, frozen history", v2f),
        row("v2 experiment, rolling history", v2r)]))
    add("<ul><li>The blend fits 396,105 sales; the matched benchmark fits 119,110, so the two are not a "
        "like-for-like model comparison.</li>"
        "<li>The rolling row lets history update as sales are assumed to become visible, 90 days after the sale. "
        "Section 10 shows why that delay looks optimistic.</li>"
        "<li>Earlier versions of this project had already reported on 2024–25, so it is not a fresh holdout.</li></ul>")

    # 2. data
    add("<h2>2. Problem, target and data</h2><p><b>Setting:</b> hedonic valuation at the moment of sale. "
        "<b>Target:</b> log sale price, because raw price is strongly right-skewed (skewness 8.06 raw, −0.48 after "
        "the log). Dollar estimates apply Duan's smearing factor from fitting residuals, and all errors are reported "
        "in dollars as well as on the log scale.</p>")
    add("<p>The evaluated snapshot holds <b>505,335 sales</b> from January 2015 to 14 September 2026 across 38 "
        "townships, 848 assessor neighbourhoods and 14 property classes, with <b>137 benchmark inputs</b>. 2014 sales "
        "only warm up the price history. Condominiums are excluded because their characteristics come from a "
        "different, much sparser table.</p>")
    add(table(["Source (publisher)", "Role", "Alignment"], [
        ["Parcel sales (Cook County Assessor)", "Target, dates, validity flags", "Parcel ID and sale date"],
        ["Residential characteristics (Assessor)", "Size, rooms, age, class, condition", "Parcel ID and tax year"],
        ["Parcel universe (Assessor)", "Coordinates, geographic codes, flood and noise", "Parcel ID and tax year"],
        ["Parcel proximity (Assessor)", "Distances to transit, water, roads", "Parcel prefix and layer year"],
        ["FRED macro series (benchmark only)", "Rates, unemployment, price indices", "Sale month with series lags"],
        ["Assessed values, permits, violations (v2 only)", "Parcel condition and county valuation",
         "Parcel ID, date plus lag"]], text=True))
    add("<p class=note>Licensing: county tables are open data, but some layers originate elsewhere (First Street "
        "flood factor, CMAP walkability, transit feeds, OpenStreetMap). Terms for several were not verified; see "
        "docs/data_sources.md. Raw data is not redistributed with the code.</p>")
    add("<p class=note>A cleanup rebuild with 504,953 sales (county-flagged nominal transfers removed, "
        "contradictory room counts masked) is verified and kept for a future refit. Results here use the "
        "505,335-sale snapshot.</p>")

    # 3. EDA
    add("<h2>3. Exploratory analysis and preprocessing</h2>")
    add(figure("eda_target_distribution.png", "Sale price before and after the log transform."))
    add(figure("eda_seasonality_trend.png", "Monthly volume and prices: seasonality and the post-2020 rise."))
    add("<ul><li>Median price $280,000, mean $369,360. The nominal median rose 78% from 2015, close to the "
        "Case-Shiller Chicago index (+71%).</li>"
        "<li>Location dominates: Moran's I of neighbourhood median log price is 0.80, and township medians range from "
        "$112,000 to $1,328,500.</li>"
        "<li><b>Cleaning:</b> sales under $10,000, non-warranty deeds, multi-parcel and land-only sales and duplicate "
        "recordings are removed. Extreme and distressed sales are flagged and kept.</li>"
        "<li><b>Repeat sales:</b> a parcel can sell more than once. Only eligible earlier sales feed its "
        "previous-price feature. Section 8 reports errors separately for parcels seen and unseen during fitting.</li>"
        "<li><b>Outliers:</b> 1.5-IQR caps on building and land area were tested and rejected; they raised MAE on "
        "both development folds ($76,055 to $76,327 and $76,973 to $77,232).</li>"
        "<li><b>Multicollinearity:</b> bathroom measures have VIF above 15. Ridge shrinks across substitutes; trees "
        "keep stable predictions while importance is shared between correlated inputs.</li>"
        "<li><b>Encoding and scaling:</b> one-hot for low-cardinality categories, frequency encoding for areas, "
        "scaling inside the pipeline, all fitted on training rows only.</li></ul>")
    add(figure("eda_price_map.png", "Median sale price by location."))
    imp = read("imputation_comparison.csv")
    add("<h3>Missing values</h3><p>Missingness follows year and layer coverage (for example, flood factor 37% and "
        "previous sale 74% missing), so indicators are added. Two imputers and native missing handling were compared "
        "on January–June 2023:</p>")
    add(table(["Imputation", "Model", "MAE", "MdAPE"],
              [[r.imputer, r.model, money(r.MAE), pct(r.MedAPE)] for r in imp.itertuples()]))
    add("<p>Median imputation is as good as the iterative imputer at a fraction of the cost, so it is the common "
        "pipeline.</p>")

    # 4. splits and leakage
    add("<h2>4. Splits and leakage audit</h2>")
    add(table(["Period", "Sales", "Role"], [
        ["2015–2022", "376,995", "Fitting (stratified sample of 100,000 for the benchmark)"],
        ["Jan–Jun 2023", "19,110", "Model selection, then added to the final fit"],
        ["Jul–Dec 2023", "19,078", "Price-range calibration"],
        ["2024–2025", "73,756", "Test"], ["2026 to 14 Sep", "16,396", "Drift check"]]))
    add(table(["Feature group", "Decision", "Reason or safeguard"], [
        ["Sale price and derivatives", "Excluded", "This is the target"],
        ["Assessed values", "Excluded (v2: two-year lag)", "A recent assessment can follow or draw on the sale"],
        ["Mortgage, transfer tax, names, document IDs", "Excluded", "Recorded at or after closing; privacy"],
        ["Deed type and distress flags", "Filtering and error analysis only", "Describe the transaction"],
        ["Building characteristics", "Included", "Tax year at or before the sale; later corrections possible"],
        ["Location, flood, noise, proximity", "Included with caveat", "Layer publication dates can differ"],
        ["Neighbourhood price statistics", "Included", "Earlier sales only, with a cut-off or 90-day lag; "
         "never the property's own sale"],
        ["Previous sale of the parcel", "Included", "At least 30 days earlier and inside the history cut-off"],
        ["Macro series", "Benchmark only", "Lagged months; latest revisions, so vintage is not verified"],
        ["Imputers, scalers, encoders, PCA", "Fitted on training rows", "Inside the model pipeline"]], text=True))
    add("<p class=note>Benchmark history is frozen at December 2022 for tuning and June 2023 for testing.</p>")

    # 5. benchmark
    add("<h2>5. Model benchmarking</h2><p>All 13 models share the target, the 119,110 fitting sales and "
        "the 73,756 test sales.</p>")
    add(table(["Model", "MAE", "RMSE", "R²", "MdAPE", "Log RMSE"],
              [[label(r.model), money(r.MAE), money(r.RMSE), f"{r.R2:.3f}", pct(r.MedAPE), f"{r.log_RMSE:.3f}"]
               for r in bench.itertuples()]))
    add(f"<p>{label(best.model)} has the lowest dollar MAE, {1 - best.MAE / nbhd.MAE:.0%} below the "
        "neighbourhood-median baseline. All six boosting types (AdaBoost, Gradient Boosting, Histogram Gradient "
        "Boosting, XGBoost, LightGBM, CatBoost) are included; the modern boosters are close to one another and well "
        "ahead of AdaBoost. Random Forest improves on the single Decision Tree. OLS on a few core features does worse "
        "than the neighbourhood median, so local market history and nonlinearity matter.</p>")
    add(figure("B_test_metrics.png", "Test errors by model."))
    pca = read("pca_comparison.csv")
    wide = pca.pivot_table(index="model", columns="pca", values="MAE", sort=False)
    add("<h3>Principal component analysis</h3><p>PCA, fitted on training rows, needs 77 of 257 encoded columns for "
        "95% of variance. The comparison uses the same estimators on January–June 2023.</p>")
    add(table(["Model", "MAE, all 257 columns", "MAE, 77 components", "Change"],
              [[label(m), money(r["none"]), money(r["PCA(95%)"]), f"{r['PCA(95%)'] / r['none'] - 1:+.1%}"]
               for m, r in wide.iterrows()]))
    add("<p>PCA raises error for every estimator. It keeps high-variance directions, which are not always the "
        "price-relevant ones, and its rotated axes make tree splits less efficient.</p>")
    add(figure("B_pca_scree.png", "Cumulative explained variance."))
    cls = read("classification_benchmark.csv")
    add("<h3>Price-band classification</h3><p>Secondary task: is a sale in the top price quartile (at or above "
        "$412,500, the 75th percentile of the fitting rows)? 39.4% of test sales are, because prices rose.</p>")
    add(table(["Model", "Approach", "Precision", "Recall", "F1", "PR-AUC"],
              [[label(r.model), "direct classifier" if r.approach == "direct_classifier" else "from regression",
                f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.F1:.3f}", f"{r.PR_AUC:.3f}"] for r in cls.itertuples()]))
    add("<p>Thresholding a good regression prediction matches the direct classifiers on F1; the direct LightGBM and "
        "XGBoost rank slightly better on PR-AUC.</p>")
    walk = read("walkforward.csv").pivot_table(index="model", columns="test_year", values="MAE")
    add("<h3>Stability across years and places</h3>")
    add(table(["Walk-forward MAE"] + [str(y) for y in walk.columns],
              [[label(m)] + [money(v) for v in r] for m, r in walk.iterrows()]))
    spatial = read("spatial_cv.csv").groupby("model")[["MAE", "MedAPE", "R2"]].mean().sort_values("MAE")
    add(table(["Held-out townships (mean of 5 folds)", "MAE", "MdAPE", "R²"],
              [[label(m), money(r.MAE), pct(r.MedAPE), f"{r.R2:.3f}"] for m, r in spatial.iterrows()]))
    add("<p>Error grows in later, more expensive years. Unseen townships are much harder, and there the price-history "
        "inputs do not help LightGBM's MAE, so results apply mainly to known neighbourhoods.</p>")

    # 6. analysis B
    add("<h2>6. Analysis B: data and prediction visualisation</h2>")
    add(figure("eda_price_vs_distance.png", "Price against distance from downtown."))
    add(figure("B_high_value_actual_vs_pred.png", "Highest-priced 5% of test sales in the archived model comparison. "
               "The Blend_rolling panel uses an earlier fit. Section 8 evaluates the served model.", True))
    add("<p>Points below the diagonal at the top end are under-predicted luxury homes: sparse comparable sales and "
        "unrecorded finishes limit what the inputs can explain. Prices cluster strongly by township and fall unevenly "
        "with distance from downtown, with the expensive northern suburbs breaking a simple distance pattern.</p>")
    add(figure("B_period_decay.png", "Error from fitting period to later periods."))

    # 7. analysis C
    eff = read("efficiency.csv").sort_values("test_MAE")
    add("<h2>7. Analysis C: model efficiency</h2>")
    add(table(["Model", "Fit time (s)", "Predict ms / 1,000", "Size (MB)", "Test MAE"],
              [[label(r.model), f"{r.fit_s:,.2f}", f"{r.predict_ms_per_1k:,.2f}", f"{r.size_mb:,.3f}",
                money(r.test_MAE)] for r in eff.itertuples()]))
    add(figure("B_efficiency.png", "Accuracy against fitting time."))
    by = eff.set_index("model")
    lgbm, hist = by.loc["LightGBM"], by.loc["HistGradientBoosting"]
    add(f"<p>LightGBM gives the best trade-off: {money(lgbm.test_MAE - hist.test_MAE)} behind the best MAE while "
        f"fitting in {lgbm.fit_s:.0f} s against {hist.fit_s:.0f} s for Histogram Gradient Boosting. XGBoost and "
        "CatBoost fit five to six times faster than the leader for about $1,200 to $1,800 more error. Random Forest is by far the largest model, and "
        "Gradient Boosting and AdaBoost are slow without being more accurate. Times come from the machine that ran "
        "the benchmark and include preprocessing for fitting.</p>")

    # 8. analysis E
    seg = read("E_segment_medape.csv")
    cols = ["NbhdMedian", "Ridge", "RandomForest", "HistGradientBoosting", "LightGBM"]
    current = read("served_segment_errors.csv")

    def segment_table(by, title):
        rows = seg.loc[seg.by.eq(by) & seg.n.ge(100)].dropna(subset=["segment"]).copy()
        blend = current.loc[current.by.eq(by)].pivot(index=["segment", "n"], columns="history", values="MedAPE")
        if by == "sale_year":
            rows["segment"] = rows.segment.astype(float).astype(int).astype(str)
        rows = rows.join(blend, on=["segment", "n"], validate="one_to_one")
        if rows[["frozen", "rolling"]].isna().any().any():
            raise ValueError(f"Unmatched benchmark and served cohorts for {by}")
        return table([title] + [label(c) for c in cols] + ["Blend frozen", "Blend rolling", "Sales"],
                     [[str(r["segment"])] + [pct(r[c], 1) for c in cols + ["frozen", "rolling"]] + [f"{int(r['n']):,}"]
                      for _, r in rows.iterrows()])

    add("<h2>8. Analysis E: error analysis</h2><p>MdAPE on 2024–25 test sales by segment.</p>")
    for by, title in [("price_segment", "Price segment"), ("sale_type", "Sale type"),
                      ("property_type", "Property type"), ("age_band", "Building age (years)"),
                      ("sale_year", "Sale year")]:
        add(segment_table(by, title))
    add("<p class=note>Both blend columns use the final fitted model and the same test sales as the benchmark. "
        "Frozen history stops at the fitting cutoff. Rolling history assumes a 90-day publication delay. "
        "The blend used more fitting rows than the benchmark.</p>")
    add(figure("E_township_error_map.png", "Where errors concentrate."))
    low = current.query("by == 'price_segment' and segment == 'bottom 5%'").set_index("history")
    add(f"<p>The cheapest 5% have {pct(low.loc['frozen', 'MedAPE'])} median absolute percentage error with frozen "
        f"history and {pct(low.loc['rolling', 'MedAPE'])} with rolling history. The rolling estimate exceeds the "
        f"recorded price in {pct(low.loc['rolling', 'overpredicted'])} of these sales. A small recorded price "
        "magnifies percentage error. Deed terms and interior condition may explain some gaps. "
        f"For the most expensive 1%, rolling mean absolute dollar error is {money(rolling.top1_MAE)}.</p>")
    pins = current.query("by == 'seen_pin' and history == 'rolling'")
    add(table(["Parcel appears in the fitting rows", "Test sales", "Rolling MAE", "MdAPE"],
              [["Yes" if r.segment == "True" else "No", f"{r.n:,}", money(r.MAE), pct(r.MedAPE)] for r in pins.itertuples()]))

    # 9. supporting analyses
    add("<h2>9. Supporting analyses: ablation and explainability</h2>")
    ab = read("ablation.csv")
    models = ["Ridge", "RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
    drop = ab[ab.model.isin(models) & ab.dropped_group.ne("(none - control)")].pivot_table(
        index="dropped_group", columns="model", values="delta_MAE").reindex(columns=models)
    drop = drop.sort_values("LightGBM", ascending=False)
    add("<p>Change in January–June 2023 MAE when a feature group is removed (positive means the group helps).</p>")
    add(table(["Removed group"] + [label(m) for m in models],
              [[g.replace("_", " ")] + [signed(v) for v in r]
               for g, r in drop.iterrows()]))
    add("<p>Building attributes and market history carry most of the signal. Location and macro groups look small "
        "because price history already encodes them; that does not mean location is unimportant.</p>")
    add(figure("F_group_importance.png", "Permutation importance by feature group."))
    add(figure("F_partial_dependence.png", "Partial dependence.", True))
    add("<p>SHAP and permutation importance put neighbourhood price levels, building area and the previous sale first. "
        "Tree-model partial dependence has the expected sign for size, bathrooms, age, distance and neighbourhood "
        "price. Ridge shows two wrong signs (building area and distance to the lake), a multicollinearity effect. "
        "These plots describe model behaviour, not causes.</p>")

    # 10. final model
    add("<h2>10. Final model</h2><h3>Selection</h3><p>Blends were chosen on pooled MAE for 2022 and "
        "January–June 2023: tuned CatBoost + LightGBM + tuned XGBoost scored $70,498 against $71,697 for the earlier "
        "two-model pair. A native-categorical CatBoost variant and a low-price correction were tested later and "
        "rejected under preset rules.</p>")
    rows = []
    for name, r, d in [("Frozen at June 2023 (primary)", frozen, drift_frozen),
                       ("Rolling, 90-day delay (scenario)", rolling, drift_rolling)]:
        rows.append([name, money(r.MAE), pct(r.MedAPE), pct(r.within_10pct), pct(r.coverage), money(d.MAE),
                     pct(d.coverage)])
    add(table(["History", "2024–25 MAE", "MdAPE", "Within 10%", "Range coverage", "2026 MAE", "2026 coverage"], rows))
    lag = read("sales_publication_lag.csv").set_index("sale_month").loc["2025-11":"2026-04"]
    weighted = lambda col: (lag[col] * lag.rows).sum() / lag.rows.sum()
    add("<h3>When do sales become visible?</h3><p>The county publishes no availability date and says many sales "
        "appear months after recording. For sales dated November 2025 to April 2026, "
        f"{weighted('within_90d'):.0%} of current portal rows were created within 90 days of the sale and "
        f"{weighted('within_180d'):.0%} within 180 days. Reloaded rows get new stamps, so true publication can be "
        "earlier, but 90 days is not verified. The frozen result is therefore primary.</p>")
    add("<h3>Price range and price gaps</h3><p>The nominal 90% range uses July–December 2023 log residuals by "
        "predicted-price bucket. The reported frozen replay uses the rolling-calibrated range. Calibrating "
        "separately under frozen history gave 85.94% test coverage against the nominal 90%. In the rolling replay 7,651 "
        "test sales (10.4%) fall outside it; these are leads for investigation (deed terms, condition, data errors), "
        "not proof of mispricing.</p>")
    add(figure("P_interval_and_flags.png", "Benchmark range and flagged sales."))

    # 11. v2
    pair = read("v2_frozen_comparison.csv").set_index("period")
    roll = read("v2_rolling_comparison.csv").set_index("period")
    rows = []
    for period, name in [("test", "2024–25"), ("drift_2026", "2026")]:
        for history, source in [("frozen", pair), ("rolling", roll)]:
            r = source.loc[period]
            rows.append([f"{name}, {history}", money(r.hybrid_v1_MAE), money(r.v2_MAE),
                         signed(r.delta_MAE),
                         f"{signed(r.ci_low)} to {signed(r.ci_high)}"])
    add("<h2>11. Extension: richer data and neural networks (v2)</h2><p>To test whether more data would "
        "lower the error, v2 adds assessed values from two years earlier, Chicago permits and violations, county "
        "permits and nearby-sale features, and blends six neural networks, three CatBoost and one LightGBM model. "
        "87 configurations were compared on development folds only; the blend was locked before later sales were "
        "scored. Development MAE fell from $70,498 to $65,704 (rolling).</p>")
    add(table(["Later sales", "Final blend MAE", "v2 MAE", "Difference", "95% interval"], rows))
    add(f"<div class=key><b>Decision: v2 is not adopted.</b> With frozen history it is no better on 2024–25 "
        f"({money(v2f.MAE)} against {money(frozen.MAE)}) and worse on 2026. Its gain appears only in the rolling "
        "scenario. It also partly builds on the county's own valuation, which can be read as an automated estimate."
        "</div>")
    add(figure("A_v2_data_groups.png", "Effect of adding each data group to LightGBM on development folds."))
    add(figure("E_v2_error_by_price.png", "Error and valuation level by price decile, rolling history."))
    alt = read("v2_alternative_datasets.csv")
    add("<h3>Would another dataset be better?</h3><p>A screening run with one LightGBM setting per dataset "
        "(different markets, so not like-for-like):</p>")
    add(table(["Dataset", "Test sales", "Inputs", "MdAPE", "MAE / median price", "R²"],
              [[r.dataset, f"{int(r.test):,}", int(r.raw_features), pct(r.MedAPE, 1), f"{r.MAE_over_median:.2f}",
                f"{r.R2:.2f}"] for r in alt.itertuples()]))
    add("<p>Connecticut improves only when the town's own assessment is used and has few attributes. Cook County "
        "stays.</p>")

    # 12. UI
    add("<h2>12. User interface</h2><p>A Streamlit app is connected to the saved model bundle. A user "
        "picks a township, neighbourhood, class, date and building details and gets an estimate with a range, a "
        "form-adjusted estimate for basic inputs, model comparison, SHAP explanation, comparable sales on a map, "
        "price-gap explorer, the analysis gallery and methodology.</p>")
    add(figure("ui_valuation.jpg", "Valuation page.", True))
    add(figure("ui_explanation.jpg", "Explanation page.", True))

    # 13. limitations and reproduction
    add("<h2>13. Limitations</h2><ul>"
        "<li>No interior condition, renovation quality or listing information; cheap and very expensive homes are "
        "poorly valued.</li>"
        "<li>Historical availability of sales, assessor records and map layers cannot be verified; this is a "
        "retrospective backtest.</li>"
        "<li>2024–25 had been examined by earlier project versions.</li>"
        "<li>Ranges under-cover as the market moves; refit and recalibrate before any real use.</li>"
        "<li>Known neighbourhoods only; unseen townships are much harder.</li>"
        "<li>Several third-party layer licences are unverified.</li></ul>")
    add("<h2>14. Conclusion</h2><p>Local price history and building attributes explain most of the predictable "
        "variation. Tuned gradient boosting beats the baselines by a wide margin, a three-model average improves "
        "further, and the remaining error sits mostly in unusual sales whose cause is not in public records. Adding "
        "more public data and neural networks helped when recent sales were available but not under the strict "
        "frozen-history test, so the simpler blend remains the final model.</p>")
    add("<h2>15. Reproduction and evidence</h2>")
    add(table(["Item", "Location"], [
        ["Pipeline", "python -m src.pipeline --download"],
        ["Final blend", "python -m src.models.hybrid --out artifacts/hybrid-v1 --candidate Cat_LGBM_XGB_blend"],
        ["App", "streamlit run app/streamlit_app.py"], ["Tests", "pytest -q"],
        ["Final-model segment replay", "python -m src.analysis.served_segments"],
        ["This report", "python -m src.analysis.final_report"],
        ["Tables and figures", "reports/metrics, reports/figures"],
        ["Leakage and sources", "docs/leakage_audit.md, docs/data_sources.md"],
        ["v2 experiment", "docs/valuation_v2.md"], ["Code", "https://github.com/KiritoReborn/ML-Project"]],
        text=True))
    add("<p class=note>Sources: Cook County Open Data datasets wvhk-k5uv, x54s-btds, nj4t-kc8j, ydue-e5u3, uzyt-m557 "
        "and 6yjf-dfxs; City of Chicago datasets ydr8-5enu and 22u3-xenr; FRED, Federal Reserve Bank of St. Louis; "
        "© OpenStreetMap contributors; AIT 511 lecture material, IIIT Bangalore.</p>")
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
