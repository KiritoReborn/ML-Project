# Cook County valuation UI plan

The faculty assignment (pp. 7–8) grades a working interface connected to the ML pipeline, presentation, and meaningful extras. The project handoff (pp. 14–15) recommends property inputs, a calibrated range, model comparison, explanations, earlier sales, and visible limitations.

## User flows

| User | Action | Expected evidence |
| --- | --- | --- |
| Buyer or reviewer | Start with the populated example, choose a township, neighbourhood and property class, then edit a measurement. Clear the example checkbox to start with empty measurements. | The estimate and range update from the saved pipeline. Currency, date, serving model and empirical test coverage are visible. A missing input receives the model's fitted preprocessing. An invalid property history receives a corrective message. |
| Analyst | Compare saved models for the same property, review holdout metrics, then open the explanation. | Each estimate uses the model's original inference path and history policy. The explanation labels earlier-model SHAP charts and links to the selected hybrid model's actual input row. |
| Valuation reviewer | Open comparable sales or filter discrepancy flags by township and direction. | Earlier sales appear as a map and a table. Dates, selection criteria and coordinate rounding are explicit. Flags use the matching calibrated model and expose the largest gaps in the chosen subset. |
| Assessor or presenter | Open Analyses and Methodology. | The gallery points to generated results. Methodology documents the target, source, history cutoff and empirical coverage by price group and township. |

## Implementation and checks

- Keep the existing Streamlit tabs and shared inference code. Prefer the verified full hybrid bundle at `artifacts/hybrid-v1`. Set `RE_HYBRID_BUNDLE` for a verified bundle stored elsewhere. The app rejects smoke or hash-mismatched bundles and uses compact, followed by the benchmark, as fallbacks.
- For hybrid valuations, supply the selected date, neighbourhood, township and class. The optional 14-digit PIN is looked up in the verified market history. A winner that uses comparable-sale features accepts optional Cook County coordinates and uses the neighbourhood location if both are blank.
- Use the active model's interval, coverage and discrepancy output. Label quick runs so a sample run cannot be presented as the final benchmark.
- Verify complete and sparse inputs, invalid history and recovery, missing bundles, missing comparable map coordinates, absent flag categories and both compact and fallback modes in AppTest.
- Smoke-test the same flows with the local artifacts. Before presentation, repeat with the final matching artifact set and inspect the charts and maps in the browser.

## Hybrid demo check

The final Kaggle blend was verified with its CPU-compatible bundle. The populated example
returned **$427,983** with a nominal 90% range of **$289,440–$575,536**. The sparse form
returned **$545,859** and **$359,043–$719,138**. Both showed **89.7%** observed test
coverage. AppTest checked both estimates, ranges and the 102-feature inventory against
direct inference. [Final model](../reports/hybrid_results.md)

After Kaggle output verification, run `python -m pytest -q -s tests/test_app.py -k real_hybrid` with the verified bundle in the canonical location or selected through `RE_HYBRID_BUNDLE`. The test compares the displayed estimate, interval and feature inventory against direct inference for the populated example and the same property with blank measurements. It also checks observed holdout coverage against the locked winner's evaluation row.

On the Valuation tab, confirm the bundle name, fit sales, predictor counts, history lag and snapshot. In Model comparison and Explanation, the earlier models are identified by name and history policy. In Price gaps and Methodology, check the same hybrid model's 2024–25 flags and measured coverage.

## Verified compact fallback demo

Run `streamlit run app/streamlit_app.py` from the project root. For Barrington, neighbourhood 10012, class 203 on June 1, 2025, the populated example estimates **$433,373** with a nominal 90% range of **$298,053–$591,357**. Clearing the example measurements gives **$472,000** and **$324,618–$644,065**. The model uses 106 original predictors and 119,110 fitting sales. Coverage on recorded 2024–25 sales was 86.38%. These two examples verify the form and model connection. Their accuracy on manually entered properties remains unmeasured.

For the demo, edit building area, then open Model comparison and Explanation. In Comparable sales, the default example maps 15 earlier records. In Price gaps, choose one direction and filter by township. In Methodology, switch coverage from Overall to Township or Predicted price group. To demonstrate validation, set a construction year after the valuation year, then clear the example checkbox and try with limited measurements.

The real-artifact AppTest checks the displayed feature names and order, estimate, interval and measured coverage in both form modes. The copied v2 XGBoost artifact currently prevents the optional live benchmark comparison from loading locally. The serving model and its matched historical comparison remain available in this case. Run `python -m pytest -q tests/test_app.py tests/test_compact.py` to repeat the app and model checks.
