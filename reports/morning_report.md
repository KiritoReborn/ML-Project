# Morning report, 30 November 2026

**Submission update.** The notes below describe the morning review. The submitted report selects B, C
and E and uses the final fitted bundle for both history columns in Section 8. The cheapest 5% have
72.26% frozen and 85.77% rolling median absolute percentage error.

## Bottom line
- **Keep Cook County and keep the current blend (`hybrid-v1`) as the final model.**
- Primary result to present: **$90,218 MAE, 16.10% MdAPE** on 2024-25 with history frozen at June 2023.
  Benchmark leader on the same period: HistGradientBoosting, $94,617.
- The app's rolling result ($80,493) is a scenario that assumes a 90-day delay. Say so in the viva.
- The new v2 model is an experiment. It does not beat the blend on the primary measure.
- All 90 tests pass. The app runs; the new v2 table, parcel lookup and figures display.
- The [final report PDF](Real_Estate_Valuation_Final_Report.pdf) was rebuilt later that day with the
  v2 experiment and the publication-delay finding.

## v2 result
| 2024-25 | hybrid-v1 | v2 |
|---|---:|---:|
| Frozen history (primary) | $90,218 | $90,600 (no real difference) |
| Rolling, assumed 90 days | $80,493 | $76,896 (4.5% better) |
| Development, rolling (used for selection) | $70,498 | $65,704 |

On 2026 with frozen history v2 is worse by $3,015. Details: [docs/valuation_v2.md](../docs/valuation_v2.md).
The extra data was not the whole answer to "why is the error high": the cheapest tenth of sales is
overvalued by about 40-50% in both models, and price errors are heavy-tailed.

## Your teammate's points
| Point | Needed? | What was done |
|---|---|---|
| 1. Audit all 102 features, verify vintages, ALFRED, retrain | **Partly.** Documenting availability is required. A per-feature vintage audit and retraining are not, and past portal snapshots are not available from the sources used. | Documented the gap. The served model uses no FRED series. On the validation fold, removing macro inputs moves Random Forest and four boosters by −$492 to +$295 (Ridge, Lasso and Gradient Boosting get $1,600–2,200 worse), so no ALFRED rebuild. |
| 2. 90-day assumption; make frozen primary | **Yes.** The assignment asks for neighbourhood statistics from training data and earlier sales; only frozen history meets the first part. | Frozen is now primary in README, overview, decisions, app text and methodology. The county says many sales appear months late. Of recent portal rows, 57% were created within 90 days of the sale (87% within 180); reloads can overstate the delay. |
| 3. Licensing | **Yes, documentation only.** The assignment asks for licensing caveats. | Added a table to `docs/data_sources.md`. First Street, CMAP, transit and Chicago terms are **not verified**. No feature removed. |
| Outdated results ($80,357 / $90,166) | **Yes** | Fixed in overview and decisions. Historical study pages keep the old values. The report's segment table still uses the earlier fit for the blend column, and says so. |
| 137 vs 102 features | **Yes** | Table and reason added in `docs/decisions.md` and README. |

The assignment text does not name "building information recorded after a sale" or "delayed publication
of transaction records", as the message suggests. It names later assessments, earlier-sales-only
neighbourhood statistics, repeat sales and delayed macro data. Building records are still a real
caveat (tax-year records can be corrected later), and the leakage audit says so.

## Before you present
1. 2024-25 was examined by earlier versions of the project. Do not call it untouched.
2. v2 partly builds on county assessments, which an examiner may class as automated valuations. Its
   measured benefit from them is close to zero, but it was not refitted without them.
3. The rubric review still lists analyses B, C and E as the assessed three. A, E and F were suggested
   earlier as the stronger set. That is the team's choice; nothing was changed.
4. Unverified third-party terms matter only if you share data or models beyond coursework. FRED's
   terms page also appears to restrict some machine-learning use through its API; this was read
   through a summary, so check the page. Only the benchmark uses FRED.

## Not done
- v2 cannot value a new property in the app.
- v2 was not tested with a longer publication delay.
- Disk C: had about 10 GB free. `artifacts/v2-*` and `data/processed/v2` use roughly 500 MB.
