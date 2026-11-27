# Hybrid experiment: independent leakage and scoring audit

Date: 2026-11-26. Scope:
- `src/models/hybrid.py` and `src/models/hybrid_history.py` (working tree, 22:57 IST)
- `reports/hybrid_protocol.md`
- raw sales and characteristics (snapshot 2026-11-25), `data/interim/joined.parquet`, `data/processed/model_table_val.parquet`
- the teammate branch `../friend-review` (`b340efd`)

No models were fitted. Every check reads the data or calls the history code directly. The tests are in `tests/test_hybrid_asof.py`; run them with `.venv/Scripts/python.exe -m pytest tests/test_hybrid_asof.py`.

## Gate status

| # | Finding | Severity | Status |
|---|---|---|---|
| G1 | The final fit left July–December 2023 sales out of the predictor history. Calibration and early test rows therefore saw a stale history that the served model never sees. | Blocking | Coordinator approved including those sales as history (fit labels stay disjoint); verification below |
| G2 | The 90-day publication proxy is optimistic at this snapshot. The 180-day replay is not mature enough. | Blocking for interpretation | Coordinator approved a 270-day replay; the primary lag stays 90 |
| G3 | Valuation does not recompute `sale_month`, `time_index_months` and `age_at_sale` for the requested date | Serving | Approved; strict xfail test `test_valuation_recomputes_date_inputs_for_requested_day` |
| G4 | The tie-break counts the 4 `comp_*` columns as original predictors | Nit | Open |

## Evidence

### G1: history gap in the final fit
`final_fit` built `market = history + sales >= 2024-01-01`. Effect on real data, from history features only:

| Rows | Feature | Code as written | With Jul–Dec 2023 sales as history |
|---|---|---|---|
| Q1-2024 test | median `nbhd_n_3m` | 0 | 22 |
| Q1-2024 test | median `nbhd_n_12m` | 57 | 89 |
| Q1-2024 test | `has_prev_sale` | 35.5% | 39.1% |
| Dec-2023 calibration | median `nbhd_n_3m` | 8 | 25 |

The intervals would have been calibrated on stale features, so the early-2024 test score and the comparisons with v3 and the teammate model would be biased against the hybrid. Approved amendment:
- Calibration-period sales enter the history only under the same strict proxy rule.
- They stay out of the fit labels.
- The old embargo is kept as a secondary diagnostic.

### G2: publication timing
The raw sales file holds no recording or publication timestamp. Columns: `sale_date`, `is_mydec_date`, `doc_no`, `year`. `is_mydec_date` is true for 95–99% of rows in 2015–2020 and for 100% from 2021. So `sale_date` is mostly the declared transaction date, not the recording date, and the protocol's proxy is the only available rule.

At the snapshot, the ratio of each month's raw sale count to the same month one year earlier is:

| Sale month | 2026-03 | 2026-04 | 2026-05 | 2026-06 | 2026-07 | 2026-08 | 2026-09 (to 14th) |
|---|---|---|---|---|---|---|---|
| YoY count ratio | 1.01 | 0.87 | 0.67 | 0.40 | 0.33 | 0.30 | 0.06 |

The ratio for January–March 2026 is 0.86–1.01, and for 2025 it is 0.92–1.08.

These are YoY count ratios, not the share of each month's sales that has been published. Market volume can also change. Even so, the drop from May 2026 points to a publication lag well beyond 90 days, and probably beyond 180, at this snapshot. Consequences:
1. The 90-day rows in the windows are partly unpublished. Development features are therefore optimistic relative to a real point-in-time history.
2. The 270-day replay is the meaningful sensitivity; 180 days is still in the low-ratio zone.
3. The `drift_2026` targets after about April 2026 may be a sample selected by reporting speed. Report the YoY count ratios next to the drift metrics.
4. Serving at the snapshot with a 90-day lag uses windows whose most recent months have low counts. Count features such as `n_3m` will be lower than anything seen in training.

### G3: valuation date parity
`prepare_valuation` takes `sale_month`, `time_index_months` and `age_at_sale` from the caller's row, while the history moves with `sale_date`. A caller that changes only the date gets a mixed-date matrix. They should be derived as in `src/features/engineer.py:50,86,90`.

## Verified without defects
- **Availability is strictly earlier.** A same-parcel prior sale needs `sale_date + lag < requested day`: equality is excluded and the next day is included (`test_previous_sale_needs_proxy_availability_strictly_before_requested_day`). Area and comparable windows use the 12 completed availability months before the query month.
- **Future invariance** (`test_features_ignore_every_sale_not_yet_available`, at 90/180 days, rolling and frozen). Replacing the prices of sales not yet available at the query day or freeze, or deleting those sales, leaves every feature unchanged, including comparables. Deleting sales available from the start of the query month leaves the area and comparable features unchanged. A mutation that allowed same-day matches failed these tests.
- **The subject is excluded** from comparables, including its own earlier eligible sale (existing test).
- **Inputs** (`test_selected_inputs_exclude_ex_post_layers_and_recompute_history`):
  - The two foreclosure counts that cover the full tax year and nearest new construction are excluded. The model worker has also excluded `prox_nearest_vacant_land_km`, leaving 102 inputs.
  - There are no macro or ACS inputs.
  - All 20 market-history inputs are recomputed by `MarketHistory` and replace the stale prepared columns. The same routine serves fit, holdout and serving.
- **Fold labels:** training rows satisfy `sale_date + 90 < holdout start`. The 100k and 200k samples are drawn from fit rows only. Duan correction uses fit residuals only. Selection pools both holdouts, ranks by dollar MAE and breaks ties by MedAPE, feature count and name. The interval is calibrated on the served model (fixes the earlier model #1 defect).
- **The sale filters look backward only.** Of the rows that `sale_filter_same_sale_within_365` flags, 95.6% have an earlier same-PIN, same-price sale within 365 days and 0.4% have only a later one. The extreme-price quantile flags are not features. `min_price` is a constant.
- **Same-tax-year characteristics** (tax year equals sale year for all but 11 rows). The share of parcels whose building size, year built, rooms or full baths changed from tax year Y-1 to Y:

  | Tax year Y | Sold in Y | Not sold in Y-1..Y+1 |
  |---|---|---|
  | 2019 | 1.6% | 1.1% |
  | 2022 | 8.0% | 11.2% |

  Nothing suggests a sale triggers characteristic updates that the model then sees. The remaining risk is the publication timing of the tax-year roll, which stays a stated limitation.
- **Location layers:** opportunity-zone and flood fields are missing before 2019, not backfilled.
- **HPI provenance:**
  - The 2021-06-29 release was checked against the original S&P text: April 2021 data, Chicago NSA 160.29, as transcribed.
  - Follow-up verification confirmed Chicago 186.87 for September 2022 in Table 2 of the November 29 release. [S&P Dow Jones Indices release](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20221129-1458251/1458251_cshomeprice-release-1129.pdf)
  - Releases take effect the month after publication. The last one (November 2022) is carried forward.
  - The sampling is sparse and not seasonally adjusted, so the offset adds some seasonal noise. That is a validity cost, not leakage.

## Teammate reference (`../friend-review`)
The teammate reference uses:
- `prox_num_foreclosure_*` (full tax year)
- `prox_nearest_new_construction_km`
- `macro_cpi` and revised FRED Case-Shiller and macro series
- a two-month window lag on `sale_date`, with history frozen at the end of 2023 for the test

Each of these is a timing risk that may bias its scores, by an amount that is unknown. Label paired comparisons with that caveat. They are not like-for-like point-in-time comparisons.

## Post-correction verification (working tree at 23:05 IST)

| # | Correction | Evidence | Result |
|---|---|---|---|
| G1 | `final_fit` now builds `market = args.history + later[HISTORY_COLUMNS]` (`hybrid.py:404`) | See notes below | Verified |
| G2 | `LAGS = (90, 180, 270)` (`hybrid.py:33`) | The development replay builds one `MarketHistory` per lag on the same `hsrc` and fold freeze, then predicts with the 90-day fitted models held fixed (`hybrid.py:304-311, 278, 336`). The final test stays at 90 days | Verified; no extra fits |
| G3 | `attach_history` derives `sale_month`, `time_index_months` and `age_at_sale` from `sale_date` on every path: fit, holdout, calibration, test and serving (`hybrid.py:151-157`) | Recomputed values match the prepared table on 20,000 random rows: 0 mismatches for all three. The xfail marker was removed and the test passes | Verified |
| G4 | Tie-break feature count | Not changed. Cosmetic only | Open |

G1 notes:
- One `MarketHistory(market, SNAPSHOT, 90)` serves fit features, calibration, test, drift and the saved `history.parquet`. `load_bundle` rebuilds it from the manifest's `snapshot` and `lag_days`, so calibration, evaluation and serving use the same history rule.
- Fit labels still exclude calibration sales (`train` < 2023-07-01).
- Fit-row features cannot see later sales because of the strict proxy, which the future-invariance tests confirm.
- The embargo diagnostic is kept as `embargo_2023H2` (`hybrid.py:423-426`).

Suite: `tests/test_hybrid_asof.py` and `tests/test_hybrid.py`, 17 passed with `.venv`.

Gate released for the full run, subject to these caveats in the write-up:
1. G2 timing: the 90-day proxy is an assumption. Read the 270-day replay and the YoY count ratios alongside it.
2. The publication timing of same-tax-year characteristics remains a limitation.
3. The teammate reference carries timing risks that may bias its scores by an unknown amount.
4. The November 2022 Chicago HPI release value was verified after the initial audit.
