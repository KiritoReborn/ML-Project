# Project log: Real Estate Price Prediction

Last updated 2026-11-25. Reviewed code: `origin/main` at `a36aced` (includes PR #3).
Full findings: [reviews/data_audit.md](reviews/data_audit.md), [reviews/model_audit.md](reviews/model_audit.md).

## 1. Documents received
| Document | Use |
|---|---|
| Topic7_Real_Estate_Prices.pdf | Faculty assignment; the grading authority |
| Research and Project Handoff PDF (18 Nov) | Team research. Out of date where it says nothing has been downloaded or built |
| Real_Estate_Dataset_Catalog.csv | Candidate sources; Cook County (A+) was chosen |

## 2. History
| Item | Author | Content |
|---|---|---|
| Initial commit (22 Nov) | repo owner | empty project |
| PR #1 (25 Nov) | pranavsai0 | data, features, models, evaluation, analyses, Streamlit app |
| PR #2 (25 Nov) | pranavsai0 | project name and data description |
| PR #3 (25 Nov) | pranavsai0 | hardening before the full run (`--quick`, `--keep-going`, GPU option, app fixes) |
| Data download (25 Nov) | logged in `data/manifests/sources.csv` | raw data is not on this machine |
| Audits (25 Nov) | two Codex workers | data half and modelling half; review only |

## 3. Requirements
| Requirement | Needed | State |
|---|---|---|
| Records | 100,000+ | 548,274 cleaned (committed funnel; data not re-run here) |
| Features | 50+ | 129 selected; the number left after strict availability screening is unchecked |
| EDA and preprocessing (2) | outputs and interpretation | code mostly there; no committed outputs |
| Benchmarking (5) | PCA, tree, forest, all boosting types, baselines | implemented; no real-data results. Median baselines are distorted by smearing |
| Three analyses (6) | A, E, F systematic across models | partial: A and F skip some baselines; none covers the direct classifiers fully |
| UI (2) | integrated and functional | 7 tabs ran on synthetic data; input, parity and crash defects |
| Viva (5) | every member | not started |
| Report and slides | - | not started |

## 4. Verification run in the audits
- 19 pinned packages installed on Python 3.13.7; `pip check` clean.
- 16 of 16 tests passed.
- Quick pipeline ran 10 stages on **synthetic** data in about 4 minutes. Download, join and EDA stages were not run.
- 123 data fields matched the county portal's schemas.
- Not verified: real-data accuracy, interval coverage, full-scale time and memory, browser map tiles, GPU behaviour.

## 5. Open defects, in fix order

### Before the full run (they change features, models or metrics)
| # | Defect | Detail |
|---|---|---|
| 1 | CPI used before release; macro series use revised values | data #1. Simplest fix: drop CPI, document the revision caveat |
| 2 | Missing flood and noise values recorded as "no" | data #7 |
| 3 | Intervals calibrated on a different fit from the one served | model #1 |
| 4 | Showcased models chosen by test score; walk-forward overlaps test years | model #3 |
| 5 | Median baselines smeared; "full refit" actually uses the training sample | model #6 |
| 6 | Crashes on tied prediction or price bins and on missing 2026 data | model #5, #9; data #9 |
| 7 | Stale or partial artifacts accepted | model #10 |
| 8 | Training sample 200k to 100k (proposed, awaiting approval) | compute saving |

### Before the demo
| # | Defect | Detail |
|---|---|---|
| 9 | App values use different history from the benchmark | model #2 |
| 10 | App accepts construction or previous sale after the valuation date | model #4 |
| 11 | Flag explorer crashes when a flag class is absent | model #11 |

### Fix or state as a limitation in the report
- Late-recorded sales and late-published county layers may leak later information (data #2, #3).
- ACS vintage selected before release; only when ACS is enabled, currently off (data #4).
- Repeat properties across splits; previous-sale comparison uses the current window (data #5, #6).
- Case-Shiller reuse permission and the "arm's-length" claim are overstated (data #8).
- Permutation, PDP and spatial CV interpretation limits (model #7, #8).

## 6. Running it
- Estimate for the full run after joins on a 16 GB CPU laptop: 6-20 hours, 6-12 GB peak RAM (rough; from synthetic timings).
- Proposed: Kaggle free notebooks, run stage by stage because sessions are time-limited.
- Needs the whole `data/` folder from whoever downloaded it: fixes 1 and 2 require rebuilding the model tables.

## 7. Questions for the team
1. Which boosting types does the course prescribe? The assignment does not list them. The code has AdaBoost, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM and CatBoost.
2. Is a teammate already running the full training?
3. Who takes which part for the viva (team of 4-5)?
