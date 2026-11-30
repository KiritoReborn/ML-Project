# Assessment-enriched model (v2)

An experiment on top of the served blend (`hybrid-v1`). Same sales, same chronological splits, more
parcel-level data and a neural network in the blend. It does **not** replace the served model.

## Verdict
- **Frozen history (primary):** no improvement on 2024-25, and worse on 2026.
- **Rolling history (assumed 90-day delay):** $3,598 lower MAE on 2024-25 (4.5%).
- `hybrid-v1` stays the primary result and the model the app serves.

The development folds favoured v2 under both settings far more than the test did for frozen history.
The blend was locked on development folds before v2 was scored on later sales, and was not changed
afterwards. Earlier project versions had already examined 2024-25, so it is not a fresh holdout.

## Results on later sales
| Sales | History | hybrid-v1 MAE | v2 MAE | Difference (95% interval) | hybrid-v1 MdAPE | v2 MdAPE |
|---|---|---:|---:|---|---:|---:|
| 2024-25 (73,756) | **frozen** | **$90,218** | **$90,600** | +$381 (−$377 to +$1,112) | 16.10% | 16.15% |
| 2026 (16,396) | frozen | $116,861 | $119,877 | +$3,015 (+$1,925 to +$3,878) | 19.44% | 20.09% |
| 2024-25 | rolling | $80,493 | $76,896 | −$3,598 (−$4,171 to −$3,066) | 13.42% | 12.94% |
| 2026 | rolling | $92,831 | $90,682 | −$2,149 (−$2,997 to −$1,255) | 13.93% | 13.95% |

Intervals come from a bootstrap that resamples whole sale months. 2026 has only 9 months.

| v2, 2024-25 | R² | Within 10% | Median predicted / actual | 90% range coverage |
|---|---:|---:|---:|---:|
| frozen | 0.846 | 32.3% | 0.906 | 84.0% |
| rolling | 0.888 | 40.4% | 0.951 | 88.9% |

With frozen history v2 falls further below sale prices as the freeze ages (median ratio 0.99 on the
July-December 2023 calibration sales, 0.91 in 2024-25, 0.84 in 2026). A stale market level is the
likely reason; this was not tested. The ranges were calibrated in 2023 and cover less than 90% later.

Error by price decile (rolling): `reports/figures/E_v2_error_by_price.png`. Both models overvalue the
cheapest tenth heavily (v2 median ratio 1.43, hybrid-v1 1.51) and undervalue expensive homes.

## Development results
Rolling history, pooled over 2022 and January-June 2023 (66,096 sales), weighted by sales.

| Model | MAE |
|---|---:|
| hybrid-v1 blend (reference) | $70,498 |
| Best CatBoost | $69,128 |
| Best XGBoost | $69,050 |
| Best LightGBM | $68,779 |
| Best neural network | $67,020 |
| **Locked v2 blend** (frozen history: $67,629) | **$65,704** |

The search compared 87 trained configurations (174 with both back-transforms). The blend adds members
greedily and keeps the shortest list within $20 of the best: six neural networks (7/11 of the
weight), three CatBoost models (3/11) and one LightGBM model (1/11). Weights are in
`reports/metrics/v2_blend_locked.json`.

## Data added
Sources and joins: [data sources](data_sources.md#added-for-the-assessment-enriched-model-v2).
Timing rules: [leakage audit](leakage_audit.md#assessment-enriched-model-v2).

Change in LightGBM development MAE when one group is added (`reports/figures/A_v2_data_groups.png`):

| Group | Change |
|---|---:|
| Chicago permits | −$1,053 |
| Assessment compared with sold neighbours, 1 year old (not used) | −$207 |
| Assessment compared with sold neighbours, 2 years old | −$25 |
| Parcel and area history | +$103 |
| Violations | +$193 |
| Nearby sales | +$366 |
| Assessed value, 1 year old (not used) | +$1,430 |
| Assessed value, 2 years old | +$1,535 |

Only permits clearly helped on their own. The last two assessment-comparison rows were measured on a
different base set than the others. Single additions to one learner do not show what a group adds
inside the blend.

**Examiner risk.** The assignment lists assessed values set after the sale and automated valuation
estimates as leakage. v2 uses values from two years before the sale, but the county produces them with
its own valuation models. Most blend members use only a two-year-old comparison feature, whose
measured effect is close to zero; one uses the raw two-year-old values. The blend was not refitted
without them. Do not present v2 as independent of the county's valuation.

## Method
- Target: log sale price; dollar estimates use Duan smearing.
- Loss: absolute or Huber errors for most members. Development residuals are heavy-tailed (excess
  kurtosis 9.2) and a Laplace error model has a higher average log-likelihood (−0.16) than a Gaussian
  one (−0.34), which is the maximum-likelihood argument for L1 over squared loss.
- Neural network: PyTorch multilayer perceptron with periodic embeddings of numeric inputs; several
  members predict the offset from the neighbourhood median price.
- Selection used development folds only. Final members are fitted on sales before July 2023;
  July-December 2023 calibrates the ranges.
- Neural networks and CatBoost members were trained on Kaggle GPUs (private runs); LightGBM locally.

## Other datasets
Connecticut, New York City and Philadelphia sales were screened; Cook County remained the best choice.
[Table and reasons](data_sources.md#other-housing-datasets-that-were-tried).

## Limitations
- The rolling 90-day delay is an assumption; [recent portal data](leakage_audit.md#when-sales-become-visible)
  suggests it is optimistic. A slower feed would likely shrink v2's rolling gain; not measured.
- Assessor tables are the latest published versions, not snapshots from the sale date.
- Permits and violations cover Chicago (county permits from July 2020 for suburbs).
- The app shows v2 scores and past-sale lookups only. It cannot value a new property with v2.
- One random seed per member apart from the seed variants in the search.

## Reproduce
```powershell
python -m src.data.open_enrichment
python -m src.models.v2_data
python kaggle/v2_package.py data --out <folder> --include-later
python -m src.models.v2_blend <development run folders>
python -m src.models.v2_final <development and later run folders> --blend reports/metrics/v2_blend_locked.json
python -m src.analysis.v2_frozen_pair
python -m src.analysis.v2_figures
```
GPU members run through `kaggle/v2_package.py kernel` with job lists from `kaggle/v2_jobs.py`.
