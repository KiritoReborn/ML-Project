# Improving the hybrid blend

The selected hybrid averages absolute-loss LightGBM and squared-loss XGBoost. This study kept its
data, predictors, rolling history, 90-day lag and development folds, and tested changes on top.
Choices were made on the development folds before the 2024–25 test sales were scored.

## Reproduction

The harness (`research_notes/improve.py`) reproduces the published figures exactly: pooled development
MAE $71,697 (published $71,696), 2024–25 test MAE $81,578 and partial-2026 MAE $93,743.

## What was tested

Development MAE on the two folds (2022: 46,986 sales, January–June 2023: 19,110 sales).

| Change | 2022 | 2023 H1 | Outcome |
|---|---:|---:|---|
| LightGBM, absolute loss (current member) | $72,048 | $72,941 | reference |
| Relative target: log price minus the area's prior 12-month median | $71,786 | $75,154 | better in 2022, much worse in 2023, rejected |
| Coordinates rotated by 15°, 30°, 45° and 60° | $72,019 | $73,242 | no gain, rejected |
| Recency weights, three-year half-life | $72,804 | $73,992 | worse in both, rejected |
| CatBoost, absolute loss | $71,477 | $72,992 | strong single model |
| CatBoost, tuned (16 trials on 2022 only) | $70,949 | $72,726 | better in both folds, kept |
| XGBoost, tuned (16 trials on 2022 only) | $71,550 | $74,501 | helps only inside the blend |

Tuning searched depth, learning rate, regularisation and sampling settings by random search on the 2022
fold, so the January–June 2023 fold stayed unseen for the check. LightGBM keeps its existing settings.
[Tuned settings](metrics/hybrid_improvement/tuned_settings.json) ·
[CatBoost trials](metrics/hybrid_improvement/tuning_catboost.csv) ·
[XGBoost trials](metrics/hybrid_improvement/tuning_xgboost.csv)

## Selected blend

An equal average of **tuned CatBoost, LightGBM and tuned XGBoost** had the lowest development MAE
among blends without the rejected relative target: $70,025 in 2022 and $71,662 in January–June 2023,
pooled $70,498 against $71,697 for the current blend. [All blends](metrics/hybrid_improvement/development_blends.csv)

| Final fit to June 2023, scored later | Current blend | Selected blend | Paired 95% interval of the change |
|---|---:|---:|---|
| 2024–25 test MAE (73,756 sales) | $81,578 | **$80,357** | −$1,414 to −$1,019 |
| 2024–25 median absolute percentage error | 13.75% | **13.40%** | |
| 2024–25 share within 10% | 38.35% | **39.29%** | |
| Partial-2026 MAE (16,396 sales) | $93,743 | **$93,086** | −$1,048 to −$367 |

Intervals come from the hybrid's calendar-month bootstrap. [All test blends](metrics/hybrid_improvement/test_blends.csv)

A CatBoost and LightGBM pair scored $80,030 on the test sales, but development preferred the
three-model blend ($70,498 against $70,907), so the pre-chosen blend stands.

## Served bundle

The selected blend was refitted through `src.models.hybrid --candidate Cat_LGBM_XGB_blend`, which skips
the development stage, takes its development score from the study table and then runs the hybrid's own
final fit, July–December 2023 interval calibration and replays. The refit reproduced the study's test
and drift MAE exactly.

| 2024–25 test sales (73,756) | Earlier hybrid | Selected blend |
|---|---:|---:|
| MAE, rolling history | $81,578 | **$80,357** |
| MAE, history frozen at June 2023 | $90,685 | **$90,166** |
| MAE, July–December 2023 sales withheld from history | $83,718 | **$82,460** |
| Coverage of the nominal 90% range | 89.69% | 89.56% |
| Median range width | $246,336 | $249,031 |

On partial-2026 sales the range covers 88.45% (earlier hybrid 88.63%). The app loads the bundle from
`artifacts/hybrid-v1`. [Evaluation](metrics/hybrid_blend/evaluation.csv) · [Paired differences](metrics/hybrid_blend/paired.csv)

The segment tables in [E_segment_medape.csv](metrics/E_segment_medape.csv) list the blend as
`Blend_rolling` next to the benchmark models. Its median percentage error is the lowest in the middle 90%
of prices (12.6%), the top 1–5% (13.5%) and the top 1% (16.8%). In the cheapest 5% it is 86%, against
71% for XGBoost, so the blend over-values the cheapest sales more than the single models do.

## Not tried

Tabular foundation models such as TabPFN trail tuned gradient boosting beyond tens of thousands of
rows, and this fit uses 396,105 sales. The hybrid's comparable-sales features were already tested and
did not help.
