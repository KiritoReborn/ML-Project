# Final model selection

Keep the equal-weight blend of **encoded CatBoost, LightGBM and XGBoost** for the default
valuation. Its trees were fitted on 396,105 transactions through June 2023. The app uses market
history available at each valuation date with a 90-day publication lag. For complete basic forms
without a PIN, retain the existing form-adjusted estimate and its calibrated range.

This study compares two changes to the Cook County sale-price blend: replacing its encoded CatBoost
member with native categorical CatBoost, and applying a learned correction to low predicted prices.
The candidates predict the same sale price on the same transactions. The registry replay uses
complete historical property records. The separate form replay uses the seven measurements entered
in Streamlit, omits the parcel PIN, and applies the existing form adjustment to each candidate.

## Selection protocol

1. Fit models on up to 100,000 stratified fitting sales per chronological fold. Eligible fitting
   sales were at least 90 days old at the start of the scoring period. Use the same 102 predictors
   and identical CatBoost tree settings. The encoded member uses the current median imputation,
   one-hot encoding and frequency encoding. The native member uses CatBoost's own categorical
   and numerical missing-value handling. Compare rolling history to history frozen at each fold boundary.
2. Learn the correction from 2021 out-of-fold log residuals whose sales were available by the start
   of 2022. Use only prediction-time features to apply it. Choose its strength and predicted-price
   threshold on January-March 2022. The correction fades to zero by that threshold. The cheapest
   5% in the tables are defined by actual sale price within each cohort for evaluation.
3. Lock the choice on October-December 2022 and January-June 2023. A native blend must lower MAE
   on both folds while keeping RMSE within 2%, top-1% price MAE within 1%, and cheapest-5% MedAPE
   within 1 percentage point of the existing blend. A correction must reduce cheapest-5% MedAPE by
   at least 1 point on each fold, keep MAE within 0.75% and meet the same RMSE and top-1% guards.
   Rank eligible choices by pooled dollar MAE, including the unchanged blend.
4. Check geographic generalization with townships held out of the fitting rows and market history.
   Also exclude all matching parcel IDs from the geographic holdout's fitting data and history.
   This is a diagnostic for the two standalone CatBoost models.
5. Refit the native CatBoost comparison on the 396,105 original fitting sales, keeping the saved
   LightGBM and XGBoost members. Confirm the locked choice on 2024-25 and partial 2026, including the
   basic form for the rolling model. These periods had already been examined in earlier studies.
   The paired intervals resample calendar months of sale.

The main decision metric is dollar MAE. The study reports RMSE, R², MedAPE and low- and high-price
segment errors. It extends the regression comparison in the
[Topic 7 rubric review](../docs/topic7_rubric_review.md). The rubric benchmark and its baselines
remain available there.

## Locked development results

| Rolling-history model | 2022 Q4 MAE | 2023 H1 MAE | Pooled MAE | Cheapest-5% MedAPE, Q4 / H1 |
|---|---:|---:|---:|---:|
| Current encoded CatBoost blend | $74,027 | $73,784 | $73,862 | 131.91% / 119.47% |
| Native CatBoost blend | $73,826 | $73,762 | $73,782 | 130.75% / 119.56% |
| Current blend with cheap-home correction | $74,133 | $73,711 | $73,845 | 123.38% / 109.41% |

Native CatBoost was nominated under both history policies. The correction used a $400,000
predicted-price cutoff and 0.5 strength in both policies. The cheapest segment improved in the
two locked periods, with a $17 reduction in pooled rolling-history MAE.

In the geographic diagnostic, the standalone encoded and native CatBoost members scored $145,682
and $218,807 MAE respectively on the same 3,153 sales in eight held-out townships. This comparison
measures each member separately. [Locked fold metrics](metrics/final_model_selection/locked_folds.csv)
and [geographic holdout](metrics/final_model_selection/cold_townships.csv).

## Later-period replay

| Model, rolling history | Registry MAE, 2024-25 | Registry MAE, partial 2026 | Basic form MAE, 2024-25 | Basic form MAE, partial 2026 |
|---|---:|---:|---:|---:|
| Selected encoded CatBoost blend | **$80,493** | **$92,831** | **$99,873** | **$113,574** |
| Native CatBoost blend | $80,618 | $93,598 | $100,115 | $113,940 |
| Encoded blend with cheap-home correction | $80,430 | $92,744 | $100,240 | $113,917 |

The registry covers 73,756 sales in 2024-25 and 16,396 from January 1 through September 14, 2026.
The form replay covers 73,507 and 16,305 eligible sales respectively. The native blend, nominated
before the replay, failed its MAE guard in all six combinations of input scenario and period.
For the rolling registry, its MAE increased by $124 in 2024-25 (95% paired interval $15 to $230)
and $767 in partial 2026 ($556 to $953). The frozen-history replay also selected the encoded blend.

The selected blend's rolling registry MAE, RMSE, R² and MedAPE in 2024-25 were $80,493, $189,009,
0.8454 and 13.42%, respectively. The nominal 90% range covered 89.63% of these sales. The test
valuation errors near the bottom of the market remain large. For the cheapest 5% of registry
sales, MedAPE was 85.77% and the blend overpredicted 94.43% of these properties.

The correction reduced that segment's 2024-25 MedAPE to 76.71% and reduced overprediction to 91.59%.
Overall rolling registry MAE fell by $64, with a 95% paired interval of $39 to $87 lower. The
correction improved the cheapest segment in each later scenario, while raising overall basic-form
MAE by $367 in 2024-25 and $343 in partial 2026. These trade-offs support keeping it as a candidate
for complete registry inputs on a fresh evaluation period. Under the preset selection rule, the
existing blend stays in use when the nominated candidate fails the replay.

The replay reproduced the saved registry predictions and the existing form-adjusted MAE on the
same transactions. It used hybrid snapshot 2026-11-25, bundle ID
`607ab831d14044ae83ffc7217bdea7af`, with the audited code based on GitHub main `6149a6c`.
The new fits ran locally after the Kaggle API hostname failed to resolve.
[Replay results and paired intervals](metrics/final_model_selection/retrospective.csv)
and [selection record](metrics/final_model_selection/decision.json).

## Reproduction

Use the verified hybrid and form bundles and their prepared fitting tables. Training outputs stay
in the ignored artifact directory. Use a fresh output directory to compare a different dataset or
fold sample.

```powershell
python -m research_notes.final_candidate_study --threads 7
python -m research_notes.final_candidate_study --threads 6 --fit-native artifacts/hybrid-v1/final-study/full_native.joblib
python -m research_notes.final_candidate_study --threads 6 --replay artifacts/hybrid-v1/final-study/full_native.joblib
```
