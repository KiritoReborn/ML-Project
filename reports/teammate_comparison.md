# Why PR #4 scored better on the 2024–25 sales

This retrospective comparison uses teammate commit `b340efd` and serving run `4e290ae8421d4f3aa4cf75aace4d15e4`. Matching the prepared test tables by sale ID confirmed identical 73,756 unique transactions and dollar targets.

| Fitted model | Test features | Dollar MAE | Median absolute percentage error |
|---|---|---:|---:|
| Our 106-input LightGBM | Our prepared table | $93,150 | 16.14% |
| Same saved pipeline and smearing factor | Our table with the teammate's market-history columns substituted by sale ID | $89,711 | 15.23% |
| Same saved pipeline and smearing factor | All 106 inputs from the teammate's table | $89,711 | 15.23% |
| Teammate's LightGBM | Teammate's reported benchmark | $88,100 | 15.3% |
| Teammate's XGBoost | Teammate's reported benchmark | $87,818 | 15.3% |

To reproduce the substitution, read both test Parquets filtered to sale years 2024 and 2025, sort by sale ID, and assert unique identical IDs and prices. Use the saved pipeline's feature order, convert its categorical inputs to strings with the training missing-value convention, and replace only columns classified as `market_history` in the registry. Score the same pipeline on each matrix with `exp(predicted_log_price) * smear`. The diagnostic changes inputs after training. It does not select a configuration or update the serving model.

The market-history substitution reduced MAE by $3,439, approximately 65% of the observed $5,332 gap to XGBoost. Both pipelines use lagged sales. PR #4 allows history through December 2023. Our final table freezes history in June 2023 and reserves July–December for interval calibration. The substitution measures the combined effect of the prepared history values. It does not isolate the cutoff from other implementation differences within those columns.

The teammate's LightGBM training metrics record 238,501 fit sales, versus 119,110 in ours. Even using the same model family leaves a $1,611 MAE gap after the history substitution. Separating training volume, recency, predictor set, loss, hyperparameters and their interactions would require matched refits on development folds. Each branch's current results describe its own protocol.
