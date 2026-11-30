# Full run results digest

## Test period 2024–2025

Final fit: 119,110 rows from sampled 2015–2022 plus January–June 2023.

| model                |         MAE |        RMSE |     R2 |   MedAPE |   within_10pct |   log_RMSE |   log_R2 |   bottom10_MedAPE |   top5_MedAPE |   top1_MedAPE |      top1_MAE |   fit_s |   median_ratio |    COD |   PRD |    PRB |
|:---------------------|------------:|------------:|-------:|---------:|---------------:|-----------:|---------:|------------------:|--------------:|--------------:|--------------:|--------:|---------------:|-------:|------:|-------:|
| HistGradientBoosting |  94,616.761 | 233,608.308 |  0.764 |    0.165 |          0.319 |      0.366 |    0.772 |             0.478 |         0.176 |         0.227 |   937,897.013 | 206.813 |          0.916 | 28.271 | 1.133 | -0.158 |
| LightGBM             |  94,841.509 | 233,086.062 |  0.765 |    0.166 |          0.315 |      0.365 |    0.773 |             0.466 |         0.179 |         0.219 |   920,471.900 |  66.183 |          0.913 | 28.169 | 1.132 | -0.158 |
| XGBoost              |  95,812.523 | 218,591.991 |  0.793 |    0.172 |          0.301 |      0.367 |    0.770 |             0.432 |         0.181 |         0.211 |   860,188.958 |  34.578 |          0.900 | 27.839 | 1.122 | -0.143 |
| CatBoost             |  96,417.852 | 216,970.368 |  0.796 |    0.174 |          0.296 |      0.375 |    0.760 |             0.422 |         0.179 |         0.218 |   867,431.335 |  38.364 |          0.900 | 28.023 | 1.113 | -0.133 |
| GradientBoosting     |  97,457.113 | 204,097.295 |  0.820 |    0.176 |          0.298 |      0.382 |    0.752 |             0.447 |         0.179 |         0.209 |   839,181.668 | 710.843 |          0.912 | 28.813 | 1.113 | -0.131 |
| RandomForest         | 104,079.350 | 247,856.827 |  0.734 |    0.185 |          0.277 |      0.387 |    0.744 |             0.417 |         0.222 |         0.288 | 1,087,852.669 | 327.806 |          0.888 | 29.120 | 1.133 | -0.151 |
| Ridge                | 108,664.616 | 221,270.185 |  0.788 |    0.194 |          0.268 |      0.400 |    0.727 |             0.490 |         0.234 |         0.284 | 1,035,688.450 |  16.005 |          0.899 | 30.877 | 1.129 | -0.153 |
| Lasso                | 108,768.426 | 219,741.587 |  0.791 |    0.195 |          0.267 |      0.402 |    0.725 |             0.478 |         0.232 |         0.290 | 1,035,065.667 |  77.409 |          0.898 | 30.836 | 1.127 | -0.150 |
| AdaBoost             | 109,477.272 | 248,102.050 |  0.734 |    0.198 |          0.267 |      0.474 |    0.616 |             0.444 |         0.211 |         0.264 | 1,023,209.666 | 494.646 |          0.926 | 31.763 | 1.124 | -0.123 |
| DecisionTree         | 112,456.133 | 271,767.902 |  0.680 |    0.192 |          0.274 |      0.412 |    0.710 |             0.513 |         0.249 |         0.333 | 1,215,182.194 |  36.521 |          0.923 | 32.367 | 1.151 | -0.160 |
| NbhdMedian           | 152,992.980 | 330,895.591 |  0.526 |    0.250 |          0.202 |      0.470 |    0.623 |             0.778 |         0.464 |         0.564 | 1,766,498.180 |   0.001 |          0.878 | 40.837 | 1.264 | -0.302 |
| OLS_core             | 194,951.279 | 369,886.349 |  0.408 |    0.313 |          0.174 |      0.582 |    0.422 |             2.396 |         0.378 |         0.408 | 1,427,247.234 |   0.251 |          1.144 | 61.396 | 1.420 | -0.501 |
| Median               | 263,011.986 | 521,625.014 | -0.178 |    0.412 |          0.112 |      0.813 |   -0.126 |             1.941 |         0.839 |         0.904 | 2,965,205.921 |   0.002 |          0.752 | 77.681 | 1.866 | -1.804 |

Models beating the neighbourhood-median baseline (MAE $152,993): HistGradientBoosting, LightGBM, XGBoost, CatBoost, GradientBoosting, RandomForest, Ridge, Lasso, AdaBoost, DecisionTree

## MedAPE by period (train in-sample → later periods)

| model                |   train_insample |   val_2023 |   test |   drift_2026 |
|:---------------------|-----------------:|-----------:|-------:|-------------:|
| HistGradientBoosting |            0.099 |      0.140 |  0.165 |        0.197 |
| LightGBM             |            0.093 |      0.139 |  0.166 |        0.201 |
| XGBoost              |            0.086 |      0.141 |  0.172 |        0.207 |
| CatBoost             |            0.133 |      0.148 |  0.174 |        0.211 |
| GradientBoosting     |            0.150 |      0.153 |  0.176 |        0.207 |
| RandomForest         |            0.102 |      0.159 |  0.185 |        0.221 |
| Ridge                |            0.187 |      0.173 |  0.194 |        0.189 |
| Lasso                |            0.189 |      0.174 |  0.195 |        0.204 |
| AdaBoost             |            0.202 |      0.187 |  0.198 |        0.218 |
| DecisionTree         |            0.180 |      0.183 |  0.192 |        0.219 |
| NbhdMedian           |            0.245 |      0.235 |  0.250 |        0.272 |
| OLS_core             |            0.338 |      0.317 |  0.313 |        0.325 |
| Median               |            0.431 |      0.403 |  0.412 |        0.447 |

## PCA
257 transformed inputs; 77 components explain 95% of variance.

| model                | pca      |   n_inputs |         MAE |   MedAPE |    R2 |   fit_s |
|:---------------------|:---------|-----------:|------------:|---------:|------:|--------:|
| Ridge                | none     |        257 |  92,128.592 |    0.173 | 0.431 |  12.347 |
| Ridge                | PCA(95%) |         77 |  97,378.916 |    0.184 | 0.415 |  11.821 |
| DecisionTree         | none     |        257 |  97,000.338 |    0.183 | 0.769 |  24.968 |
| DecisionTree         | PCA(95%) |         77 | 119,934.400 |    0.225 | 0.646 |  25.719 |
| RandomForest         | none     |        257 |  81,814.132 |    0.159 | 0.832 | 253.211 |
| RandomForest         | PCA(95%) |         77 |  95,924.031 |    0.189 | 0.756 | 190.686 |
| HistGradientBoosting | none     |        257 |  75,497.033 |    0.140 | 0.852 | 233.719 |
| HistGradientBoosting | PCA(95%) |         77 |  90,438.378 |    0.173 | 0.784 | 113.908 |
| XGBoost              | none     |        257 |  74,608.293 |    0.141 | 0.863 |  24.371 |
| XGBoost              | PCA(95%) |         77 |  90,551.772 |    0.175 | 0.782 |  30.339 |
| LightGBM             | none     |        257 |  74,545.694 |    0.139 | 0.857 |  59.535 |
| LightGBM             | PCA(95%) |         77 |  90,071.138 |    0.169 | 0.780 |  55.539 |
| CatBoost             | none     |        257 |  76,135.412 |    0.148 | 0.858 |  31.101 |
| CatBoost             | PCA(95%) |         77 |  90,988.477 |    0.183 | 0.784 |  31.967 |

## Imputation strategies (validation)

| imputer           | model    |        MAE |   MedAPE |    R2 |   fit_s |
|:------------------|:---------|-----------:|---------:|------:|--------:|
| median            | Ridge    | 92,567.435 |    0.173 | 0.436 |  11.871 |
| median            | LightGBM | 76,387.436 |    0.147 | 0.858 |  25.275 |
| iterative         | Ridge    | 93,797.864 |    0.182 | 0.579 |  84.781 |
| iterative         | LightGBM | 77,179.455 |    0.150 | 0.857 | 100.210 |
| none (native NaN) | LightGBM | 76,477.691 |    0.148 | 0.859 |  25.735 |

LightGBM: the lowest validation MAE came from median ($76,387, 25.3 s to fit). Median imputation gave $76,387 in 25.3 s.

Ridge: the lowest validation MAE came from median ($92,567, 11.9 s to fit). Median imputation gave $92,567 in 11.9 s.

The common benchmark uses training medians, explicit indicators for key missing fields and categorical missing levels. This keeps the inputs comparable for PCA, linear models and trees, and avoids iterative regression during app inference. The median baselines use their own fallback rules.

## Development walk-forward (fit on earlier years, score on year Y)

|   test_year |   LightGBM |   NbhdMedian |   RandomForest |   Ridge |
|------------:|-----------:|-------------:|---------------:|--------:|
|        2018 |      0.164 |        0.251 |          0.171 |   0.220 |
|        2019 |      0.162 |        0.247 |          0.169 |   0.196 |
|        2020 |      0.157 |        0.233 |          0.158 |   0.191 |
|        2021 |      0.158 |        0.236 |          0.165 |   0.206 |
|        2022 |      0.151 |        0.232 |          0.158 |   0.171 |

## Spatial generalisation (5-fold GroupKFold by township, training period)

Each fold rebuilds price history from fitting rows and excludes any fitting sale whose parcel appears in validation. The table gives the unweighted mean of each fold metric.

| model                     |         MAE |   MedAPE |     R2 |
|:--------------------------|------------:|---------:|-------:|
| LightGBM_no_local_history |  92,407.967 |    0.244 |  0.683 |
| LightGBM                  |  99,658.086 |    0.246 |  0.636 |
| Ridge_no_local_history    | 115,031.326 |    0.288 |  0.576 |
| Ridge                     | 116,758.888 |    0.259 |  0.529 |
| CountyMedian              | 193,916.563 |    0.465 | -0.092 |

## Price-band classification (test)

The threshold is the 75th percentile of final fitting prices. PR_AUC is average precision. Test prevalence is the constant-score reference for average precision.

| model                | approach                |   threshold_usd |   test_prevalence |   precision |   recall |    F1 |   PR_AUC |
|:---------------------|:------------------------|----------------:|------------------:|------------:|---------:|------:|---------:|
| HistGradientBoosting | derived_from_regression |      412500.000 |             0.394 |       0.929 |    0.781 | 0.848 |    0.947 |
| LightGBM             | derived_from_regression |      412500.000 |             0.394 |       0.931 |    0.778 | 0.848 |    0.947 |
| Logistic             | direct_classifier       |      412500.000 |             0.394 |       0.903 |    0.797 | 0.847 |    0.941 |
| CatBoost             | derived_from_regression |      412500.000 |             0.394 |       0.930 |    0.776 | 0.846 |    0.946 |
| XGBoost              | derived_from_regression |      412500.000 |             0.394 |       0.935 |    0.771 | 0.845 |    0.948 |
| GradientBoosting     | derived_from_regression |      412500.000 |             0.394 |       0.918 |    0.781 | 0.844 |    0.943 |
| LightGBM             | direct_classifier       |      412500.000 |             0.394 |       0.933 |    0.770 | 0.843 |    0.951 |
| XGBoost              | direct_classifier       |      412500.000 |             0.394 |       0.928 |    0.772 | 0.843 |    0.950 |
| Ridge                | derived_from_regression |      412500.000 |             0.394 |       0.912 |    0.773 | 0.837 |    0.936 |
| Lasso                | derived_from_regression |      412500.000 |             0.394 |       0.911 |    0.772 | 0.836 |    0.936 |
| RandomForest         | derived_from_regression |      412500.000 |             0.394 |       0.929 |    0.758 | 0.835 |    0.940 |
| RandomForest         | direct_classifier       |      412500.000 |             0.394 |       0.934 |    0.747 | 0.830 |    0.944 |
| AdaBoost             | derived_from_regression |      412500.000 |             0.394 |       0.885 |    0.777 | 0.828 |    0.925 |
| DecisionTree         | derived_from_regression |      412500.000 |             0.394 |       0.903 |    0.759 | 0.825 |    0.928 |
| DecisionTree         | direct_classifier       |      412500.000 |             0.394 |       0.917 |    0.721 | 0.807 |    0.917 |
| NbhdMedian           | derived_from_regression |      412500.000 |             0.394 |       0.863 |    0.635 | 0.731 |    0.870 |
| OLS_core             | derived_from_regression |      412500.000 |             0.394 |       0.664 |    0.788 | 0.721 |    0.791 |
| Median               | derived_from_regression |      412500.000 |             0.394 |       0.000 |    0.000 | 0.000 |    0.394 |

### Direct-classifier efficiency

| model        |   fit_s |   predict_ms_per_1k |   size_mb |    F1 |   PR_AUC |
|:-------------|--------:|--------------------:|----------:|------:|---------:|
| Logistic     |  26.274 |              16.906 |     0.026 | 0.847 |    0.941 |
| DecisionTree |  49.104 |              18.533 |     0.061 | 0.807 |    0.917 |
| RandomForest | 560.272 |              48.244 |    19.886 | 0.830 |    0.944 |
| XGBoost      |  20.425 |              28.491 |     3.195 | 0.843 |    0.950 |
| LightGBM     |  71.597 |             115.952 |     6.315 | 0.843 |    0.951 |

The fastest direct classifier to fit (XGBoost, 20.43 s) scored 0.950 average precision. The highest observed test average precision was 0.951 for LightGBM (71.60 s fit, 115.95 ms per 1,000 rows).

### Price-band error rate by observed price segment

|                                                     |   bottom 5% |   middle 90% |   top 5% |
|:----------------------------------------------------|------------:|-------------:|---------:|
| ('derived_from_regression', 'AdaBoost')             |       0.008 |        0.141 |    0.001 |
| ('derived_from_regression', 'CatBoost')             |       0.006 |        0.123 |    0.003 |
| ('derived_from_regression', 'DecisionTree')         |       0.006 |        0.141 |    0.002 |
| ('derived_from_regression', 'GradientBoosting')     |       0.006 |        0.126 |    0.004 |
| ('derived_from_regression', 'HistGradientBoosting') |       0.006 |        0.122 |    0.004 |
| ('derived_from_regression', 'Lasso')                |       0.006 |        0.132 |    0.004 |
| ('derived_from_regression', 'LightGBM')             |       0.006 |        0.122 |    0.005 |
| ('derived_from_regression', 'Median')               |       0.000 |        0.382 |    1.000 |
| ('derived_from_regression', 'NbhdMedian')           |       0.009 |        0.202 |    0.025 |
| ('derived_from_regression', 'OLS_core')             |       0.136 |        0.259 |    0.014 |
| ('derived_from_regression', 'RandomForest')         |       0.007 |        0.131 |    0.003 |
| ('derived_from_regression', 'Ridge')                |       0.006 |        0.132 |    0.004 |
| ('derived_from_regression', 'XGBoost')              |       0.006 |        0.123 |    0.004 |
| ('direct_classifier', 'DecisionTree')               |       0.006 |        0.150 |    0.006 |
| ('direct_classifier', 'LightGBM')                   |       0.006 |        0.125 |    0.004 |
| ('direct_classifier', 'Logistic')                   |       0.008 |        0.126 |    0.002 |
| ('direct_classifier', 'RandomForest')               |       0.006 |        0.133 |    0.004 |
| ('direct_classifier', 'XGBoost')                    |       0.006 |        0.125 |    0.005 |

For the highest observed prices these errors are missed positives. For the lowest prices they are false positives when below the fitting threshold. The segment CSV includes the four confusion counts for every model.

## Efficiency

| model                |   fit_s |   predict_ms_per_1k |   size_mb |    test_MAE |   test_MedAPE |
|:---------------------|--------:|--------------------:|----------:|------------:|--------------:|
| Median               |   0.002 |               0.003 |     0.000 | 263,011.986 |         0.412 |
| NbhdMedian           |   0.001 |               0.017 |     0.000 | 152,992.980 |         0.250 |
| OLS_core             |   0.251 |               0.463 |     0.003 | 194,951.279 |         0.313 |
| Ridge                |  16.005 |              22.439 |     0.026 | 108,664.616 |         0.194 |
| Lasso                |  77.409 |              21.096 |     0.025 | 108,768.426 |         0.195 |
| DecisionTree         |  36.521 |              20.332 |     0.064 | 112,456.133 |         0.192 |
| RandomForest         | 327.806 |              50.383 |   124.182 | 104,079.350 |         0.185 |
| AdaBoost             | 494.646 |             100.566 |     0.785 | 109,477.272 |         0.198 |
| GradientBoosting     | 710.843 |              48.572 |     0.849 |  97,457.113 |         0.176 |
| HistGradientBoosting | 206.813 |             130.104 |     5.394 |  94,616.761 |         0.165 |
| XGBoost              |  34.578 |              27.504 |     5.363 |  95,812.523 |         0.172 |
| LightGBM             |  66.183 |              89.302 |     3.723 |  94,841.509 |         0.166 |
| CatBoost             |  38.364 |              20.271 |     1.783 |  96,417.852 |         0.174 |

Run host: Windows AMD64, 12 visible logical CPUs. GPU-enabled estimators are XGBoost and CatBoost when the CUDA probe passes.

The validation-selected LightGBM took 66.18 s to fit and 89.30 ms per 1,000 test rows. The fastest fit (NbhdMedian) gave test MAE $152,993 versus $94,842. Timings include preprocessing, exclude disk I/O, and measure batched predictions. Size is the compressed fitted pipeline in decimal MB.

## High-value sales and segment errors

On the high-value actual-versus-predicted plot, points below the diagonal have underpredicted prices. A median predicted/actual ratio below one indicates the same direction for a typical sale in this segment. Conditioning on high observed prices can itself produce apparent underprediction. The `Blend_rolling` row comes from an earlier fit of the blend; final-model segment results are in `reports/metrics/served_segment_errors.csv`.

| model                |   n |   median_ratio |   within_10pct |
|:---------------------|----:|---------------:|---------------:|
| Median               | 758 |          0.096 |          0.000 |
| NbhdMedian           | 758 |          0.436 |          0.041 |
| OLS_core             | 758 |          0.613 |          0.074 |
| Ridge                | 758 |          0.732 |          0.119 |
| Lasso                | 758 |          0.727 |          0.115 |
| DecisionTree         | 758 |          0.670 |          0.107 |
| RandomForest         | 758 |          0.713 |          0.123 |
| AdaBoost             | 758 |          0.744 |          0.178 |
| GradientBoosting     | 758 |          0.812 |          0.210 |
| HistGradientBoosting | 758 |          0.778 |          0.195 |
| XGBoost              | 758 |          0.798 |          0.214 |
| LightGBM             | 758 |          0.788 |          0.199 |
| CatBoost             | 758 |          0.792 |          0.219 |
| Blend_rolling        | 758 |          0.849 |          0.301 |

For Median, the median predicted-to-observed price ratio in the luxury tail was 0.10, and 0.0% of predictions were within 10% of the observed price.

For LightGBM, the median predicted-to-observed price ratio in the luxury tail was 0.79, and 19.9% of predictions were within 10% of the observed price.

For LightGBM, multi-family (2-6 units) had the largest median percentage error among property_type groups with at least 30 observations (22.0%, n=11,369).

For LightGBM, distress proxy (judicial/sheriff/special warranty) had the largest median percentage error among sale_type groups with at least 30 observations (27.4%, n=5,794).

For LightGBM, 2025.0 had the largest median percentage error among sale_year groups with at least 30 observations (17.8%, n=37,406).

For LightGBM, 14 had the largest median percentage error among township_code groups with at least 30 observations (33.8%, n=299).

Differences by place or deed type can reflect market composition, condition and the age of comparable sales. These observational comparisons cannot isolate their causes.