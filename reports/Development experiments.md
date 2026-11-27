# Cook County development experiments

**Agent** Codex worker, GPT-6 family. The Orca dispatch record does not expose the exact model variant or reasoning effort.

## Development protocol

| Cutoff | Fitting years | Fitting sales | Evaluation | Evaluation sales |
|---|---|---:|---|---:|
| 2020-12-31 | 2015–2020 | 100,000 | 2021 H1–2022 H2 | 96,960 |
| 2019-12-31 | 2015–2019 | 100,000 | 2020 H1–2021 H2 | 98,259 |

The experiment passes `sale_date < 2023-01-01` to PyArrow inside `engineer.base_table(verbose=False)` and checks returned dates immediately. The joined file has a single physical Parquet row group spanning multiple years. The predicate filters the table returned to the feature code, so all feature construction, sampling, fitting and scoring use development rows. The 2014 sales serve as history warm-up. Both folds use the repository's stratified sample by year, township, property group and price decile. The folds share 2021 evaluation sales and differ in history cutoffs, so the earlier fold checks sensitivity to the training date without providing an independent replication.

`engineer.market_features` builds neighbourhood and township statistics from months `[m-13, m-2]`, with `m` capped at the last training-history month plus two. The same-PIN lookup uses only training-history sales at least 30 days old. January after the cutoff still respects the publication proxy of a two-month window lag. The next month brings December into the window, which then carries forward. The same rules govern new local features. Sale availability is still approximated by recorded transaction dates, and the pre-existing parcel, assessor-year and proximity caveats in the [leakage audit](leakage_audit.md) apply.

All variants use the same registry feature names and the same sample within each fold. The shared registry was produced for the existing project development window. Numeric medians, one-hot levels, high-cardinality frequencies and native-category vocabularies were fit on each fold's sampled training rows. The local FRED macro columns were excluded from every fit because those observations can be revised. The HPI experiment uses a separate table of original release values. The matched baseline scores differ from the earlier coordinator run (18.0% MdAPE and 28.3% within 10%), which used its then-current feature setup with the local macro columns. Each experiment is compared with the matched baseline below. [Federal Reserve documentation on revisions and real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html).

All LightGBM fits used 800 trees, learning rate 0.05, 127 leaves, row subsampling 0.8 every iteration, column subsampling 0.7, the default remaining estimator settings, and six threads. The two-model variant uses seeds 42 and 43. Other models use seed 42. Every single model starts from a log-price target and applies the coordinator's training-sample smearing rule `mean(exp(log_target - fitted_log_target))`. For HPI offsets the same rule operates in index-adjusted log space and predictions are re-inflated before dollar scoring. MAE is the mean absolute dollar error. MdAPE is the median of `100 × abs(error) / observed price`. Within 10% counts absolute percentage errors at or below 10%.

## Ranked results

Ranked by dollar MAE on the 2020 cutoff. Each cell shows dollar MAE / MdAPE / within 10%. Fit time includes training and matrix preprocessing, including transformation of evaluation predictors. It excludes market-table construction, extra feature construction, smearing and prediction.

| Rank | Method | 2020 cutoff | 2019 cutoff | Fit seconds 2020 / 2019 |
|---:|---|---:|---:|---:|
| 1 | Published Chicago HPI offset | $78,026 / 15.33% / 35.36% | $71,717 / 15.73% / 34.05% | 19.5 / 15.3 |
| 2 | Published HPI frozen at cutoff | $78,038 / 15.69% / 33.83% | $76,494 / 17.52% / 30.20% | 13.8 / 14.5 |
| 3 | Cook County PPSF index offset | $78,504 / 15.74% / 33.70% | $75,969 / 17.28% / 30.64% | 14.8 / 14.2 |
| 4 | Absolute log loss | $79,600 / 15.83% / 32.81% | $72,544 / 15.78% / 33.75% | 18.2 / 18.1 |
| 5 | Huber log loss | $82,506 / 17.13% / 30.34% | $75,799 / 17.40% / 30.31% | 16.2 / 16.5 |
| 6 | Nearest comparable sales | $82,630 / 17.08% / 30.29% | $76,425 / 17.58% / 30.17% | 15.5 / 17.4 |
| 7 | Two-seed dollar average | $82,705 / 17.19% / 30.04% | $76,412 / 17.46% / 29.98% | 26.8 / 27.7 |
| 8 | Latest neighbourhood sale age | $82,805 / 17.09% / 30.37% | $76,506 / 17.46% / 30.00% | 15.0 / 16.2 |
| 9 | Native numeric NaNs | $82,885 / 17.23% / 30.05% | $76,488 / 17.51% / 30.08% | 17.0 / 16.4 |
| 10 | Squared log loss, seed 43 | $83,186 / 17.31% / 29.89% | $76,810 / 17.61% / 29.83% | 15.6 / 16.0 |
| 11 | Baseline, squared log loss | $83,216 / 17.27% / 29.94% | $77,038 / 17.58% / 29.73% | 15.4 / 16.0 |
| 12 | Native categories | $85,922 / 17.92% / 28.66% | $78,992 / 18.36% / 28.67% | 13.3 / 15.5 |

## Half-year results

### 2020 cutoff

Each cell shows dollar MAE / MdAPE / within 10%. Sale counts are shared by all methods.

| Method | 2021H1 (n=24,408) | 2021H2 (n=25,566) | 2022H1 (n=25,899) | 2022H2 (n=21,087) |
|---|---:|---:|---:|---:|
| Published Chicago HPI offset | $69,385 / 13.68% / 38.92% | $74,615 / 14.67% / 36.35% | $80,259 / 15.43% / 35.22% | $89,418 / 18.50% / 30.19% |
| Published HPI frozen at cutoff | $69,362 / 13.69% / 38.76% | $74,144 / 15.01% / 35.79% | $85,110 / 17.07% / 30.37% | $84,113 / 17.26% / 29.99% |
| Cook County PPSF index offset | $69,785 / 13.68% / 38.64% | $74,746 / 15.01% / 35.43% | $85,080 / 16.99% / 30.36% | $85,075 / 17.43% / 29.96% |
| Absolute log loss | $67,210 / 12.95% / 40.53% | $75,371 / 14.93% / 34.88% | $88,770 / 17.84% / 27.51% | $87,805 / 17.95% / 27.85% |
| Huber log loss | $70,157 / 14.16% / 37.31% | $78,009 / 16.23% / 31.88% | $92,080 / 19.08% / 25.63% | $90,492 / 19.28% / 26.17% |
| Nearest comparable sales | $70,060 / 14.06% / 37.57% | $78,063 / 16.15% / 31.95% | $92,510 / 19.04% / 25.28% | $90,583 / 19.15% / 26.00% |
| Two-seed dollar average | $70,086 / 14.10% / 36.93% | $78,198 / 16.30% / 31.76% | $92,709 / 19.29% / 25.45% | $90,491 / 19.24% / 25.60% |
| Latest neighbourhood sale age | $70,476 / 14.08% / 37.20% | $78,357 / 16.23% / 32.11% | $92,513 / 18.97% / 25.46% | $90,545 / 19.14% / 26.38% |
| Native numeric NaNs | $70,514 / 14.31% / 37.21% | $78,356 / 16.35% / 31.84% | $92,534 / 19.15% / 25.30% | $90,845 / 19.24% / 25.45% |
| Squared log loss, seed 43 | $70,766 / 14.35% / 36.79% | $78,989 / 16.43% / 31.40% | $92,797 / 19.30% / 25.45% | $90,848 / 19.32% / 25.53% |
| Baseline, squared log loss | $70,675 / 14.23% / 36.67% | $78,458 / 16.37% / 31.68% | $93,438 / 19.36% / 25.38% | $90,946 / 19.34% / 25.65% |
| Native categories | $73,073 / 14.90% / 35.41% | $80,824 / 16.79% / 30.85% | $96,429 / 20.19% / 23.58% | $94,070 / 20.12% / 24.40% |

### 2019 cutoff

Each cell shows dollar MAE / MdAPE / within 10%. Sale counts are shared by all methods.

| Method | 2020H1 (n=19,199) | 2020H2 (n=29,086) | 2021H1 (n=24,408) | 2021H2 (n=25,566) |
|---|---:|---:|---:|---:|
| Published Chicago HPI offset | $60,656 / 14.78% / 36.57% | $67,889 / 15.20% / 35.14% | $75,900 / 16.01% / 32.97% | $80,384 / 16.87% / 31.94% |
| Absolute log loss | $59,176 / 13.60% / 39.61% | $65,588 / 13.73% / 38.42% | $76,313 / 16.22% / 32.00% | $86,900 / 19.18% / 25.70% |
| Huber log loss | $60,050 / 14.34% / 37.12% | $67,660 / 15.28% / 34.75% | $81,004 / 18.21% / 27.84% | $91,917 / 21.42% / 22.52% |
| Cook County PPSF index offset | $60,666 / 14.54% / 36.81% | $68,114 / 15.28% / 34.73% | $80,651 / 17.99% / 28.76% | $91,927 / 21.15% / 23.16% |
| Two-seed dollar average | $59,799 / 14.36% / 36.96% | $68,239 / 15.42% / 34.23% | $81,912 / 18.39% / 27.54% | $92,936 / 21.55% / 22.25% |
| Nearest comparable sales | $60,436 / 14.69% / 36.66% | $68,452 / 15.53% / 34.36% | $81,684 / 18.45% / 27.98% | $92,481 / 21.55% / 22.62% |
| Native numeric NaNs | $60,341 / 14.65% / 36.64% | $68,326 / 15.43% / 34.26% | $81,833 / 18.44% / 27.90% | $92,798 / 21.42% / 22.46% |
| Published HPI frozen at cutoff | $60,656 / 14.78% / 36.57% | $68,255 / 15.32% / 34.76% | $82,090 / 18.38% / 27.84% | $92,419 / 21.36% / 22.48% |
| Latest neighbourhood sale age | $60,491 / 14.51% / 36.55% | $68,385 / 15.35% / 34.41% | $81,809 / 18.33% / 27.81% | $92,708 / 21.38% / 22.14% |
| Squared log loss, seed 43 | $60,328 / 14.58% / 36.83% | $68,732 / 15.53% / 34.10% | $82,048 / 18.49% / 27.40% | $93,377 / 21.66% / 22.04% |
| Baseline, squared log loss | $60,381 / 14.49% / 36.41% | $68,812 / 15.44% / 33.76% | $82,802 / 18.53% / 27.43% | $93,403 / 21.54% / 22.32% |
| Native categories | $62,213 / 15.33% / 35.00% | $70,325 / 16.11% / 33.09% | $84,590 / 19.37% / 26.43% | $96,108 / 22.41% / 21.04% |

## Method details and leakage risk

### Local feature tests

- **Latest neighbourhood sale age.** Calculate months from the valuation month to the latest recorded transaction month in the eligible neighbourhood window. Leave it missing if the neighbourhood has no eligible sale. It varies in training, whereas months since the fold's cutoff are zero for every training row. Risk is bounded by the recorded-date history rules.
- **Nearest comparable sales.** Build a spatial tree per eligible month window and property family (single-family or small multifamily). For homes with usable floor area, rank in approximate kilometres with an extra distance coordinate of `2 × log(building sqft)`. Use a spatial-only query when the subject's floor area is missing. Retrieve up to 32 candidates, exclude the subject PIN and sales more than 3 km away, then keep up to 12. With at least three candidates, supply count, median log price, median dollar price per sqft and median spatial distance. Missing PPSF observations are omitted from that median. The extra construction time is listed below. Candidate caps and fixed distances can omit usable matches, and the recorded dates do not establish when the assessor received the deeds. [Yousfi et al., comparable-sales method](https://link.springer.com/article/10.1007/s00168-019-00959-2).
- **Native missing values and categories.** Switch numeric median imputation to passthrough in one fit. In a separate fit, retain median imputation and replace one-hot/frequency encoding with unordered pandas categoricals. Learn the category vocabulary from the fit slice, preserve the existing missing token and let unknown labels follow LightGBM's missing branch. Entirely empty fitting columns are unsplittable. These changes add no sources or outcome history. [LightGBM advanced topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html).

### Price adjustment and models

- **Published index.** Use Chicago Case-Shiller NSA levels originally released by S&P. The table uses roughly semiannual issues through 2020 and quarterly issues in 2021–22, plus the November 2022 release. Carry each observation from the first of the month after publication. This conservative join leaves some newer publicly released information unused. The public index captures wider Chicago metro price movements and serves as an external macro series alongside fixed local history. The frozen sensitivity uses the last level available by the cutoff for every evaluation row. The full archived ALFRED download did not complete, so the pilot uses directly verified releases. [ALFRED series](https://alfred.stlouisfed.org/series?seid=CHXRNSA), [S&P November 2022 original release](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20221129-1458251/1458251_cshomeprice-release-1129.pdf).
- **Internal index.** Compute the weighted change in median log PPSF across township-by-property-family cells. Compare each eligible 12-month window with the January 2015 reference window, require 30 valid sales per cell in each window and use reference counts as fixed weights. Carry the final window forward. This proxy uses local sales only and inherits the recorded-date assumptions of existing comparables.
- **Robust losses and averaging.** Huber uses the LightGBM default alpha (0.9). Absolute loss uses `regression_l1`. Each uses the same preprocessing and smearing as the baseline. The blend averages the dollar predictions of two squared-log-loss fits with learner seeds 42 and 43. Equal weights are fixed before scoring. Leakage risk is low for these interventions because only the loss or model seed changes. [LightGBM parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html).

| Feature construction | 2020 cutoff | 2019 cutoff |
|---|---:|---:|
| Nearest comparable sales | 16.17 s | 13.60 s |
| Latest neighbourhood sale age | 1.33 s | 1.38 s |
| Cook County PPSF index offset | 6.23 s | 4.42 s |

## Recommendation

1. **Adopt absolute log loss as the drop-in LightGBM candidate.** Set `objective="regression_l1"` for the LightGBM fit and retain the recorded-date history cutoff, median/one-hot/frequency preprocessing, 800 trees, learning rate 0.05, 127 leaves and training-only smearing used here. MAE fell by $3,616 (4.35%) and $4,494 (5.83%) on the 2020 and 2019 cutoffs. It improved MAE, MdAPE and within-10% accuracy in every half-year of both folds. The loss acts on log price, while selection uses dollar MAE. Estimate the interval from the selected model's own later calibration predictions. [LightGBM objective reference](https://lightgbm.readthedocs.io/en/latest/Parameters.html#objective).
2. **Adopt the published-index offset once the training and serving paths can enforce the same release table.** The index variant had the lowest aggregate dollar MAE in both folds, down $5,190 (6.24%) and $5,321 (6.91%), and the highest within-10% rates. It slightly worsened dollar MAE and MdAPE in 2020 H1 and did best in later, faster-appreciating periods. For the tested behavior, store each Chicago Case-Shiller NSA issue's publication date and published level, make it effective the following month and forward-fill the latest eligible issue. Use `offset = log(index_level / 100)`, fit `log(sale_price) - offset`, and serve `exp(log_prediction + offset) * training_smear`. The production release feed should preserve vintages and the original effective dates, provide the same lookup in backtests and serving, and keep the local comparable history frozen. The sparse release schedule is part of this pilot. Confirm a complete monthly issue archive in a fresh development backtest before replacing that schedule. The combined HPI plus absolute-loss specification remains unmeasured. [S&P December 2020 original release](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20201229-1288159/1288159_cshomeprice-release-1229.pdf), [S&P September 2021 release](https://press.spglobal.com/2021-09-28-S-P-CoreLogic-Case-Shiller-Index-Reports-Record-High-19-7-Annual-Home-Price-Gain-In-July), [ALFRED vintage formats](https://alfred.stlouisfed.org/help/downloaddata).

Huber, staleness and numeric NaNs improved the aggregate metrics on both cutoffs, with smaller changes than the two leaders. Nearest comparables improved dollar MAE by about $590 and $610, while confirmation-fold MdAPE rose by 0.01 point. Native categories worsened all three aggregate metrics on both folds. The equal-weight two-seed blend improved dollar MAE by about $510 and $630 against the baseline, with roughly 1.7× the fit time and higher error than both leading single models. Keep these variants as development evidence.

## Reproduction

Run from the repository root in PowerShell.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -B 'research_notes/Best methods for house price prediction/development_experiment.py'
```

The script writes per-fold JSON lines to standard output and limits numerical libraries and LightGBM to six threads. It uses Python 3.13.7, LightGBM 4.7.0, pandas 3.1.1, scipy 1.18.1 and scikit-learn 1.9.1. The 21 original release values and their publisher URLs are in [the HPI release table](../research_notes/Best%20methods%20for%20house%20price%20prediction/chicago_hpi_releases.py). [Experiment script](../research_notes/Best%20methods%20for%20house%20price%20prediction/development_experiment.py).
