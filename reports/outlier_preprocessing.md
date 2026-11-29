# Outlier preprocessing audit

## Data-quality rules

- Verify that sale dates and finite recorded prices are valid, and that normalized parcel IDs have
  14 digits. Exclude assessor-flagged nominal transfers along with the existing duplicate,
  deed-type, multi-parcel and vacant-land screens.
- Keep sales in the price tails and flag them using the 0.1% and 99.9% sale-price quantiles fitted
  on the configured training years. These flags support the EDA and error analysis.
- Treat a bedroom count above the total room count as an inconsistent pair. Mark both measurements
  missing before deriving rates like bedrooms per room. Retain the transaction and other property
  fields. The model pipeline imputes the missing inputs from its fitting data.
- Continue masking individual measurements outside the documented bounds and invalid coordinate
  pairs. Preserve the transaction as long as it passes the transaction screens.

[County sale metadata](https://catalog.data.gov/dataset/assessor-parcel-sales) and
[improvement characteristic metadata](https://datacatalog.cookcountyil.gov/d/x54s-btds).

## Verified rebuild

The final joined tables contain **547,810** sales, down from 548,274. The 464 excluded records
were all county-flagged transfers recorded at exactly $10,000. The two rebuilt model tables
contain **504,953** unique transactions and **137** benchmark predictors. The cleaning report
records **94** inconsistent room-count pairs treated as missing. A row-level comparison confirmed
that every other sale from the prior model tables was retained.

The staged inputs are under `artifacts/hybrid-v1/preprocessing-v2` and come from the full
raw-file rebuild. An independent rebuild reusing verified parcel joins matched both model tables
on sale IDs, sale prices, core property fields, checked market-history values and price-tail flags.
The predictor inventory also matched. One neighborhood mean differed at floating-point precision
with a maximum absolute difference below 0.00000000000001 in log-price units.
The staged manifest records file fingerprints and cohort counts. See the [cleaning funnel](cleaning_funnel.md).

## Matched comparison

The experiment starts from the archived prepared tables. It samples the same 65,000 eligible
starting rows for each policy in each fold. A fitting sale must be more than 90 days old at
the start of its scoring period. Each variant trains the same absolute-loss LightGBM over 420 trees. The screening
variants remove the selected source rows from both training and as-of market history. The
experimental price-tail variant trims the bottom and top 0.5% of fitting labels using cutoffs
learned on the eligible training periods. It uses the ordinary market history. Every policy
scores the same sale IDs and actual prices.

The two evaluation periods are October-December 2022 and January-June 2023. This is a controlled
screening experiment with one of the blend members.

| Preparation used for fitting | Q4 2022 MAE | H1 2023 MAE | Cheapest 5% MedAPE, Q4 / H1 |
|---|---:|---:|---:|
| Previous preprocessing | $76,631 | $76,699 | 146.69% / 129.67% |
| County nominal-transfer flag only | $76,346 | $77,137 | 149.92% / 132.41% |
| Nominal plus court/foreclosure deed screening | $76,831 | $77,720 | 151.05% / 137.22% |
| Trim 0.5% at each end of the training price distribution | $77,077 | $79,933 | 146.54% / 133.53% |
| Verified cleanup with room-count validation | $76,055 | $76,973 | 142.29% / 128.08% |

[Matched results](metrics/preprocessing_comparison.csv). The verified cleanup helped the
lowest-price segment in both folds. Overall improvements varied by fold. Broad price trimming and
court/foreclosure exclusions increased overall MAE in both folds, so neither is a default rule.
The rebuilt tables apply the verified data-quality fixes. The released three-model blend continues
to use its existing evaluated bundle.

Reproduce the experiment on the archived joined and prepared tables with
`python -m research_notes.preprocessing_study --threads 7`. Run the standard
`python -m src.pipeline --only build_dataset,features` against the raw sources to rebuild the dataset.

## Tutorial 2 IQR sensitivity check

We compared the verified cleanup with and without the tutorial's 1.5-IQR capping rule for
building and land area. The fences were fitted on each fold's training measurements after
faulty values were masked. The same fences were applied to its validation inputs, and
area-based ratios and logs were recomputed. Price labels, model settings, comparable-sale
history and the scoring cohort were identical between the two runs.

| Validation period | MAE, cleanup | MAE, with area caps | Cheapest 5% MedAPE, cleanup / caps | Top 1% MAE, cleanup / caps |
|---|---:|---:|---:|---:|
| Q4 2022 (8,912 sales) | $76,055 | $76,327 | 142.29% / 143.48% | $726,997 / $731,200 |
| H1 2023 (19,110 sales) | $76,973 | $77,232 | 128.08% / 132.02% | $672,731 / $703,648 |

The caps changed an area measurement on 800 and 1,715 validation sales, about 9% of each
cohort. Overall MAE, cheapest-segment MedAPE and top-1% MAE rose in both periods. We retain
credible areas within the documented property bounds. The IQR fences are a sensitivity check.
[Fold measurements](metrics/iqr_area_comparison.csv) and
[Tutorial 2, notebook section 4](https://learn.iiitb.net/mod/folder/view.php?id=18262).

```powershell
python -m research_notes.preprocessing_study --policies verified_cleanup verified_cleanup_iqr --output reports/metrics/iqr_area_comparison.csv
```
