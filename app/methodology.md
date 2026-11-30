### Data
- **Sales:** County assessor *parcel sales* (recorded deeds), single-family and small multi-family
  classes (202–212, 234, 278, 295). Condominiums are out of scope.
- **Property details:** Assessor residential characteristics for the tax year of the sale.
- **Location:** Assessor parcel universe (coordinates, township, neighbourhood, school district, flood/noise
  layers) and parcel proximity table (distances to transit, the lakefront, roads, etc.).
- **Market context (benchmark only, not the served blend):** FRED – 30-year mortgage rate, regional Case-Shiller and FHFA house-price indices, county
  unemployment and Fed funds. Observation lags approximate availability, using the latest revisions.

### Cleaning
Sales below $10,000, non-warranty deeds (quit-claim, executor…), multi-parcel sales, duplicate recordings and
land-only sales are removed. Extreme prices and distressed sales (judicial / special-warranty deeds) are kept
and flagged. Screening can retain non-arm's-length transactions.

### Model
- Target: log(sale price). Fitted regressions use a smearing correction. Median baselines use their
  raw back-transformed predictions.
- Training uses historical sales from 2015–2022, with January–June 2023 used for validation.
  After model selection, the serving fit includes January–June 2023. Holdout results use 2024–25,
  with partial 2026 shown separately as a drift check. The app identifies the fit and flags quick runs.
- The hybrid study selects a model on pooled development MAE for 2022 and January–June 2023. The final
  fit and calibration are separate. The app uses the selected hybrid model when a verified full bundle
  is available, followed by the compact model and then the benchmark model as fallbacks.
- Hybrid history uses recorded sale dates plus the lag shown in Valuation as a proxy for when sales
  become available. Area summaries use completed months of estimated availability. An optional 14-digit
  parcel PIN lets the model look up an eligible prior sale. The bundle's snapshot and any selected
  freeze date limit the history available to the model.
- Earlier compact and benchmark models use market features frozen at June 30, 2023. Their scores and
  explanation charts are labelled by model. The FRED series above belong to earlier benchmark experiments.

### Final evaluation

The selected valuation blend gives equal weight to CatBoost, LightGBM and XGBoost. For the
coursework result, sale-derived history freezes at June 2023. On 73,756 test sales in 2024-25,
the frozen-history blend achieved **$90,218 MAE** and **16.10% median absolute percentage error**.
The app uses rolling market history with a 90-day availability assumption. That deployment scenario
recorded **$80,493 MAE** and **13.42% median absolute percentage error**. The county publishes no
availability date and many sales appear later than 90 days, so treat it as optimistic.

The matched coursework benchmark fits the same sampled training transactions for all 13 models.
HistGradientBoosting led that comparison at **$94,617 MAE**. The final blend fits a larger
sample. The evaluated dataset and the separately verified cleanup rebuild are documented
in the final report.

### Assessment-enriched experiment (v2)
v2 adds two-year-old assessments, building permits, violations, nearby sales and neural networks. On
2024-25 it scores **$76,896 MAE** against $80,493 in the rolling 90-day scenario, and **$90,600**
against $90,218 with frozen history. It did not improve the primary result, so it does not drive the
live estimate. It partly builds on the county's own valuation. Its figures carry v2 in their names
under Analyses.

### Benchmark diagnostics
PPE10 is the share of predictions within 10% of the sale price. Ratio diagnostics use predicted
value divided by sale price. The median ratio measures valuation level, COD measures spread in
percent, and PRD compares the mean ratio with the price-weighted ratio. PRB is the 2013 IAAO
slope describing the change in ratios relative to their median per doubling of the value proxy.

### Price range
The nominal 90% range uses the 5th and 95th percentiles of July–December 2023 log residuals from the
same fitted model used for testing and serving. Sparse predicted-price buckets use pooled residuals.
The table below lets you check the share of observed prices inside the range and the median width
in dollars for 2024–25 test sales and partial 2026 drift sales. Use the breakdown to inspect coverage
by predicted price and township. Coverage varies across periods and groups. Use sample counts when
interpreting small groups.

### Limitations
- Characteristics are the assessor's records, not an inspection; renovations and interior condition are
  mostly invisible to the model.
- Some location layers (flood, amenity distances) are only published for recent years and are treated as
  static.
- Prices are nominal US dollars. The interface supports valuation dates from July 2023 to December 2026.
- Neighbourhood profiles summarize the three years ending June 2023. The optional coordinates for a
  hybrid comparable-sales model improve its location inputs. Other neighbourhood characteristics still
  come from the profile. The separate map provides context from the feature store's earlier sales.
- Empirical coverage applies to holdout assessor records. Sparse user inputs and neighbourhood-level
  location proxies can change accuracy.
- Clear **Start with example building details** to enter any subset of the building measurements. Blank numeric inputs use fitted preprocessing. The displayed range was calibrated on registry records.
- Comparable sale locations use coordinates rounded to about 100 m. The app shows up to 15 earlier
  screened sales in the selected neighbourhood. The comparable table includes sales without coordinates.
