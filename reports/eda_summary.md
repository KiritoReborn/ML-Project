# EDA summary

- Clean modelling rows 2015-2026: **505,335** sales; period 2015-01-01 to 2026-09-14
- Splits: train 376,995, test 73,756, val 19,110, cal 19,078, drift 16,396
- Train rows are a stratified sample (year x township x property type x price decile): 100,000 of 376,995
- Townships: 38, assessor neighbourhoods: 848, municipalities: 131, classes: 14
- Sale price: median $280,000, mean $369,360, skewness raw=8.06, log=-0.48. Training-only Box-Cox lambda=0.150 (zero corresponds to the log transform).
- Nominal growth since 2015: median sale price +78%, Case-Shiller Chicago +71%, FHFA Chicago HPI +74%
- Among townships with at least 30 geocoded sales, pooled median prices range from $112,000 in Calumet to $1,328,500 in North Chicago. Differences include the mix of properties and sale years.
- Extreme prices flagged (kept): low 447, high 516; distressed (judicial / special-warranty) sales flagged: 55,806 (11.0%)
- Parcel check `repeat_parcel_area_ratio_within_5pct_of_sqft_per_sqm` flagged 0 of 143,185 eligible consecutive same-parcel observations, including 2014 warm-up records.
- Parcel check `repeat_parcel_coordinate_shift_over_1km` flagged 0 of 143,175 eligible consecutive same-parcel observations, including 2014 warm-up records.
- VIF (top): baths_total=16.3, char_fbath=15.5, prox_nearest_cta_stop_km=9.7, macro_caseshiller_chi=9.3, dist_loop_km=8.7, time_index_months=8.6
- Overall missing %: char_bldg_sf=0.0, char_yrblt=0.0, char_beds=0.0, char_land_sf=0.0, char_air=0.0, lat=0.0, prox_lake_michigan_km=0.0, prox_nearest_cta_stop_km=0.0, env_flood_fs_factor=36.9, access_cmap_walk_total_score=17.5, nbhd_med_logp_12m=0.0, prev_logp=73.8, macro_mortgage30=0.0, flood_fema_sfha=55.5, ohare_noise_contour=45.9, in_tax_tif_district=0.0, in_tax_special_service_area=0.0, in_econ_qualified_opportunity_zone=36.6, in_econ_enterprise_zone=55.5, in_econ_central_business_district=8.1
  (prev_logp is structurally missing for first-time sales in the window; indicator `has_prev_sale` added)
- Repeat sales: 33.5% of val sales are PINs also sold in training (2015–22) (handled by time-ordering: only earlier sales feed `prev_logp`; no row appears in two splits)
- Repeat sales: 28.7% of test sales are PINs also sold in training (2015–22) (handled by time-ordering: only earlier sales feed `prev_logp`; no row appears in two splits). Against the served blend's fitting sales, which run to June 2023, the share is 30.6%.
- Spatial structure: Moran's I of neighbourhood median log price = 0.80 (perm. p = 0.005, 831 neighbourhoods, 8-NN weights); corr(log price, prior neighbourhood median) = 0.837. Nearby sales share information, so validation is chronological and also grouped by township.