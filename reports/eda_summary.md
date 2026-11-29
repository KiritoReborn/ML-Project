# EDA summary

- Clean modelling rows 2015-2026: **505,335** sales; period 2015-01-01 to 2026-09-14
- Splits: train 376,995, test 73,756, val 38,188, drift 16,396
- Train rows are a stratified sample (year x township x property type x price decile): 200,313 of 376,995
- Townships: 38, assessor neighbourhoods: 848, municipalities: 131, classes: 14
- Sale price: median $280,000, mean $369,360, skewness raw=8.06, log=-0.48, Box-Cox lambda=0.139 (≈0 ⇒ log transform justified)
- Nominal growth since 2015: median sale price +78%, Case-Shiller Chicago +71%, FHFA Chicago HPI +74%
- Extreme prices flagged (kept): low 447, high 516; distressed (judicial / special-warranty) sales flagged: 55,806 (11.0%)
- VIF (top): baths_total=16.3, char_fbath=15.5, prox_nearest_cta_stop_km=9.7, macro_caseshiller_chi=9.3, dist_loop_km=8.7, time_index_months=8.6
- Overall missing %: char_bldg_sf=0.0, char_yrblt=0.0, char_beds=0.0, char_land_sf=0.0, char_air=0.0, lat=0.0, prox_lake_michigan_km=0.0, prox_nearest_cta_stop_km=0.0, env_flood_fs_factor=36.9, access_cmap_walk_total_score=17.5, nbhd_med_logp_12m=0.0, prev_logp=73.4, macro_mortgage30=0.0
  (prev_logp is structurally missing for first-time sales in the window; indicator `has_prev_sale` added)
- Repeat sales: 30.8% of val sales are PINs also sold in training (handled by time-ordering: only earlier sales feed `prev_logp`; no row appears in two splits)
- Repeat sales: 28.7% of test sales are PINs also sold in training (handled by time-ordering: only earlier sales feed `prev_logp`; no row appears in two splits)
- Spatial structure: Moran's I of neighbourhood median log price = 0.80 (perm. p = 0.005, 831 neighbourhoods, 8-NN weights); corr(log price, prior neighbourhood median) = 0.837. Nearby sales share information, so validation is chronological and also grouped by township.