"""Lookup tables the UI uses to build a full feature row from a few inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_STORE as STORE
from src.config import INTERIM, PROCESSED, RAW, STORE_MANIFEST, publish_manifest
from src.data.build_dataset import join_macro
from src.features.engineer import CAT_CHARS, _window_stats, base_table, frozen_window_month
from src.models.data import VAL_END, feature_lists, registry

STORE_FILES = ["nbhd_profile", "nbhd_market", "town_market", "macro_monthly", "comps"]


def main() -> None:
    STORE_MANIFEST.unlink(missing_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    base = base_table(verbose=False)
    base = base[base["sale_year"] >= 2014]
    reg = registry().set_index("feature")
    num, cl, ch = feature_lists()

    loc_groups = ["location", "amenity_distance", "census"]
    loc_num = [f for f in num if reg.loc[f, "group"] in loc_groups]
    loc_cat = [f for f in cl + ch if reg.loc[f, "group"] in loc_groups and f != "nbhd"]
    h = base[base["sale_date"].dt.normalize() <= VAL_END]
    recent = h[h["sale_date"] > VAL_END - pd.DateOffset(years=3)]
    g = recent.groupby("nbhd")
    prof = g[loc_num].median()
    for c in loc_cat + [c for c in CAT_CHARS if c in cl + ch] + ["class"]:
        prof[c] = g[c].agg(lambda s: s.dropna().astype(str).mode().iloc[0] if s.notna().any() else "missing")
    prof["township_name"] = g["township_name"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "")
    prof["municipality"] = g["cook_municipality_name"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "")
    prof["n_recent_sales"] = g.size()
    prof["median_price_recent"] = g["sale_price"].median()
    prof = prof.reset_index()
    prof.to_parquet(STORE / "nbhd_profile.parquet", index=False)

    # same market history as the served models: frozen at the final cut-off, then carried forward
    h = h.assign(mi=h["time_index_months"], logp=np.log(h["sale_price"]),
                 ppsf=h["sale_price"] / h["char_bldg_sf"])
    last = frozen_window_month(VAL_END)
    nb = _window_stats(h, "nbhd", "nbhd").query("mi <= @last")
    tw = _window_stats(h, "township_code", "town").query("mi <= @last")
    nb.to_parquet(STORE / "nbhd_market.parquet", index=False)
    tw.to_parquet(STORE / "town_market.parquet", index=False)

    months = pd.date_range("2015-01-01", "2027-12-01", freq="MS")
    m = pd.DataFrame({"sale_date": months})
    m = join_macro(m)
    m["mi"] = (m["sale_date"].dt.year - 2014) * 12 + m["sale_date"].dt.month - 1
    # months after the last publication keep the latest known value
    macro_cols = [c for c in m.columns if c.startswith("macro_")]
    m[macro_cols] = m[macro_cols].ffill()
    m.to_parquet(STORE / "macro_monthly.parquet", index=False)

    comps = base[["pin", "sale_date", "sale_price", "nbhd", "township_code", "class", "char_bldg_sf",
                  "char_yrblt", "char_beds", "baths_total", "lat", "lon"]].copy()
    comps["lat"], comps["lon"] = comps["lat"].round(3), comps["lon"].round(3)  # ~100 m privacy rounding
    comps = comps.drop(columns="pin")
    comps.to_parquet(STORE / "comps.parquet", index=False)
    publish_manifest(STORE_MANIFEST, [INTERIM / "joined.parquet", PROCESSED / "feature_registry.csv",
                                      RAW / "macro" / "fred.parquet",
                                      *(STORE / f"{name}.parquet" for name in STORE_FILES)])
    print(f"profiles {len(prof):,} nbhds; market rows {len(nb):,}; comps {len(comps):,}")


if __name__ == "__main__":
    main()
