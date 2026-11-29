"""Clean sales and join building, parcel, proximity, census and macro data.

Writes data/interim/joined.parquet, reports/cleaning_funnel.md and reports/metrics/join_rates.csv.
"""
from __future__ import annotations


import numpy as np
import pandas as pd

from src.config import CFG, INTERIM, METRICS, RAW, REPORTS
from src.models.data import price_deciles


def _bool(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower().isin(["true", "1", "1.0", "t", "yes"])


def _num(df: pd.DataFrame, cols) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def load_and_clean_sales() -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    s = pd.read_parquet(RAW / "sales" / "sales.parquet")
    s["pin"] = s["pin"].astype("string").str.strip().str.zfill(14)
    s["sale_date"] = pd.to_datetime(s["sale_date"], errors="coerce")
    s["sale_year"] = s["sale_date"].dt.year
    _num(s, ["sale_price", "num_parcels_sale"])
    for c in ["is_multisale", "sale_filter_same_sale_within_365", "sale_filter_less_than_10k",
              "sale_filter_deed_type", "is_mydec_date"]:
        s[c] = _bool(s[c])

    funnel = [("Residential-class sales downloaded (2014-2026)", len(s))]

    def step(mask: pd.Series, label: str) -> None:
        nonlocal s
        s = s[mask]
        funnel.append((label, len(s)))

    step(s["sale_date"].notna() & np.isfinite(s["sale_price"]), "valid sale date and finite price")
    valid_pin = s["pin"].str.fullmatch(r"[0-9]{14}", na=False) & s["pin"].ne("0" * 14)
    step(valid_pin, "valid parcel identifier (14 digits, including leading zeros)")
    step(~s.duplicated(subset=["doc_no", "pin"]) | s["doc_no"].isna(), "drop exact duplicate deed rows (same doc_no + PIN)")
    step(s["sale_price"] >= CFG["min_price"], f"price >= ${CFG['min_price']:,}")
    step(~s["sale_filter_less_than_10k"], "drop assessor-flagged nominal transfers")
    step(~s["sale_filter_deed_type"], "drop quit-claim / executor / other non-warranty deeds (assessor deed-type filter)")
    step(~s["is_multisale"] & (s["num_parcels_sale"].fillna(1) <= 1), "single-parcel sales only (multi-parcel price not attributable)")
    step(~s["sale_filter_same_sale_within_365"], "drop same PIN re-sold at same price within 365 days (duplicate recording)")
    # Same PIN, same date, different doc -> keep the highest-price record once
    s = s.sort_values("sale_price").drop_duplicates(subset=["pin", "sale_date"], keep="last")
    funnel.append(("one sale per PIN per date", len(s)))

    step(s["sale_type"].fillna("") != "LAND", "drop land-only sales (no dwelling transferred)")

    # distressed sales are kept and flagged; flag is for error analysis only, not a feature
    s["flag_distressed"] = s["mydec_deed_type"].isin(
        ["Judicial Sale", "Special Warranty Deed", "Sheriff's Deed"])
    # Fix the diagnostic bounds using the training years; retain real sales in both tails.
    training = s.loc[s["sale_year"].between(*CFG["years"]["train"]), "sale_price"]
    lo, hi = training.quantile([0.001, 0.999])
    s["flag_extreme_low"] = s["sale_price"] < lo
    s["flag_extreme_high"] = s["sale_price"] > hi
    s["sale_id"] = s["pin"] + "_" + s["sale_date"].dt.strftime("%Y%m%d")
    return s.reset_index(drop=True), funnel


CHAR_NUM = ["char_yrblt", "char_bldg_sf", "char_land_sf", "char_beds", "char_rooms",
            "char_fbath", "char_hbath", "char_frpl", "char_ncu", "pin_num_cards",
            "pin_num_landlines", "card"]
CHAR_SUM = ["char_bldg_sf", "char_beds", "char_rooms", "char_fbath", "char_hbath", "char_frpl"]


def _read_years(folder: str, key: str, width: int, needed: set[str]) -> pd.DataFrame:
    """Read yearly files, keeping only (key, year) pairs in `needed` (formatted 'key_year')."""
    frames = []
    for path in sorted((RAW / folder).glob("*.parquet")):
        f = pd.read_parquet(path)
        f[key] = f[key].str.zfill(width)
        f["year"] = pd.to_numeric(f["year"], errors="coerce").astype("Int64")
        f = f[(f[key] + "_" + f["year"].astype(str)).isin(needed)]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def needed_pairs(sales: pd.DataFrame, key: str, max_back: int) -> set[str]:
    k = sales["pin"].str[:10] if key == "pin10" else sales["pin"]
    return {f"{a}_{y - lag}" for a, y in zip(k, sales["sale_year"]) for lag in range(max_back + 1)}


def load_chars(needed: set[str]) -> pd.DataFrame:
    c = _read_years("chars", "pin", 14, needed)
    _num(c, CHAR_NUM)
    c = c.sort_values(["pin", "year", "card"])
    # Multi-card parcels (several buildings): sum size/room counts across cards,
    # take categorical attributes from the first (main) card.
    sums = c.groupby(["pin", "year"])[CHAR_SUM].sum(min_count=1)
    first = c.groupby(["pin", "year"]).first()
    first[CHAR_SUM] = sums
    first["n_cards"] = c.groupby(["pin", "year"]).size()
    first = first.drop(columns=["card", "class"], errors="ignore").reset_index()
    return first


def load_universe(needed: set[str]) -> pd.DataFrame:
    u = _read_years("universe", "pin", 14, needed)
    _num(u, ["lon", "lat", "x_3435", "y_3435", "env_flood_fs_factor", "env_airport_noise_dnl",
             "access_cmap_walk_nta_score", "access_cmap_walk_total_score"])
    return u.drop(columns=["class"], errors="ignore").drop_duplicates(["pin", "year"])


def load_proximity(needed: set[str]) -> pd.DataFrame:
    p = _read_years("proximity", "pin10", 10, needed)
    num = [c for c in p.columns if c not in ("pin10", "year")]
    _num(p, num)
    p = p.drop_duplicates(["pin10", "year"])
    return p.rename(columns={c: f"prox_{c}" for c in num})


def asof_join(left: pd.DataFrame, right: pd.DataFrame, key: str, max_back: int = 1,
              label: str = "") -> pd.DataFrame:
    """Join on key + tax year == sale year; fall back to up to `max_back` earlier years.
    Never uses a tax year AFTER the sale year (no future information)."""
    right = right.drop_duplicates([key, "year"])
    right = right.drop(columns=[c for c in right.columns if c in left.columns and c not in (key, "year")])
    pieces, remaining = [], left.index
    for lag in range(0, max_back + 1):
        if len(remaining) == 0:
            break
        q = left.loc[remaining, [key, "sale_year"]].copy()
        q["year"] = (q["sale_year"] - lag).astype("Int64")
        m = q.reset_index().merge(right, on=[key, "year"], how="inner").set_index("index")
        pieces.append(m.drop(columns=[key, "sale_year"]).rename(columns={"year": f"{label}_year_used"}))
        remaining = remaining.difference(m.index)
    matched = pd.concat(pieces) if pieces else pd.DataFrame()
    return left.join(matched, how="left")


def join_acs(df: pd.DataFrame) -> pd.DataFrame:
    path = RAW / "acs" / "acs5_tracts.parquet"
    tract = df["census_acs5_tract_geoid"].fillna(df["census_tract_geoid"])
    df["tract_geoid"] = tract.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(11)
    if not path.exists():
        print("ACS file not found - continuing without census features")
        return df
    acs = pd.read_parquet(path)
    vals = [c for c in acs.columns if c.startswith("acs_") and c != "acs_vintage"]
    for c in vals:
        acs[c] = pd.to_numeric(acs[c], errors="coerce")
        acs.loc[acs[c] < -1e6, c] = np.nan  # census sentinel values (-666666666)
    # shares within each tract
    acs["acs_owner_share"] = acs["acs_owner_occupied"] / acs["acs_tenure_total"]
    acs["acs_vacancy_rate"] = acs["acs_vacant_units"] / acs["acs_housing_units"]
    acs["acs_poverty_share"] = acs["acs_below_poverty"] / acs["acs_poverty_universe"]
    acs["acs_bachelors_share"] = acs["acs_bachelors"] / acs["acs_edu_universe"]
    acs["acs_long_commute_share"] = acs["acs_commute_90plus"] / acs["acs_commuters"]
    keep = ["tract_geoid", "acs_vintage", "acs_population", "acs_median_hh_income",
            "acs_median_age", "acs_median_gross_rent", "acs_median_year_built",
            "acs_avg_household_size", "acs_housing_units", "acs_owner_share",
            "acs_vacancy_rate", "acs_poverty_share", "acs_bachelors_share", "acs_long_commute_share"]
    acs = acs[keep]
    df["acs_vintage"] = (df["sale_year"] - 2).clip(upper=acs["acs_vintage"].max())
    return df.merge(acs, on=["tract_geoid", "acs_vintage"], how="left")


def join_macro(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_parquet(RAW / "macro" / "fred.parquet")
    f["date"] = pd.to_datetime(f["date"])
    f["month"] = f["date"].dt.to_period("M")
    sale_m = df["sale_date"].dt.to_period("M")

    def monthly(series: str, lag: int, name: str) -> None:
        s = f[f["series"] == series].groupby("month")["value"].mean()
        s = s.reindex(pd.period_range(s.index.min(), "2027-12", freq="M")).ffill()
        df[name] = (sale_m - lag).map(s).astype(float)
        df[name + "_chg12m"] = df[name] - (sale_m - lag - 12).map(s).astype(float)

    monthly("MORTGAGE30US", 1, "macro_mortgage30")      # weekly -> previous month's mean
    monthly("CHXRSA", 3, "macro_caseshiller_chi")       # published with ~2 month delay
    monthly("ILCOOK1URN", 2, "macro_unemp_cook")
    monthly("FEDFUNDS", 1, "macro_fedfunds")
    # FHFA quarterly: quarter must have ended >= 3 months before sale month
    h = f[f["series"] == "ATNHPIUS16984Q"].copy()
    h["q"] = h["date"].dt.to_period("Q")
    hq = h.set_index("q")["value"]
    # latest quarter that had fully ended by (sale month - 3)
    lagged = sale_m - 3
    uniq = {m: (m.asfreq("Q") if m.month in (3, 6, 9, 12) else m.asfreq("Q") - 1)
            for m in lagged.dropna().unique()}
    q_avail = lagged.map(uniq)
    df["macro_fhfa_hpi"] = q_avail.map(hq).astype(float)
    df["macro_fhfa_hpi_chg4q"] = df["macro_fhfa_hpi"] - (q_avail - 4).map(hq).astype(float)
    return df


def join_rates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_decile"] = price_deciles(df["sale_price"])
    rows = []
    for by in ["sale_year", "township_code", "price_decile"]:
        g = df.groupby(by).agg(
            n=("sale_id", "size"),
            chars=("char_bldg_sf", lambda x: x.notna().mean()),
            universe=("lat", lambda x: x.notna().mean()),
            proximity=("prox_lake_michigan_dist_ft", lambda x: x.notna().mean()),
            macro=("macro_mortgage30", lambda x: x.notna().mean()),
        ).reset_index().rename(columns={by: "group"})
        g.insert(0, "by", by)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    sales, funnel = load_and_clean_sales()
    print(f"clean sales: {len(sales):,}")

    pin_keys = needed_pairs(sales, "pin", 1)
    df = asof_join(sales, load_chars(pin_keys), "pin", max_back=1, label="chars")
    df = asof_join(df, load_universe(pin_keys), "pin", max_back=1, label="univ")
    df["pin10"] = df["pin"].str[:10]
    df = asof_join(df, load_proximity(needed_pairs(sales, "pin10", 2)), "pin10", max_back=2, label="prox")
    df = join_acs(df)
    df = join_macro(df)

    # joins must not duplicate sales
    assert df["sale_id"].is_unique, "row explosion in joins"
    funnel.append(("after joins (rows unchanged; left joins)", len(df)))

    n_before = len(df)
    df = df[df["char_bldg_sf"].notna() | df["char_yrblt"].notna()]
    funnel.append(("drop sales with no assessor building record at all (likely vacant land / reclassified)", len(df)))

    df.to_parquet(INTERIM / "joined.parquet", index=False)
    jr = join_rates(df)
    jr.to_csv(METRICS / "join_rates.csv", index=False)

    lines = ["# Cleaning funnel\n", "| Step | Rows remaining |", "|---|---|"]
    lines += [f"| {lbl} | {n:,} |" for lbl, n in funnel]
    lines.append(f"\nRows dropped for missing building record: {n_before - len(df):,}")
    lines.append(f"\nSales outside the training-year 0.1% and 99.9% price quantiles **flagged but kept**: low {int(df['flag_extreme_low'].sum()):,}, "
                 f"high {int(df['flag_extreme_high'].sum()):,}")
    (REPORTS / "cleaning_funnel.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(jr[jr["by"] == "sale_year"].to_string(index=False))


if __name__ == "__main__":
    main()
