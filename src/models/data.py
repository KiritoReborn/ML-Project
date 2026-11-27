"""Model tables, feature lists and the train / val / test / drift splits."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED, QUICK, SEED

def training_sample_size(quick: bool) -> int:
    return 20_000 if quick else 100_000


TRAIN_SAMPLE = training_sample_size(QUICK)
VAL_END = pd.Timestamp(f"{CFG['years']['val'][1]}-06-30")

# features for the simple OLS baseline
CORE = ["log_bldg_sf", "log_land_sf", "age_at_sale", "age_sq", "baths_total", "char_beds",
        "dist_loop_km", "time_index_months"]


def registry() -> pd.DataFrame:
    reg = pd.read_csv(PROCESSED / "feature_registry.csv")
    return reg[reg["use"]].reset_index(drop=True)


def feature_lists(exclude_groups: tuple[str, ...] = (), exclude: tuple[str, ...] = ()):
    """(numeric, low-cardinality categorical, high-cardinality categorical) feature names."""
    reg = registry()
    reg = reg[~reg["group"].isin(exclude_groups) & ~reg["feature"].isin(exclude)]
    num = reg.loc[reg["type"] == "numeric", "feature"].tolist()
    cat_low = reg.loc[(reg["type"] == "categorical") & ~reg["high_cardinality"], "feature"].tolist()
    cat_high = reg.loc[(reg["type"] == "categorical") & reg["high_cardinality"], "feature"].tolist()
    return num, cat_low, cat_high


def split_of(date: pd.Series) -> pd.Series:
    y = CFG["years"]
    year = date.dt.year
    day = date.dt.normalize()
    out = pd.Series("drop", index=year.index)
    out[year.between(*y["train"])] = "train"
    val_year = year.between(*y["val"])
    out[val_year & (day <= VAL_END)] = "val"
    out[val_year & (day > VAL_END)] = "cal"
    out[year.between(*y["test"])] = "test"
    out[year.between(*y["drift"])] = "drift"
    return out


def price_deciles(prices: pd.Series) -> pd.Series:
    # All equal prices yield no cutpoints and belong to one bin.
    return pd.qcut(prices, 10, labels=False, duplicates="drop").fillna(0).astype(int) + 1


def stratified_train_sample(df: pd.DataFrame, n: int = TRAIN_SAMPLE) -> pd.Index:
    """Sample training rows preserving year x township x class-group x price-decile shares."""
    tr = df[df["split"] == "train"]
    if len(tr) <= n:
        return tr.index
    dec = price_deciles(tr["sale_price"])
    strata = tr.groupby([tr["sale_year"], tr["township_code"], tr["is_multifamily"], dec],
                         dropna=False).ngroup()
    sizes = strata.value_counts().sort_index()
    if len(sizes) > n:
        budget = pd.Series(1, index=sizes.sample(n, weights=sizes, random_state=SEED).index)
    else:
        # Reserve one per stratum, then apportion remaining capacity by largest remainder.
        quota = (sizes - 1) * (n - len(sizes)) / (len(tr) - len(sizes))
        budget = quota.astype(int) + 1
        remainder = (quota % 1).nlargest(n - int(budget.sum())).index
        budget.loc[remainder] += 1
    shuffled = strata.sample(frac=1, random_state=SEED)
    return shuffled.index[shuffled.groupby(shuffled).cumcount() < shuffled.map(budget)]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce feature dtypes and add the log-price target."""
    num, cl, ch = feature_lists()
    for c in cl + ch:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["y"] = np.log(df["sale_price"])
    return df


def load(which: str = "val", sample: bool = True, n_train: int = TRAIN_SAMPLE) -> pd.DataFrame:
    """Load the tuning or final table with its associated market-history cutoff."""
    df = pd.read_parquet(PROCESSED / f"model_table_{which}.parquet")
    df["split"] = split_of(df["sale_date"])
    df = prepare(df[df["split"] != "drop"].copy())
    if sample:
        keep = stratified_train_sample(df, n_train).union(df.index[df["split"] != "train"])
        df = df.loc[keep]
    return df
