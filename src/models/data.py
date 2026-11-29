"""Model tables, feature lists and the train / val / test / drift splits."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED, QUICK, SEED

TRAIN_SAMPLE = 20_000 if QUICK else 200_000  # stratified, see docs/decisions.md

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


def split_of(year: pd.Series) -> pd.Series:
    y = CFG["years"]
    out = pd.Series("drop", index=year.index)
    out[year.between(*y["train"])] = "train"
    out[year.between(*y["val"])] = "val"
    out[year.between(*y["test"])] = "test"
    out[year.between(*y["drift"])] = "drift"
    return out


def stratified_train_sample(df: pd.DataFrame, n: int = TRAIN_SAMPLE) -> pd.Index:
    """Sample training rows preserving year x township x class-group x price-decile shares."""
    tr = df[df["split"] == "train"]
    if len(tr) <= n:
        return tr.index
    dec = pd.qcut(tr["sale_price"], 10, labels=False, duplicates="drop")
    strata = (tr["sale_year"].astype(str) + "_" + tr["township_code"].astype(str) + "_"
              + tr["is_multifamily"].astype(str) + "_" + dec.astype(str))
    frac = n / len(tr)
    idx = (tr.groupby(strata, group_keys=False)
             .apply(lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=SEED))
             .index)
    return idx


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce feature dtypes and add the log-price target."""
    num, cl, ch = feature_lists()
    for c in cl + ch:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["y"] = np.log(df["sale_price"])
    return df


def load(which: str = "val", sample: bool = True) -> pd.DataFrame:
    """Load model_table_{which}; 'val' has market history up to 2022, 'test' up to 2023."""
    df = pd.read_parquet(PROCESSED / f"model_table_{which}.parquet")
    df["split"] = split_of(df["sale_year"])
    df = prepare(df[df["split"] != "drop"].copy())
    if sample:
        keep = stratified_train_sample(df).union(df.index[df["split"] != "train"])
        df = df.loc[keep]
    return df
