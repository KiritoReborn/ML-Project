"""Build the v2 model matrices: prepared sales + as-of history + public enrichment.

Run: python -m src.models.v2_data
One file per history policy window, so training and scoring never recompute features.
"""
import json
from time import perf_counter

import pandas as pd

from src.config import PROCESSED
from src.features.enrich import DEED, GROUPS, Sources
from src.models import hybrid
from src.models.hybrid_history import HISTORY_COLUMNS

OUT = PROCESSED / "v2"
SNAPSHOT = hybrid.SNAPSHOT
# view name -> (first sale date, end, freeze date). "rolling" holds every sale with as-of history.
FROZEN = {
    "frozen_2021": ("2021-01-01", "2022-01-01", "2021-01-01"),
    "frozen_2022": ("2022-01-01", "2023-01-01", "2022-01-01"),
    "frozen_2023H1": ("2023-01-01", "2023-07-01", "2023-01-01"),
    "frozen_later": ("2023-07-01", None, hybrid.FIT_END),
}


def load_all():
    frame = hybrid.read_prepared()
    columns = [c for c in HISTORY_COLUMNS if c != "is_multifamily"]
    warmup = pd.read_parquet(hybrid.JOINED, columns=columns + ["class"],
                             filters=[("sale_date", "<", pd.Timestamp("2015-01-01"))])
    warmup["is_multifamily"] = warmup["class"].astype(str).isin(["211", "212"]).astype(int)
    warmup["char_bldg_sf"] = warmup.char_bldg_sf.where(warmup.char_bldg_sf.between(300, 20_000))
    warmup.loc[~(warmup.lat.between(41.45, 42.20) & warmup.lon.between(-88.30, -87.50)), ["lat", "lon"]] = float("nan")
    history = pd.concat([warmup[HISTORY_COLUMNS], frame[HISTORY_COLUMNS]], ignore_index=True)
    return frame, history


def feature_sets():
    """Column names per group; "base" is the 102-input set of the served hybrid."""
    num, low, high = hybrid.feature_groups()
    return {"base": {"numeric": num, "low": low, "high": high},
            **{name: {"numeric": columns, "low": DEED if name == "history" else [], "high": []}
               for name, columns in GROUPS.items()}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame, history = load_all()
    sources = Sources(history, SNAPSHOT)
    print(f"{len(frame):,} sales, sources loaded", flush=True)
    for name, (start, end, freeze) in {"rolling": (None, None, None), **FROZEN}.items():
        target = OUT / f"{name}.parquet"
        if target.exists():
            continue
        began = perf_counter()
        rows = frame
        if start:
            rows = frame[frame.sale_date.ge(start) & (frame.sale_date.lt(end) if end else True)]
        result = sources.features(rows, freeze=freeze)
        for column in result.columns:
            if result[column].dtype == "float64":
                result[column] = result[column].astype("float32") if column != "sale_price" else result[column]
        result.to_parquet(target, index=False)
        print(f"{name}: {len(result):,} rows in {perf_counter() - began:.0f}s", flush=True)
    (OUT / "feature_sets.json").write_text(json.dumps(feature_sets(), indent=1), encoding="utf-8")
    print("build done", flush=True)


if __name__ == "__main__":
    main()
