"""Reproduce b340efd's XGBoost reference using its own prepared table and source."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--omit-missing-cpi", action="store_true")
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.path.insert(0, str(root))
    from src.models.data import feature_lists, split_of, stratified_train_sample
    from src.models.zoo import build

    params = json.loads((root / "reports/metrics/best_params.json").read_text())["XGBoost"]["params"]
    table = root / "data/processed/model_table_test.parquet"
    missing = set(sum(feature_lists(), [])) - set(ParquetFile(table).schema.names)
    if missing and not (args.omit_missing_cpi and missing == {"macro_cpi", "macro_cpi_chg12m"}):
        raise ValueError(f"Missing teammate features: {sorted(missing)}")
    with threadpool_limits(limits=args.threads):
        features = feature_lists(exclude=tuple(missing))
        columns = sum(features, [])
        frame = pd.read_parquet(table, columns=sorted(set(columns + ["sale_id", "sale_date", "sale_price", "sale_year"])))
        frame["split"] = split_of(frame.sale_year)
        for name in features[0]:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
        for name in features[1] + features[2]:
            frame[name] = frame[name].astype("string").fillna("missing").astype(str)
        frame["y"] = np.log(frame.sale_price)
        selected = stratified_train_sample(frame).union(frame.index[frame.split.ne("train")])
        frame = frame.loc[selected]
        fit = frame.loc[frame.split.isin(["train", "val"])]
        hold = frame.loc[frame.split.isin(["test", "drift"])]
        model = build("XGBoost", params, features)
        model.named_steps["model"].set_params(device="cpu", n_jobs=args.threads)
        model.fit(fit[columns], fit.y)
        smear = np.exp(fit.y.to_numpy() - model.predict(fit[columns])).mean()
        pred = np.exp(model.predict(hold[columns])) * smear
    result = hold[["sale_id", "sale_date", "sale_price"]].assign(
        period=hold.split.replace({"drift": "drift_2026"}), prediction=pred)
    if not result.sale_id.is_unique or len(result) != 90_152 or len(fit) != 238_501:
        raise ValueError(f"Unexpected teammate cohort fit={len(fit)} evaluation={len(result)}")
    print(f"fit={len(fit):,} features={len(columns)} smear={smear:.9f}")
    print(result.assign(error=(result.prediction - result.sale_price).abs()).groupby("period").error.agg(
        ["size", "mean"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
