"""Choose the v2 blend from saved development-fold predictions. Test sales are never read here.

    python -m src.models.v2_blend RUN_DIR [RUN_DIR ...] [--steps 20] [--with-recent]

Each RUN_DIR holds the {job}__{fold}.parquet files and jobs.json written by kaggle/v2_train.py.
Members are added greedily (with repeats) while the pooled rolling dollar MAE falls.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import METRICS

FOLDS = ("2022", "2023H1")
VIEWS = ("rolling", "frozen")


def load(folders, with_recent):
    """{member: {view: dollar predictions over both folds}} plus actual prices per view."""
    members, actual = {}, {}
    for folder in map(Path, folders):
        jobs = {j["id"]: j for j in json.loads((folder / "jobs.json").read_text())}
        for name, job in jobs.items():
            files = [folder / f"{name}__{fold}.parquet" for fold in FOLDS]
            # assessments mailed the year before a sale may postdate it, so the headline model omits them
            recent = any(s in ("av_recent", "av2_recent") for s in job["sets"])
            if not all(f.exists() for f in files) or (recent and not with_recent):
                continue
            table = pd.concat([pd.read_parquet(f).assign(fold=f.stem.rsplit("__", 1)[1]) for f in files])
            for view in VIEWS:
                part = table[table["view"] == view].sort_values(["fold", "sale_id"])
                price = part.sale_price.to_numpy(float)
                if view not in actual:
                    actual[view] = (price, part.sale_id.to_numpy())
                elif not np.array_equal(actual[view][1], part.sale_id.to_numpy()):
                    raise ValueError(f"{name} scored different sales")
                for back, factor in (("smear", part.smear.to_numpy()), ("plain", 1.0)):
                    prediction = np.exp(part.log_prediction.to_numpy(float)) * factor
                    members.setdefault(f"{name}|{back}", {})[view] = prediction
    return members, {view: price for view, (price, _) in actual.items()}


def scores(prediction, price):
    ape = np.abs(prediction - price) / price
    return dict(MAE=float(np.abs(prediction - price).mean()), MedAPE=float(np.median(ape)),
                within10=float((ape <= .1).mean()),
                R2=float(1 - ((price - prediction) ** 2).sum() / ((price - price.mean()) ** 2).sum()),
                median_ratio=float(np.median(prediction / price)))


def greedy(members, price, steps):
    chosen, total, history = [], 0.0, []
    for step in range(steps):
        trial = {name: np.abs((total + m["rolling"]) / (step + 1) - price).mean() for name, m in members.items()}
        best = min(trial, key=trial.get)
        chosen.append(best)
        total = total + members[best]["rolling"]
        history.append(float(trial[best]))
    # keep the shortest prefix within $20 of the best so tiny gains do not add members
    keep = next(i for i, value in enumerate(history) if value <= min(history) + 20) + 1
    return {name: chosen[:keep].count(name) / keep for name in dict.fromkeys(chosen[:keep])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--with-recent", action="store_true")
    args = parser.parse_args(argv)
    members, price = load(args.folders, args.with_recent)
    table = pd.DataFrame([dict(member=name, view=view, **scores(m[view], price[view]))
                          for name, m in members.items() for view in VIEWS])
    suffix = "_recent" if args.with_recent else ""
    METRICS.mkdir(parents=True, exist_ok=True)
    table.sort_values(["view", "MAE"]).to_csv(METRICS / f"v2_dev_members{suffix}.csv", index=False)
    rolling = table[table["view"] == "rolling"].sort_values("MAE")
    family = rolling.groupby(rolling.member.str[0]).head(3)
    print(f"{len(members)} members\n", family.to_string(index=False))
    weights = greedy(members, price["rolling"], args.steps)
    result = {"weights": weights, "dev": {
        view: scores(sum(w * members[n][view] for n, w in weights.items()), price[view]) for view in VIEWS}}
    (METRICS / f"v2_blend{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
