"""Fit v2 model candidates on the prepared matrices. Same file runs locally and as a Kaggle script.

    python kaggle/v2_train.py --data data/processed/v2 --out artifacts/v2-search --jobs jobs.json

A job is {"id", "learner": lgbm|xgb|cat|mlp, "sets": [feature groups], "params": {}, "folds": [],
"anchor": column or null, "weight": price exponent, "screen": log-ratio limit or null, "seed"}.
Each job writes log-price predictions for both history policies; blends are formed afterwards.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

LAG = pd.Timedelta(days=90)
# fold -> (evaluation start, end, frozen view). Training rows end one lag before the start,
# except "test", which fits every sale before July 2023 like the served hybrid.
FOLDS = {
    "2021": ("2021-01-01", "2022-01-01", "frozen_2021"),
    "2022": ("2022-01-01", "2023-01-01", "frozen_2022"),
    "2023H1": ("2023-01-01", "2023-07-01", "frozen_2023H1"),
    "later": ("2023-07-01", None, "frozen_later"),
}
EMBARGO = {"2021", "2022", "2023H1"}


def load(folder, name, columns):
    return pd.read_parquet(folder / f"{name}.parquet", columns=columns)


def feature_lists(sets, names):
    chosen = [sets[n] for n in names]
    numeric = [c for s in chosen for c in s["numeric"]]
    categorical = [c for s in chosen for c in s["low"] + s["high"]]
    return numeric, categorical


class Encoder:
    """Numeric columns as float32; categoricals as codes fitted on training rows, plus frequency."""

    def __init__(self, train, numeric, categorical):
        self.numeric, self.categorical = numeric, categorical
        self.levels = {}
        for c in categorical:
            counts = train[c].astype("string").fillna("missing").value_counts()
            self.levels[c] = (pd.Index(counts.index), (counts / len(train)).to_numpy(np.float32))

    def __call__(self, frame):
        data = {c: pd.to_numeric(frame[c], errors="coerce").astype("float32").replace([np.inf, -np.inf], np.nan)
                for c in self.numeric}
        for c in self.categorical:
            index, share = self.levels[c]
            code = index.get_indexer(frame[c].astype("string").fillna("missing"))
            data[c] = code.astype(np.int32)
            data[f"{c}__freq"] = np.where(code >= 0, share[np.maximum(code, 0)], 0).astype(np.float32)
        return pd.DataFrame(data)


def anchor_values(frame, column):
    if not column:
        return np.zeros(len(frame))
    value = frame[column].astype(float)
    for fallback in ("nbhd_med_logp_12m", "town_med_logp_12m"):
        value = value.fillna(frame[fallback].astype(float))
    return value.fillna(float(np.log(250_000))).to_numpy()


def fit_lgbm(job, x, y, w, categorical, views):
    from lightgbm import LGBMRegressor

    params = dict(objective="regression_l1", n_estimators=1600, num_leaves=127, min_child_samples=20,
                  learning_rate=.05, subsample=.8, subsample_freq=1, colsample_bytree=.7, force_col_wise=True,
                  verbose=-1, random_state=job.get("seed", 42), n_jobs=job.get("threads", -1))
    params.update(job.get("params", {}))
    model = LGBMRegressor(**params)
    # low-cardinality codes are native categoricals; large ones are split as ordinals
    native = [c for c in categorical if x[c].max() < 64]
    model.fit(x, y, sample_weight=w, categorical_feature=native)
    KEEP[job["id"]] = model
    return model.predict(x), [model.predict(v) for v in views]


def fit_xgb(job, x, y, w, categorical, views):
    from xgboost import XGBRegressor

    params = dict(objective="reg:absoluteerror", n_estimators=2500, learning_rate=.03, max_depth=9,
                  min_child_weight=5, subsample=.8, colsample_bytree=.6, reg_lambda=3.0, tree_method="hist",
                  random_state=job.get("seed", 42), device=job.get("device", "cpu"), max_bin=256)
    params.update(job.get("params", {}))
    model = XGBRegressor(**params)
    model.fit(x, y, sample_weight=w, verbose=False)
    KEEP[job["id"]] = model
    return model.predict(x), [model.predict(v) for v in views]


def fit_cat(job, x, y, w, categorical, views):
    from catboost import CatBoostRegressor

    gpu = job.get("device") == "cuda"
    params = dict(loss_function="MAE", iterations=6000, learning_rate=.05, depth=8, l2_leaf_reg=5,
                  border_count=254, random_seed=job.get("seed", 42), verbose=False, allow_writing_files=False,
                  task_type="GPU" if gpu else "CPU")
    params.update(job.get("params", {}))
    native = categorical if job.get("native", True) else []

    def prepare(frame):
        return frame.assign(**{c: frame[c].astype(str) for c in native})

    model = CatBoostRegressor(**params, cat_features=native)
    model.fit(prepare(x), y, sample_weight=w)
    KEEP[job["id"]] = model
    return model.predict(prepare(x)), [model.predict(prepare(v)) for v in views]


def fit_mlp(job, x, y, w, categorical, views):
    """Residual MLP with category embeddings and periodic numeric embeddings."""
    import torch
    from torch import nn

    p = dict(width=384, blocks=3, dropout=.15, lr=2e-3, decay=2e-2, epochs=40, batch=1024, periods=12,
             sigma=.1, ensemble=3, loss="huber", delta=.15)
    p.update(job.get("params", {}))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    numeric = [c for c in x.columns if c not in categorical]
    values = x[numeric].to_numpy(np.float32)
    # rank-gauss transform fitted on training rows
    grid = np.linspace(0, 1, 1001)
    quantiles = np.nanquantile(values, grid, axis=0).astype(np.float32)
    quantiles = np.nan_to_num(quantiles)
    normal = np.asarray(torch.special.ndtri(torch.tensor(grid).clamp(1e-4, 1 - 1e-4)), np.float32)
    missing = np.flatnonzero(np.isnan(values).mean(axis=0) > .001)
    sizes = [int(x[c].max()) + 2 for c in categorical]

    def tensors(frame):
        raw = frame[numeric].to_numpy(np.float32)
        out = np.empty_like(raw)
        for j in range(raw.shape[1]):
            q, keep = np.unique(quantiles[:, j], return_index=True)
            out[:, j] = np.interp(raw[:, j], q, normal[keep]) if len(q) > 1 else 0.0
        flags = np.isnan(raw[:, missing]).astype(np.float32)
        out = np.nan_to_num(out)
        codes = np.stack([np.clip(frame[c].to_numpy() + 1, 0, s - 1) for c, s in zip(categorical, sizes)], axis=1) \
            if categorical else np.zeros((len(frame), 0), np.int64)
        return (torch.tensor(out, device=device), torch.tensor(flags, device=device),
                torch.tensor(codes.astype(np.int64), device=device))

    class Block(nn.Module):
        def __init__(self, width, dropout):
            super().__init__()
            self.body = nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, width), nn.SiLU(),
                                      nn.Dropout(dropout), nn.Linear(width, width))

        def forward(self, h):
            return h + self.body(h)

    class Net(nn.Module):
        def __init__(self, n_numeric, n_flags):
            super().__init__()
            self.freq = nn.Parameter(torch.randn(n_numeric, p["periods"]) * p["sigma"])
            self.project = nn.Parameter(torch.randn(n_numeric, 2 * p["periods"], 8) / np.sqrt(2 * p["periods"]))
            self.embed = nn.ModuleList(nn.Embedding(s, min(24, int(round(1.6 * s ** .56)))) for s in sizes)
            width = n_numeric * 9 + n_flags + sum(e.embedding_dim for e in self.embed)
            self.net = nn.Sequential(nn.Linear(width, p["width"]),
                                     *[Block(p["width"], p["dropout"]) for _ in range(p["blocks"])],
                                     nn.BatchNorm1d(p["width"]), nn.SiLU(), nn.Linear(p["width"], 1))

        def forward(self, num, flags, codes):
            angle = 2 * np.pi * num[:, :, None] * self.freq
            waves = torch.cat([angle.sin(), angle.cos()], dim=2)
            periodic = torch.relu(torch.einsum("bnk,nkd->bnd", waves, self.project)).flatten(1)
            parts = [num, periodic, flags] + [e(codes[:, i]) for i, e in enumerate(self.embed)]
            return self.net(torch.cat(parts, dim=1)).squeeze(1)

    train = tensors(x)
    centre = float(np.median(y))
    target = torch.tensor((y - centre).astype(np.float32), device=device)
    weight = torch.tensor((np.ones(len(y)) if w is None else w).astype(np.float32), device=device)
    others = [tensors(v) for v in views]
    fitted, outputs = np.zeros(len(y)), [np.zeros(len(v)) for v in views]
    for member in range(p["ensemble"]):
        torch.manual_seed(job.get("seed", 42) + member)
        net = Net(len(numeric), len(missing)).to(device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["decay"])
        steps = len(y) // p["batch"]
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, p["lr"], total_steps=steps * p["epochs"],
                                                       pct_start=.15)
        for epoch in range(p["epochs"]):
            net.train()
            order = torch.randperm(len(y), device=device)
            for step in range(steps):
                i = order[step * p["batch"]:(step + 1) * p["batch"]]
                guess = net(*[t[i] for t in train])
                if p["loss"] == "l1":
                    loss = (guess - target[i]).abs()
                else:
                    loss = nn.functional.huber_loss(guess, target[i], reduction="none", delta=p["delta"]) / p["delta"]
                optimiser.zero_grad(set_to_none=True)
                (loss * weight[i]).mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
        net.eval()
        with torch.no_grad():
            def predict(data):
                return np.concatenate([net(*[t[s:s + 8192] for t in data]).cpu().numpy()
                                       for s in range(0, len(data[0]), 8192)])
            fitted += (predict(train) + centre) / p["ensemble"]
            for k, data in enumerate(others):
                outputs[k] += (predict(data) + centre) / p["ensemble"]
    return fitted, outputs


KEEP = {}  # fitted tree models by job id, for saving a served bundle
LEARNERS = {"lgbm": fit_lgbm, "xgb": fit_xgb, "cat": fit_cat, "mlp": fit_mlp}


def metrics(price, prediction):
    ape = np.abs(prediction - price) / price
    ratio = prediction / price
    return dict(MAE=float(np.abs(prediction - price).mean()), MedAPE=float(np.median(ape)),
                RMSE=float(np.sqrt(((prediction - price) ** 2).mean())),
                R2=float(1 - ((price - prediction) ** 2).sum() / ((price - price.mean()) ** 2).sum()),
                within10=float((ape <= .1).mean()), median_ratio=float(np.median(ratio)),
                COD=float(100 * np.mean(np.abs(ratio - np.median(ratio))) / np.median(ratio)), n=len(price))


def run(job, fold, data, sets, cache):
    start, end, frozen_name = FOLDS[fold]
    numeric, categorical = feature_lists(sets, job["sets"])
    anchor = job.get("anchor")
    needed = list(dict.fromkeys(numeric + categorical + ["sale_id", "sale_date", "sale_price", "nbhd_med_logp_12m",
                                                         "town_med_logp_12m"] + ([anchor] if anchor else [])
                                + (["avs_est"] if job.get("screen") else [])))
    rolling = load(data, "rolling", needed)
    fit_end = pd.Timestamp(start)
    train = rolling[(rolling.sale_date + LAG < fit_end) if fold in EMBARGO else (rolling.sale_date < fit_end)]
    hold = rolling[(rolling.sale_date >= start) & (rolling.sale_date < (pd.Timestamp(end) if end else pd.Timestamp.max))]
    frozen = load(data, frozen_name, needed)
    del rolling
    price = train.sale_price.to_numpy(float)
    if job.get("screen"):  # drop probable non-market transfers from fitting only
        gap = np.abs(np.log(price) - train.avs_est.astype(float).to_numpy())
        keep = ~(gap > job["screen"])
        train, price = train[keep], price[keep]
    if job.get("since"):
        keep = (train.sale_date >= job["since"]).to_numpy()
        train, price = train[keep], price[keep]
    encoder = Encoder(train, numeric, categorical)
    if cache is not None:
        cache[job["id"]] = encoder
    x = encoder(train)
    views = [encoder(hold), encoder(frozen)]
    base = anchor_values(train, anchor)
    y = np.log(price) - base
    weight = None
    if job.get("weight"):
        weight = (price / np.median(price)) ** job["weight"]
        weight = np.clip(weight, .2, 8.0)
        weight /= weight.mean()
    if job.get("halflife"):  # years: older sales count less
        age = (fit_end - train.sale_date).dt.days.to_numpy() / 365.25
        weight = (1.0 if weight is None else weight) * 0.5 ** (age / job["halflife"])
        weight /= weight.mean()
    began = time.time()
    fitted, outputs = LEARNERS[job["learner"]](job, x, y, weight, categorical, views)
    seconds = time.time() - began
    smear = float(np.mean(np.exp(y - fitted)))
    parts, rows = [], []
    for view, frame, output in zip(("rolling", "frozen"), (hold, frozen), outputs):
        logp = np.asarray(output) + anchor_values(frame, anchor)
        parts.append(frame[["sale_id", "sale_date", "sale_price"]].assign(view=view, log_prediction=logp, smear=smear))
        for smeared, factor in (("smear", smear), ("plain", 1.0)):
            scored = frame
            prediction = np.exp(logp) * factor
            mask = np.ones(len(scored), bool)
            if fold == "later":  # test is 2024-25; later months are reported separately
                mask = scored.sale_date.dt.year.isin([2024, 2025]).to_numpy()
            rows.append(dict(job=job["id"], fold=fold, view=view, back=smeared, seconds=round(seconds),
                             features=len(numeric) + len(categorical), fit_rows=len(train),
                             **metrics(scored.sale_price.to_numpy(float)[mask], prediction[mask])))
    return pd.concat(parts, ignore_index=True), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hours", type=float, default=11.0)
    args, _ = parser.parse_known_args()
    jobs = json.loads(args.jobs.read_text()) if args.jobs else EMBEDDED_JOBS
    if args.data is None:  # on Kaggle: find the mounted private dataset
        args.data = next(Path("/kaggle/input").rglob("feature_sets.json")).parent
        args.out = Path("/kaggle/working")
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    sets = json.loads((args.data / "feature_sets.json").read_text())
    results = args.out / "results.csv"
    began = time.time()
    for job in jobs:
        job.setdefault("device", args.device)
        for fold in job.get("folds", ["2022", "2023H1"]):
            target = args.out / f"{job['id']}__{fold}.parquet"
            if target.exists() or time.time() - began > args.hours * 3600:
                continue
            try:
                predictions, rows = run(job, fold, args.data, sets, None)
                predictions.to_parquet(target, index=False)
                pd.DataFrame(rows).to_csv(results, mode="a", header=not results.exists(), index=False)
                shown = [r for r in rows if r["back"] == "smear"]
                print(f"{job['id']:28s} {fold:7s} " + "  ".join(
                    f"{r['view']} MAE {r['MAE']:,.0f} MdAPE {r['MedAPE']:.2%}" for r in shown)
                    + f"  [{rows[0]['seconds']}s]", flush=True)
            except Exception:
                print(f"FAILED {job['id']} {fold}\n{traceback.format_exc()}", flush=True)
    (args.out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    print("all jobs done", flush=True)


EMBEDDED_JOBS = []  # replaced when a Kaggle kernel is packaged

if __name__ == "__main__":
    main()
