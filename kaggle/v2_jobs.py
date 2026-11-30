"""Write the first-round search jobs: python kaggle/v2_jobs.py OUT_DIR"""
import json
import sys
from pathlib import Path

EXTRA = ["history", "nearby", "av_strict", "av_recent", "permits", "violations"]
ALL = ["base", *EXTRA]
STRICT = [s for s in ALL if s != "av_recent"]


def job(name, learner, sets, **options):
    return {"id": name, "learner": learner, "sets": sets, **options}


def lgbm_ablation():
    rows = [job("L_base", "lgbm", ["base"])]
    rows += [job(f"L_base+{name}", "lgbm", ["base", name]) for name in EXTRA]
    rows += [job("L_strict", "lgbm", STRICT), job("L_all", "lgbm", ALL),
             job("L_strict_anchor", "lgbm", STRICT, anchor="avs_est"),
             job("L_all_anchor", "lgbm", ALL, anchor="avr_est")]
    return rows


def cat():
    rows = [job("C_base", "cat", ["base"]), job("C_strict", "cat", STRICT), job("C_all", "cat", ALL),
            job("C_strict_anchor", "cat", STRICT, anchor="avs_est"),
            job("C_all_anchor", "cat", ALL, anchor="avr_est")]
    variants = {
        "d10": {"params": {"depth": 10, "iterations": 5000}},
        "d6_long": {"params": {"depth": 6, "iterations": 12000, "learning_rate": .06}},
        "slow": {"params": {"depth": 8, "iterations": 10000, "learning_rate": .03}},
        "huber": {"params": {"loss_function": "Huber:delta=0.15"}},
        "w30": {"weight": .3}, "screen": {"screen": 1.2},
        "coded": {"native": False}, "reg": {"params": {"l2_leaf_reg": 15, "random_strength": 2}},
    }
    rows += [job(f"C_strict_{k}", "cat", STRICT, **v) for k, v in variants.items()]
    return rows


def xgb():
    rows = [job("X_strict", "xgb", STRICT), job("X_all", "xgb", ALL),
            job("X_strict_anchor", "xgb", STRICT, anchor="avs_est")]
    variants = {
        "d7": {"params": {"max_depth": 7, "n_estimators": 4000}},
        "d11": {"params": {"max_depth": 11, "n_estimators": 1800, "min_child_weight": 20}},
        "huber": {"params": {"objective": "reg:pseudohubererror", "huber_slope": .15, "min_child_weight": 1}},
        "w30": {"weight": .3},
    }
    rows += [job(f"X_strict_{k}", "xgb", STRICT, **v) for k, v in variants.items()]
    return rows


def mlp():
    rows = [job("N_base", "mlp", ["base"]), job("N_strict", "mlp", STRICT), job("N_all", "mlp", ALL),
            job("N_strict_anchor", "mlp", STRICT, anchor="avs_est"),
            job("N_all_anchor", "mlp", ALL, anchor="avr_est")]
    variants = {
        "wide": {"width": 640, "blocks": 3, "dropout": .25},
        "deep": {"width": 256, "blocks": 6},
        "long": {"epochs": 80},
        "l1": {"loss": "l1"},
        "plain": {"periods": 4, "sigma": .02},
        "sharp": {"sigma": .5, "periods": 16},
        "small_batch": {"batch": 512, "lr": 1e-3},
    }
    rows += [job(f"N_strict_anchor_{k}", "mlp", STRICT, anchor="avs_est", params=v) for k, v in variants.items()]
    return rows


# round 2: stationary assessment features (compared with recently sold neighbours) and county permits
CORE = ["base", "permits", "county_permits"]
FULL_STRICT = [*CORE, "violations", "history", "nearby", "av2_strict"]
FULL_ALL = [*FULL_STRICT, "av2_recent"]


def lgbm_round2():
    def j(name, sets, **options):
        return job(name, "lgbm", sets, **options)

    ccao = dict(n_estimators=2800, learning_rate=.02, num_leaves=235, max_depth=9, colsample_bytree=.4,
                min_child_samples=8, reg_alpha=.35, reg_lambda=.04)
    return [
        j("L2_core", CORE),
        j("L2_core+av2_strict", [*CORE, "av2_strict"]),
        j("L2_core+av2_recent", [*CORE, "av2_recent"]),
        j("L2_strict", FULL_STRICT),
        j("L2_all", FULL_ALL),
        j("L2_strict_anchor", FULL_STRICT, anchor="avs_peer_est"),
        j("L2_all_anchor", FULL_ALL, anchor="avr_peer_est"),
        j("L2_strict_ccao", FULL_STRICT, params=ccao),
        j("L2_strict_huberlin", FULL_STRICT, params=dict(objective="huber", alpha=.15, linear_tree=True,
                                                         linear_lambda=2.0, num_leaves=63, n_estimators=1600)),
        j("L2_strict_w30", FULL_STRICT, weight=.3),
        j("L2_strict_screen", FULL_STRICT, screen=1.2),
    ]


def lgbm_search(trials=12, seed=7):
    """Random search on the strict feature set around the best round-2 setting."""
    import random

    rng = random.Random(seed)
    space = dict(num_leaves=[127, 191, 255, 383], learning_rate=[.015, .02, .03], n_estimators=[2400, 3200],
                 colsample_bytree=[.25, .35, .5, .65], min_child_samples=[5, 10, 20, 40], reg_lambda=[0.0, 1.0, 5.0],
                 reg_alpha=[0.0, .3, 1.0], path_smooth=[0.0, 1.0, 10.0], max_bin=[255, 511],
                 cat_smooth=[10.0, 25.0, 60.0], extra_trees=[False, False, False, True])
    rows = []
    for i in range(trials):
        params = {k: rng.choice(v) for k, v in space.items()}
        params["min_data_in_bin"] = 3
        if i % 4 == 3:
            params.update(objective="huber", alpha=rng.choice([.05, .1, .2]))
        rows.append(job(f"L3_search{i:02d}", "lgbm", FULL_STRICT, params=params))
    return rows


# best round-3 trial (L3_search03)
BEST = dict(objective="huber", alpha=.2, num_leaves=191, learning_rate=.03, n_estimators=2400, colsample_bytree=.5,
            min_child_samples=10, reg_lambda=0.0, reg_alpha=1.0, path_smooth=10.0, max_bin=255, cat_smooth=25.0,
            min_data_in_bin=3)


def lgbm_round4():
    """One change at a time around the best search trial."""
    def j(name, sets=FULL_STRICT, change=None, **options):
        return job(f"L4_{name}", "lgbm", sets, params={**BEST, **(change or {})}, **options)

    return [
        j("all", FULL_ALL),
        j("long", change=dict(n_estimators=4800, learning_rate=.022)),
        j("alpha10", change=dict(alpha=.1)),
        j("alpha35", change=dict(alpha=.35)),
        j("col30", change=dict(colsample_bytree=.3)),
        j("leaves383", change=dict(num_leaves=383)),
        j("w30", weight=.3),
        j("decay6", halflife=6),
        j("decay3", halflife=3),
        j("since2018", since="2018-01-01"),
        j("nbhd_anchor", anchor="nbhd_med_logp_12m"),
        j("seed1", seed=1),
        j("seed2", seed=2),
    ]


def mlp_round2():
    """Round 1 favoured a wide net, plain periodic embeddings, small batches and short training."""
    wide = dict(width=640, blocks=3, dropout=.25, periods=4, sigma=.02, epochs=30)

    def j(name, sets=FULL_STRICT, change=None, **options):
        return job(f"N_r2_{name}", "mlp", sets, params={**wide, **(change or {})}, **options)

    return [
        j("wide"),
        j("wide_all", FULL_ALL),
        j("anchor", anchor="nbhd_med_logp_12m"),
        j("anchor_all", FULL_ALL, anchor="nbhd_med_logp_12m"),
        j("small_batch", change=dict(batch=512, lr=1e-3)),
        j("short", change=dict(epochs=18)),
        j("l1", change=dict(loss="l1")),
        j("narrow_reg", change=dict(width=384, dropout=.35, decay=6e-2)),
    ]


def mlp_round3():
    """Combine the round-2 winners: neighbourhood anchor, short training, narrower regularised net."""
    wide = dict(width=640, blocks=3, dropout=.25, periods=4, sigma=.02, epochs=18)
    narrow = {**wide, "width": 384, "dropout": .35, "decay": 6e-2}
    anchor = "nbhd_med_logp_12m"

    def j(name, params, sets=FULL_STRICT, **options):
        return job(f"N_r3_{name}", "mlp", sets, params=params, **options)

    return [
        j("anchor_short_narrow", narrow, anchor=anchor),
        j("anchor_short_wide", wide, anchor=anchor),
        j("short_narrow", narrow),
        j("anchor_narrow", {**narrow, "epochs": 30}, anchor=anchor),
        j("anchor_short_narrow_l1", {**narrow, "loss": "l1"}, anchor=anchor),
        j("anchor_epochs12", {**narrow, "epochs": 12}, anchor=anchor),
        j("anchor_short_narrow_seed", narrow, anchor=anchor, seed=100),
        j("anchor_short_narrow_p8", {**narrow, "periods": 8, "sigma": .05}, anchor=anchor),
        j("anchor_short_narrow_w30", narrow, anchor=anchor, weight=.3),
    ]


def trees_round2():
    """XGBoost and CatBoost around the round-1 winners, on the round-2 features."""
    def j(name, learner, params, sets=FULL_STRICT):
        return job(name, learner, sets, params=params)

    slow = dict(depth=8, iterations=10000, learning_rate=.03)
    return [
        j("X2_d7", "xgb", dict(max_depth=7, n_estimators=4000)),
        j("X2_d9", "xgb", {}),
        j("X2_d9_col35", "xgb", dict(colsample_bytree=.35, n_estimators=3500)),
        j("X2_d9_slow", "xgb", dict(learning_rate=.015, n_estimators=5000, colsample_bytree=.4)),
        j("X2_d7_all", "xgb", dict(max_depth=7, n_estimators=4000), FULL_ALL),
        j("C2_slow", "cat", slow),
        j("C2_slow_reg", "cat", {**slow, "l2_leaf_reg": 15, "random_strength": 2}),
        j("C2_slow_all", "cat", slow, FULL_ALL),
    ]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in {"lgbm": lgbm_ablation(), "lgbm2": lgbm_round2(), "lgbm3": lgbm_search(),
                       "lgbm4": lgbm_round4(), "cat_xgb": cat() + xgb(), "mlp": mlp(), "mlp2": mlp_round2(),
                       "mlp3": mlp_round3(), "trees2": trees_round2()}.items():
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1))
        print(name, len(rows))
