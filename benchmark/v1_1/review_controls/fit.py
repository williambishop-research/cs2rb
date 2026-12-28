"""Review controls for CS2RB: refit the aggregate models with extra team-level features.

Mirrors benchmark/models.py and benchmark/run_grid.py (same splits, nested training
subsets, standardisation, stopping rules and seeds) so that the base variant
reproduces the archived fits. Only the feature list (and, for control 3, the
XGBoost settings) changes.

Feature variants
  base   the 28 published aggregate features
  hp     base + each side's five player health values, sorted high to low (10)
  z      base + each side's mean / min / max height of living players (6)
  hpz    base + both (16)

Each fit writes OUT/<job_id>.npz with test probabilities, validation and test
log loss, and the stopping iteration. Keys of the test rows are written once
per map to OUT/keys_<map>.parquet.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

AGG_COLS = [
    "ct_alive", "t_alive", "ct_hp", "t_hp", "elapsed_s",
    "planted", "time_since_plant", "site_a", "site_b",
    "ct_equip", "t_equip", "ct_buy", "t_buy", "is_pistol",
    "ct_min_dA", "ct_min_dB", "t_min_dA", "t_min_dB",
    "ct_mean_dA", "ct_mean_dB", "t_mean_dA", "t_mean_dB",
    "ct_spread", "t_spread", "ct_on_site", "t_on_site",
    "ct_z_spread", "t_z_spread",
]
HP_COLS = [f"{s}_hp_s{j}" for s in ("ct", "t") for j in range(1, 6)]
Z_COLS = [f"{s}_z_{k}" for s in ("ct", "t") for k in ("mean", "min", "max")]
VARIANTS = {"base": AGG_COLS, "hp": AGG_COLS + HP_COLS, "z": AGG_COLS + Z_COLS,
            "hpz": AGG_COLS + HP_COLS + Z_COLS}
KEY = ["demo_id", "match_id", "round_num", "tick"]
SUBSET_SEED = 42
EPOCHS = 40


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    hp = np.stack([df[f"p{i}_hp"].to_numpy(np.float32) for i in range(10)], 1)
    alive = np.stack([df[f"p{i}_alive"].to_numpy(np.float32) for i in range(10)], 1) > 0.5
    side = np.stack([df[f"p{i}_side"].to_numpy(np.float32) for i in range(10)], 1) > 0.5
    z = np.stack([df[f"p{i}_z"].to_numpy(np.float32) for i in range(10)], 1)
    # slots 0-4 are CT and 5-9 are T by construction; check rather than assume
    if not (side[:, :5].all() and (~side[:, 5:]).all()):
        raise ValueError("token slots are not CT-first")
    new = {}
    for name, sl in (("ct", slice(0, 5)), ("t", slice(5, 10))):
        srt = -np.sort(-hp[:, sl], axis=1)
        for j in range(5):
            new[f"{name}_hp_s{j + 1}"] = srt[:, j]
        zz = np.where(alive[:, sl], z[:, sl], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            new[f"{name}_z_mean"] = np.nanmean(zz, axis=1)
            new[f"{name}_z_min"] = np.nanmin(zz, axis=1)
            new[f"{name}_z_max"] = np.nanmax(zz, axis=1)
    return pd.concat([df[KEY + ["label_ct"] + AGG_COLS], pd.DataFrame(new, index=df.index).astype(np.float32)], axis=1)


def load_map(states: Path, meta_dir: Path, map_name: str):
    cols = KEY + ["label_ct"] + AGG_COLS + [f"p{i}_{f}" for i in range(10) for f in ("side", "hp", "alive", "z")]
    df = pd.read_parquet(states / f"{map_name}.parquet", columns=cols)
    meta = pd.read_parquet(meta_dir / "matches.parquet")
    meta = meta.loc[meta.map_name == map_name, ["match_id", "datetime_utc"]].copy()
    meta["datetime_utc"] = pd.to_datetime(meta.datetime_utc, utc=True)
    split = pd.read_parquet(meta_dir / "splits.parquet")
    split = split.loc[split.map_name == map_name, ["match_id", "partition"]]
    dm = meta.merge(split, on="match_id", validate="one_to_one")
    ordered = dm.sort_values(["datetime_utc", "match_id"], kind="stable")
    parts = [ordered.loc[ordered.partition == p, "match_id"].to_numpy() for p in ["train", "validation", "test"]]
    return add_features(df), parts


def prep_xy(df, feats, stats=None):
    X = df[feats].to_numpy(dtype=np.float32)
    if stats is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(X, 0)
            sd = np.nanstd(X, 0)
        sd[sd < 1e-6] = 1.0
        stats = {"mu": mu, "sd": sd}
    X = np.nan_to_num((X - stats["mu"]) / stats["sd"], nan=0.0, posinf=0.0, neginf=0.0)
    return X, df["label_ct"].to_numpy(dtype=np.float32), stats


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log1p(-p)))


def fit_xgb(cfg, seed, threads, Xtr, ytr, Xva, yva, Xte):
    import xgboost as xgb
    params = dict(n_estimators=800, learning_rate=0.05, max_depth=7)
    params.update(cfg)
    mdl = xgb.XGBClassifier(subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                            early_stopping_rounds=50, random_state=seed, eval_metric="logloss",
                            n_jobs=threads, **params)
    mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return mdl.predict_proba(Xva)[:, 1], mdl.predict_proba(Xte)[:, 1], int(mdl.best_iteration) + 1


def fit_mlp(cfg, seed, Xtr, ytr, Xva, yva, Xte):
    from sklearn.neural_network import MLPClassifier
    mdl = MLPClassifier(hidden_layer_sizes=tuple(cfg.get("hidden", (64, 64))), alpha=cfg.get("alpha", 1e-4),
                        batch_size=1024, early_stopping=False, random_state=seed)
    best, state, stale, best_epoch = np.inf, None, 0, None
    for epoch in range(EPOCHS):
        mdl.partial_fit(Xtr, ytr, classes=np.array([0, 1]))
        loss = log_loss(yva, mdl.predict_proba(Xva)[:, 1])
        if loss < best - 1e-4:
            best, state, stale, best_epoch = loss, copy.deepcopy(mdl), 0, epoch + 1
        else:
            stale += 1
            if stale >= 5:
                break
    return state.predict_proba(Xva)[:, 1], state.predict_proba(Xte)[:, 1], best_epoch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[7, 123, 2024, 31337])
    ap.add_argument("--models", nargs="+", default=["xgboost"])
    ap.add_argument("--variants", nargs="+", default=["base"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cfg", type=str, default="{}", help="JSON of model settings that override the published defaults")
    ap.add_argument("--tag", type=str, default="", help="suffix for job ids when --cfg is not the default")
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits
    for m in a.maps:
        df, parts = load_map(a.states, a.meta, m)
        order = np.random.default_rng(SUBSET_SEED).permutation(parts[0])
        va, te = [df.loc[df.match_id.isin(p)] for p in parts[1:]]
        kp = a.out / f"keys_{m}.parquet"
        if not kp.exists():
            te[KEY + ["label_ct"]].to_parquet(kp, index=False)
        for scale in a.scales:
            chosen = order[:min(len(order), max(10, int(round(scale * len(order)))))]
            tr = df.loc[df.match_id.isin(chosen)]
            for variant in a.variants:
                feats = VARIANTS[variant]
                Xtr, ytr, st = prep_xy(tr, feats)
                Xva, yva, _ = prep_xy(va, feats, st)
                Xte, yte, _ = prep_xy(te, feats, st)
                for model in a.models:
                    for seed in a.seeds:
                        job = f"{m}__s{scale:g}__seed{seed}__{model}__{variant}{a.tag}"
                        dest = a.out / f"{job}.npz"
                        if dest.exists():
                            continue
                        t0 = time.monotonic()
                        if model == "xgboost":
                            pv, pt, it = fit_xgb(cfg, seed, a.threads, Xtr, ytr, Xva, yva, Xte)
                        elif model == "mlp":
                            with threadpool_limits(limits=a.threads):
                                pv, pt, it = fit_mlp(cfg, seed, Xtr, ytr, Xva, yva, Xte)
                        else:
                            raise ValueError(model)
                        rec = dict(job=job, map=m, scale=scale, seed=seed, model=model, variant=variant, cfg=cfg,
                                   val_ll=log_loss(yva, pv), test_ll=log_loss(yte, pt), iterations=it,
                                   n_train_states=int(len(tr)), n_train_matches=int(len(chosen)),
                                   seconds=round(time.monotonic() - t0, 1))
                        tmp = a.out / f"{job}.tmp.npz"
                        np.savez_compressed(tmp, p_test=np.asarray(pt, dtype=np.float64), meta=json.dumps(rec))
                        tmp.rename(dest)
                        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
