"""CS2RB v1.1 aggregate track: height-aware features, both families tuned at every scale.

Follows benchmark/v1_1/PROTOCOL_v1.1.md. The data handling mirrors benchmark/models.py
and benchmark/run_grid.py (frozen splits, nested training subsets drawn with seed 42,
standardisation on training rows, published stopping rules and seeds).

For every map and training scale this script
  1. searches the family's settings on validation log loss with seed 7,
  2. refits the chosen settings with the four published seeds ("tuned"),
  3. optionally fits the published settings on the same features ("published"),
and writes test and holdout probabilities for each fit to OUT/<job>.npz.
Everything is resumable: finished searches and fits are skipped.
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
HEIGHT_COLS = [f"{s}_z_{k}" for s in ("ct", "t") for k in ("mean", "min", "max")]
FEATURES = {"base": AGG_COLS, "height": AGG_COLS + HEIGHT_COLS}
KEY = ["demo_id", "match_id", "round_num", "tick"]
SEEDS = [7, 123, 2024, 31337]
SUBSET_SEED = 42
EPOCHS = 40
XGB_PUBLISHED = dict(max_depth=7, learning_rate=0.05, min_child_weight=1, n_estimators=800)
MLP_PUBLISHED = dict(hidden=[64, 64], alpha=1e-4)
XGB_STAGE1 = [dict(max_depth=d, learning_rate=lr, min_child_weight=1, n_estimators=4000)
              for d in (2, 3, 4, 5, 7) for lr in (0.03, 0.1)]
MLP_GRID = [dict(hidden=[h, h], alpha=a) for h in (64, 128, 256) for a in (1e-4, 1e-3)]


def add_height(df: pd.DataFrame) -> pd.DataFrame:
    alive = np.stack([df[f"p{i}_alive"].to_numpy(np.float32) for i in range(10)], 1) > 0.5
    side = np.stack([df[f"p{i}_side"].to_numpy(np.float32) for i in range(10)], 1) > 0.5
    z = np.stack([df[f"p{i}_z"].to_numpy(np.float32) for i in range(10)], 1)
    if not (side[:, :5].all() and (~side[:, 5:]).all()):
        raise ValueError("token slots are not CT-first")
    new = {}
    for name, sl in (("ct", slice(0, 5)), ("t", slice(5, 10))):
        zz = np.where(alive[:, sl], z[:, sl], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            new[f"{name}_z_mean"] = np.nanmean(zz, axis=1)
            new[f"{name}_z_min"] = np.nanmin(zz, axis=1)
            new[f"{name}_z_max"] = np.nanmax(zz, axis=1)
    return pd.concat([df[KEY + ["label_ct"] + AGG_COLS], pd.DataFrame(new, index=df.index).astype(np.float32)], axis=1)


def read_states(path: Path) -> pd.DataFrame:
    cols = KEY + ["label_ct"] + AGG_COLS + [f"p{i}_{f}" for i in range(10) for f in ("side", "alive", "z")]
    return add_height(pd.read_parquet(path, columns=cols))


def split_ids(meta_dir: Path, map_name: str):
    meta = pd.read_parquet(meta_dir / "matches.parquet")
    meta = meta.loc[meta.map_name == map_name, ["match_id", "datetime_utc"]].copy()
    meta["datetime_utc"] = pd.to_datetime(meta.datetime_utc, utc=True)
    split = pd.read_parquet(meta_dir / "splits.parquet")
    split = split.loc[split.map_name == map_name, ["match_id", "partition"]]
    ordered = meta.merge(split, on="match_id", validate="one_to_one").sort_values(["datetime_utc", "match_id"], kind="stable")
    return [ordered.loc[ordered.partition == p, "match_id"].to_numpy() for p in ["train", "validation", "test"]]


def prep(df, feats, stats=None):
    X = df[feats].to_numpy(dtype=np.float32)
    if stats is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
        sd[sd < 1e-6] = 1.0
        stats = (mu, sd)
    X = np.nan_to_num((X - stats[0]) / stats[1], nan=0.0, posinf=0.0, neginf=0.0)
    return X, df["label_ct"].to_numpy(dtype=np.float32), stats


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log1p(-p)))


def fit_xgb(cfg, seed, threads, Xtr, ytr, Xva, yva):
    import xgboost as xgb
    mdl = xgb.XGBClassifier(subsample=0.9, colsample_bytree=0.9, tree_method="hist", early_stopping_rounds=50,
                            random_state=seed, eval_metric="logloss", n_jobs=threads, **cfg)
    mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return (lambda X: mdl.predict_proba(X)[:, 1]), int(mdl.best_iteration) + 1


def fit_mlp(cfg, seed, Xtr, ytr, Xva, yva):
    from sklearn.neural_network import MLPClassifier
    mdl = MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]), alpha=cfg["alpha"], batch_size=1024,
                        early_stopping=False, random_state=seed)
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
    if state is None:
        raise RuntimeError(f"MLP validation loss stayed non-finite across all {EPOCHS} epochs (seed={seed})")
    return (lambda X: state.predict_proba(X)[:, 1]), best_epoch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import paths as P
    ap.add_argument("--states", type=Path, default=P.STATES)
    ap.add_argument("--holdout-states", type=Path, default=P.HOLDOUT_STATES)
    ap.add_argument("--meta", type=Path, default=P.ROOT / "data", help="folder with matches.parquet, rounds.parquet and splits.parquet")
    ap.add_argument("--out", type=Path, default=P.ROOT / "runs" / "v1_1_fits_rerun", help="where to write the fits (a new folder by default, so any fits in runs/v1_1_fits are kept)")
    ap.add_argument("--maps", nargs="+", default=["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"])
    ap.add_argument("--scales", nargs="+", type=float, default=[0.2, 0.5, 1.0])
    ap.add_argument("--family", choices=["xgboost", "mlp"], required=True)
    ap.add_argument("--what", nargs="+", choices=["tuned", "published"], default=["tuned"])
    ap.add_argument("--features", choices=list(FEATURES), default="height")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits
    feats = FEATURES[a.features]

    def fit(cfg, seed, Xtr, ytr, Xva, yva):
        if a.family == "xgboost":
            return fit_xgb(cfg, seed, a.threads, Xtr, ytr, Xva, yva)
        with threadpool_limits(limits=a.threads):
            return fit_mlp(cfg, seed, Xtr, ytr, Xva, yva)

    for m in a.maps:
        df = read_states(a.states / f"{m}.parquet")
        parts = split_ids(a.meta, m)
        order = np.random.default_rng(SUBSET_SEED).permutation(parts[0])
        va, te = [df.loc[df.match_id.isin(p)] for p in parts[1:]]
        hp = a.holdout_states / f"{m}.parquet"
        ho = read_states(hp) if hp.exists() else None
        for name, frame in (("test", te), ("holdout", ho)):
            kp = a.out / f"keys_{name}_{m}.parquet"
            if frame is not None and not kp.exists():
                frame[KEY + ["label_ct"]].to_parquet(kp, index=False)
        for scale in a.scales:
            chosen = order[:min(len(order), max(10, int(round(scale * len(order)))))]
            tr = df.loc[df.match_id.isin(chosen)]
            Xtr, ytr, st = prep(tr, feats)
            Xva, yva, _ = prep(va, feats, st)
            Xte, yte, _ = prep(te, feats, st)
            Xho, yho = (prep(ho, feats, st)[:2] if ho is not None else (None, None))

            def save(job, cfg, seed, predict, it, t0):
                pt = predict(Xte)
                rec = dict(job=job, map=m, scale=scale, seed=seed, family=a.family, features=a.features, cfg=cfg,
                           val_ll=log_loss(yva, predict(Xva)), test_ll=log_loss(yte, pt), iterations=it,
                           n_train_states=int(len(tr)), n_train_matches=int(len(chosen)), seconds=round(time.monotonic() - t0, 1))
                arrays = dict(p_test=np.asarray(pt, dtype=np.float32), meta=json.dumps(rec))
                if Xho is not None:
                    arrays["p_holdout"] = np.asarray(predict(Xho), dtype=np.float32)
                tmp = a.out / f"{job}.tmp.npz"
                np.savez_compressed(tmp, **arrays)
                tmp.rename(a.out / f"{job}.npz")
                print(json.dumps(rec), flush=True)

            stem = f"{m}__s{scale:g}__{a.family}__{a.features}"
            if "tuned" in a.what:
                logp = a.out / f"search__{stem}.jsonl"
                log = [json.loads(l) for l in logp.read_text().splitlines()] if logp.exists() else []
                done = {json.dumps(r["cfg"], sort_keys=True) for r in log}

                def run(cfg):
                    if json.dumps(cfg, sort_keys=True) in done:
                        return
                    t0 = time.monotonic()
                    predict, it = fit(cfg, 7, Xtr, ytr, Xva, yva)
                    rec = dict(map=m, scale=scale, cfg=cfg, val_ll=log_loss(yva, predict(Xva)), iterations=it,
                               seconds=round(time.monotonic() - t0, 1))
                    log.append(rec)
                    done.add(json.dumps(cfg, sort_keys=True))
                    with logp.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)

                if a.family == "xgboost":
                    for cfg in XGB_STAGE1:
                        run(cfg)
                    b = min([r for r in log if r["cfg"]["min_child_weight"] == 1], key=lambda r: r["val_ll"])["cfg"]
                    run(dict(b, min_child_weight=10))
                else:
                    for cfg in MLP_GRID:
                        run(cfg)
                best = min(log, key=lambda r: r["val_ll"])["cfg"]
                for seed in SEEDS:
                    job = f"{stem}__tuned__seed{seed}"
                    if not (a.out / f"{job}.npz").exists():
                        t0 = time.monotonic()
                        predict, it = fit(best, seed, Xtr, ytr, Xva, yva)
                        save(job, best, seed, predict, it, t0)
            if "published" in a.what:
                cfg = XGB_PUBLISHED if a.family == "xgboost" else MLP_PUBLISHED
                for seed in SEEDS:
                    job = f"{stem}__published__seed{seed}"
                    if not (a.out / f"{job}.npz").exists():
                        t0 = time.monotonic()
                        predict, it = fit(cfg, seed, Xtr, ytr, Xva, yva)
                        save(job, cfg, seed, predict, it, t0)


if __name__ == "__main__":
    main()
