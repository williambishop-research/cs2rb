"""Control 3: tune XGBoost on validation loss at a given training scale.

The paper tuned XGBoost only at 100% of training matches, over
max_depth {5, 7, 9} x learning_rate {0.03, 0.1} x min_child_weight {1, 10}.
This script runs the same search at any scale, optionally extended to
shallower trees, on the 28 published features (seed 7, validation loss only),
then refits the chosen settings with the four published seeds on the base
features and on the extended feature set.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fit as F  # noqa: E402

SEEDS = [7, 123, 2024, 31337]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--depths", nargs="+", type=int, default=[3, 4, 5, 7, 9])
    ap.add_argument("--lrs", nargs="+", type=float, default=[0.03, 0.1])
    ap.add_argument("--mcws", nargs="+", type=int, default=[1, 10])
    ap.add_argument("--refit-variants", nargs="+", default=["base", "hpz"])
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    grid = [dict(max_depth=d, learning_rate=lr, min_child_weight=w, n_estimators=2000)
            for d, lr, w in product(a.depths, a.lrs, a.mcws)]
    for m in a.maps:
        logp = a.out / f"search_{m}__s{a.scale:g}{a.tag}.json"
        df, parts = F.load_map(a.states, a.meta, m)
        order = np.random.default_rng(F.SUBSET_SEED).permutation(parts[0])
        chosen_ids = order[:min(len(order), max(10, int(round(a.scale * len(order)))))]
        tr = df.loc[df.match_id.isin(chosen_ids)]
        va, te = [df.loc[df.match_id.isin(p)] for p in parts[1:]]
        kp = a.out / f"keys_{m}.parquet"
        if not kp.exists():
            te[F.KEY + ["label_ct"]].to_parquet(kp, index=False)
        mats = {}
        for v in set(["base"] + a.refit_variants):
            Xtr, ytr, st = F.prep_xy(tr, F.VARIANTS[v])
            Xva, yva, _ = F.prep_xy(va, F.VARIANTS[v], st)
            Xte, yte, _ = F.prep_xy(te, F.VARIANTS[v], st)
            mats[v] = (Xtr, ytr, Xva, yva, Xte, yte)
        if logp.exists():
            log = json.loads(logp.read_text())
        else:
            log = []
            Xtr, ytr, Xva, yva, Xte, yte = mats["base"]
            for cfg in grid:
                t0 = time.monotonic()
                pv, pt, it = F.fit_xgb(cfg, 7, a.threads, Xtr, ytr, Xva, yva, Xte)
                rec = dict(map=m, scale=a.scale, cfg=cfg, val_ll=F.log_loss(yva, pv), test_ll=F.log_loss(yte, pt),
                           iterations=it, seconds=round(time.monotonic() - t0, 1))
                log.append(rec)
                print(json.dumps(rec), flush=True)
            logp.write_text(json.dumps(log, indent=1))
        best = min(log, key=lambda r: r["val_ll"])
        print(json.dumps({"map": m, "scale": a.scale, "chosen": best["cfg"], "val_ll": best["val_ll"]}), flush=True)
        for v in a.refit_variants:
            Xtr, ytr, Xva, yva, Xte, yte = mats[v]
            for seed in SEEDS:
                job = f"{m}__s{a.scale:g}__seed{seed}__xgboost__{v}{a.tag}"
                dest = a.out / f"{job}.npz"
                if dest.exists():
                    continue
                t0 = time.monotonic()
                pv, pt, it = F.fit_xgb(best["cfg"], seed, a.threads, Xtr, ytr, Xva, yva, Xte)
                rec = dict(job=job, map=m, scale=a.scale, seed=seed, model="xgboost", variant=v, cfg=best["cfg"],
                           val_ll=F.log_loss(yva, pv), test_ll=F.log_loss(yte, pt), iterations=it,
                           n_train_states=int(len(tr)), n_train_matches=int(len(chosen_ids)),
                           seconds=round(time.monotonic() - t0, 1))
                tmp = a.out / f"{job}.tmp.npz"
                np.savez_compressed(tmp, p_test=np.asarray(pt, dtype=np.float64), meta=json.dumps(rec))
                tmp.rename(dest)
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
