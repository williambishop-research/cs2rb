"""Score the review controls against the archived CS2RB fits.

Per-state log loss is averaged over the four seeds of each model (the paper's
benchmark score). Contrasts are paired on the same test states and pooled over
maps; uncertainty is the paper's match bootstrap (10,000 resamples of whole
matches, seed 42, a match on several maps is one unit). Intervals are therefore
conditional on the fitted models, exactly as in the paper; the spread of the
four per-seed estimates is reported next to each one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["demo_id", "match_id", "round_num", "tick"]
SEEDS = [7, 123, 2024, 31337]
MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"]


def loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


class Store:
    def __init__(self, out: Path, arch: Path, repo: Path):
        self.out, self.arch, self.repo = out, arch, repo
        self.keys = {}

    def key(self, m):
        if m not in self.keys:
            self.keys[m] = pd.read_parquet(self.out / f"keys_{m}.parquet")
        return self.keys[m]

    def y(self, m):
        return self.key(m).label_ct.to_numpy(np.float64)

    def new(self, m, scale, model, variant, tag=""):
        """Losses (states x seeds) and mean validation loss for one of the review fits."""
        cols, val = [], []
        for s in SEEDS:
            z = np.load(self.out / f"{m}__s{scale:g}__seed{s}__{model}__{variant}{tag}.npz")
            cols.append(loss(self.y(m), z["p_test"]))
            val.append(json.loads(str(z["meta"]))["val_ll"])
        return np.column_stack(cols), float(np.mean(val))

    def archived(self, m, scale, model):
        cols, val = [], []
        k = self.key(m)[KEY].to_numpy()
        for s in SEEDS:
            job = f"{m}__s{scale:g}__seed{s}__{model}"
            f = pd.read_parquet(self.arch / "v1_full" / "jobs" / job / "test_predictions.parquet")
            if not (f[KEY].to_numpy() == k).all():
                raise ValueError(f"row order differs: {job}")
            cols.append(loss(self.y(m), f.probability.to_numpy()))
            val.append(json.loads((self.repo / "results" / "jobs" / job / "metrics.json").read_text())["val"]["log_loss"])
        return np.column_stack(cols), float(np.mean(val))

    def archived_tuned(self, m, family="xgboost"):
        f = pd.read_parquet(self.arch / "stress_tuning" / m / f"tuned_{family}_test_predictions.parquet")
        f = f.set_index(KEY).loc[pd.MultiIndex.from_frame(self.key(m)[KEY])]
        return np.column_stack([loss(self.y(m), f[f"p_seed{s}"].to_numpy()) for s in SEEDS]), None


def cluster_bootstrap(match_ids, values, n_boot=10000, seed=42):
    values = np.asarray(values, dtype=np.float64)
    ids, inv = np.unique(np.asarray(match_ids), return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    totals = np.column_stack([np.bincount(inv, weights=values[:, i]) for i in range(values.shape[1])])
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, values.shape[1]))
    for i in range(n_boot):
        ix = rng.integers(len(ids), size=len(ids))
        draws[i] = totals[ix].sum(axis=0) / counts[ix].sum()
    return values.mean(axis=0), np.quantile(draws, .025, axis=0), np.quantile(draws, .975, axis=0)


def report(title, names, parts, digits=2):
    """parts: list of (match_ids, matrix[states, contrasts, seeds]) per map."""
    ids = np.concatenate([p[0] for p in parts])
    cube = np.concatenate([p[1] for p in parts])          # states x contrasts x seeds
    pt, lo, hi = cluster_bootstrap(ids, cube.mean(axis=2))
    seed_pts = cube.mean(axis=0)                           # contrasts x seeds
    rows = []
    print(f"\n{title}")
    for i, n in enumerate(names):
        sp = seed_pts[i] * 1e3
        print(f"  {n:58s} {pt[i]*1e3:+7.{digits}f} [{lo[i]*1e3:+.{digits}f}, {hi[i]*1e3:+.{digits}f}]   seeds {np.round(sp, 2).tolist()}  seedSD {np.std(sp, ddof=1):.2f}")
        rows.append({"contrast": n, "point": pt[i] * 1e3, "lo95": lo[i] * 1e3, "hi95": hi[i] * 1e3,
                     "seed_points": sp.tolist(), "seed_sd": float(np.std(sp, ddof=1))})
    return {"title": title, "n_states": int(len(ids)), "n_matches": int(len(np.unique(ids))), "rows": rows}
