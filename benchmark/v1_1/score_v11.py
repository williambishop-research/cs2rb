"""Scoring for the CS2RB v1.1 analysis (see PROTOCOL_v1.1.md).

Score: per-state log loss averaged over the four seeds of a model, differences paired on
the same states, pooled over maps (state-weighted), as in v1.0.

Uncertainty: the v1.0 match bootstrap (10,000 resamples of whole matches, seed 42, a match on
several maps resampled as one unit) gives a standard error for test-match sampling. Seed
variation adds the standard deviation of the four per-seed estimates divided by 2. The two are
combined in quadrature and the 95% interval uses a t quantile with Welch-Satterthwaite degrees
of freedom (bootstrap component treated as known, seed component with 3 degrees of freedom).
"""
from __future__ import annotations

import atexit
import io
import json
import zipfile
from pathlib import Path

import numpy as np

KEY = ["demo_id", "match_id", "round_num", "tick"]
SEEDS = [7, 123, 2024, 31337]
MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"]
HOLDOUT_MAPS = [m for m in MAPS if m != "de_overpass"]
NAMES = {"de_dust2": "Dust2", "de_mirage": "Mirage", "de_inferno": "Inferno", "de_ancient": "Ancient",
         "de_nuke": "Nuke", "de_anubis": "Anubis", "de_overpass": "Overpass"}
SET_NAMES = {"deepsets": "Deep Sets", "settransformer": "Set Transformer"}
N_BOOT, BOOT_SEED = 10000, 42


_ZIPS = {}


def _close_zips():
    for z in _ZIPS.values():
        try:
            z.close()
        except Exception:
            pass
    _ZIPS.clear()


atexit.register(_close_zips)


def load_fit(out: Path, name: str):
    """Arrays of one fit: p_test, p_holdout (six maps) and meta. `name` is '<map>__s<scale>__<family>__<features>__<what>__seed<seed>.npz'.
    The fit is read from its own file if present (as fit_v11.py writes it), otherwise from the archive
    '<map>__s<scale>__<family>.zip' in the same folder (one archive per map, scale and family)."""
    f = Path(out) / name
    if f.exists():
        return np.load(f)
    arc = Path(out) / ("__".join(name.split("__")[:3]) + ".zip")
    if arc not in _ZIPS:
        _ZIPS[arc] = zipfile.ZipFile(arc)
    return np.load(io.BytesIO(_ZIPS[arc].read(name)))


def loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


class Data:
    """Per-state losses (states x seeds) for every model, on the test period or the holdout."""

    def __init__(self, out: Path, runs: Path, cache: Path, repo: Path, base_out: Path | None = None):
        self.out, self.runs, self.cache, self.repo, self.base_out = out, runs, cache, repo, base_out
        self._keys, self._npz = {}, {}
        self.selection = json.loads((repo / "results" / "evaluation" / "selection.json").read_text())["choices"]

    def keys(self, split, m):
        import pandas as pd
        if (split, m) not in self._keys:
            self._keys[(split, m)] = pd.read_parquet(self.out / f"keys_{split}_{m}.parquet")
        return self._keys[(split, m)]

    def y(self, split, m):
        return self.keys(split, m).label_ct.to_numpy(np.float64)

    def matches(self, split, m):
        return self.keys(split, m).match_id.to_numpy()

    def _cache(self, name, split, m):
        if name not in self._npz:
            z = np.load(self.cache / name)
            if not (z["keys"] == self.keys(split, m)[KEY].to_numpy(np.int64)).all():
                raise ValueError(f"row order differs: {name}")
            self._npz[name] = z
        return self._npz[name]

    def agg(self, split, m, scale, family, what="tuned", features="height"):
        """Review fits. Returns (losses, mean validation loss, chosen settings)."""
        cols, val, cfg = [], [], None
        for s in SEEDS:
            z = load_fit(self.out, f"{m}__s{scale:g}__{family}__{features}__{what}__seed{s}.npz")
            cols.append(loss(self.y(split, m), z["p_test" if split == "test" else "p_holdout"]))
            meta = json.loads(str(z["meta"]))
            val.append(meta["val_ll"])
            cfg = meta["cfg"]
        return np.column_stack(cols), float(np.mean(val)), cfg

    def setm(self, split, m, scale, family, nospace=False):
        """Archived v1.0 set-model predictions."""
        import pandas as pd
        y, cols = self.y(split, m), []
        for s in SEEDS:
            job = f"{m}__s{scale:g}__seed{s}__{family}" + ("_nospace" if nospace else "")
            if split == "holdout":
                p = self._cache(f"holdout_{m}.npz", split, m)[job]
            elif nospace:
                p = self._cache(f"nospace_{m}.npz", split, m)[job]
            elif scale == 0.5:
                p = self._cache(f"test50_{m}.npz", split, m)[job]
            else:
                f = pd.read_parquet(self.runs / "v1_full" / "jobs" / job / "test_predictions.parquet")
                if not (f[KEY].to_numpy() == self.keys(split, m)[KEY].to_numpy()).all():
                    raise ValueError(f"row order differs: {job}")
                p = f.probability.to_numpy()
            cols.append(loss(y, p))
        return np.column_stack(cols)

    def selected_set(self, m, scale):
        return self.selection[f"{m}__s{scale:g}"]["tokens"]

    def v10_aggregate(self, m, scale):
        return self.selection[f"{m}__s{scale:g}"]["aggregate"]

    def selected_agg(self, m, scale, what="tuned", features="height"):
        """v1.1 rule: the aggregate family with the lower mean validation loss over four seeds."""
        v = {f: self.agg("test", m, scale, f, what, features)[1] for f in ("xgboost", "mlp")}
        return min(v, key=v.get)


def _cluster_totals(match_ids, V, W):
    ids, inv = np.unique(match_ids, return_inverse=True)
    num = np.column_stack([np.bincount(inv, weights=V[:, i] * W[:, i], minlength=len(ids)) for i in range(V.shape[1])])
    den = np.column_stack([np.bincount(inv, weights=W[:, i], minlength=len(ids)) for i in range(V.shape[1])])
    return num, den


def estimate(parts, names, weights=None, return_draws=False, scale=1e3):
    """parts: list over maps of (match_ids, cube[states, contrasts, seeds]).
    weights: optional list over maps of arrays [states, contrasts] (state weights or 0/1 slice masks)."""
    ids = np.concatenate([p[0] for p in parts])
    cube = np.concatenate([p[1] for p in parts])
    W = np.ones(cube.shape[:2]) if weights is None else np.concatenate(weights).astype(np.float64)
    den_all = W.sum(axis=0)
    point = (cube.mean(axis=2) * W).sum(axis=0) / den_all
    seed_pts = (cube * W[:, :, None]).sum(axis=0) / den_all[:, None]          # contrasts x seeds
    num, den = _cluster_totals(ids, cube.mean(axis=2), W)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((N_BOOT, cube.shape[1]))
    for i in range(N_BOOT):
        ix = rng.integers(num.shape[0], size=num.shape[0])
        draws[i] = num[ix].sum(axis=0) / den[ix].sum(axis=0)
    rows = {}
    n_matches = int(len(np.unique(ids)))
    for i, n in enumerate(names):
        rows[n] = combine(point[i], draws[:, i], seed_pts[i], scale=scale)
        rows[n].update(states=float(den_all[i]), matches=n_matches)
    return (rows, draws, seed_pts) if return_draws else rows


def combine(point, draws, seed_pts, scale=1e3):
    """Total uncertainty for one estimate: bootstrap standard error plus seed standard error, t interval."""
    from scipy import stats
    se_boot = float(np.std(draws, ddof=1))
    k = len(seed_pts)
    sd_seed = float(np.std(seed_pts, ddof=1)) if k > 1 else 0.0
    se_seed = sd_seed / np.sqrt(k) if k > 1 else 0.0
    se = float(np.sqrt(se_boot ** 2 + se_seed ** 2))
    dof = se ** 4 / (se_seed ** 4 / (k - 1)) if se_seed > 0 else np.inf
    t = float(stats.t.ppf(0.975, min(max(dof, 1.0), 1e9)))
    return dict(point=float(point) * scale, lo=(float(point) - t * se) * scale, hi=(float(point) + t * se) * scale,
                se=se * scale, se_boot=se_boot * scale, sd_seed=sd_seed * scale, dof=float(min(dof, 1e9)),
                boot_lo=float(np.quantile(draws, .025)) * scale, boot_hi=float(np.quantile(draws, .975)) * scale,
                seed_points=(np.asarray(seed_pts, dtype=float) * scale).tolist())


def fmt(r, digits=2):
    return f"{r['point']:+.{digits}f} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]".replace("-", "−")


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        mk = idx == b
        if mk.any():
            out += mk.mean() * abs(p[mk].mean() - y[mk].mean())
    return float(out)


def auc(y, p):
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ps = p[order]
    # average ranks for ties
    i, n = 0, len(p)
    r = np.arange(1, n + 1, dtype=np.float64)
    uniq, start, counts = np.unique(ps, return_index=True, return_counts=True)
    avg = (r[start] + r[start + counts - 1]) / 2
    ranks[order] = np.repeat(avg, counts)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
