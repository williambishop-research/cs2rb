"""Repeats the MLP track of CS2RB v1.1 with a new minibatch order in every epoch.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. No reported fit is changed. mlp_order.py scores the 420 fits that this script
wrote to runs/v1_2_fits/mlp_order/.

Why. The training loop of both versions (fit_mlp in benchmark/v1_1/fit_v11.py) passes an
integer seed to MLPClassifier and calls partial_fit once per epoch. scikit-learn builds its
random generator again from an integer at every call, so every epoch after the first visits
the training rows in one and the same order. A RandomState instance keeps its state between
calls and gives a new order each epoch. mlp_order.py demonstrates this.

What. The first set is the check itself, the other three are controls.
  new_order                    a RandomState instance is passed in place of the integer. The
                               six-setting search (seed 7) and the four-seed refits of the
                               chosen setting are repeated for every map and training scale,
                               together with the version 1.0 settings on 28 and 34 features.
  new_order_reported_settings  the same order rule at the settings reported in version 1.1.
  same_order_local             the version 1.1 loop as it is, at the reported settings, on the
                               machine that made the other sets.
  new_order_draw2              a second draw of the orders at the settings new_order chose. The
                               search is not repeated, so this draw varies the fits only.
In every set the first epoch (initial weights and row order) is that of the version 1.1 loop
for the same setting and seed. Only the later epochs differ.

Usage
  python benchmark/v1_2/refit_mlp_order.py new_order
  python benchmark/v1_2/refit_mlp_order.py new_order --maps de_overpass --scales 0.2
Fits go to runs/v1_2_fits/mlp_order_rerun/<set>/, so the archived fits in
runs/v1_2_fits/mlp_order/ are kept. Each new fit is compared with the archived one of the same
name. Finished searches and fits are skipped on a second run.

Needs data/states, data_holdout/states, the version 1.1 key files (CS2RB_V11_FITS) and, for
new_order_draw2, the archived new_order fits. About two hours with two threads for new_order and
20 to 40 minutes for each of the others, under 3 GB of memory.

The archived fits were made with two threads, scikit-learn 1.8.0 and numpy 2.3.5 on Windows. All
420 fits and all 126 search records were made twice there, first by working code that this script
replaces and then by this script, and the two runs are bit-identical. The number of threads has to
be the same: four fits repeated with one thread differ from the archived ones by up to 0.07 in
single probabilities. A fit made on another system differs in the same way, because rounding
differences grow during training. The same_order_local fits therefore separate the effect of the
system from that of the order (refits_against_reported_fits in results/v1_2/mlp_order.json).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

import common as C
import fit_v11 as F

ARCHIVED = C.FITS12 / "mlp_order"
SCALES = {"new_order": [0.2, 0.5, 1.0], "new_order_reported_settings": [0.2, 1.0],
          "same_order_local": [0.2, 1.0], "new_order_draw2": [0.2, 1.0]}


def fit(set_name, cfg, seed, Xtr, ytr, Xva, yva):
    """One fit. Returns the prediction function and the best epoch, as fit_v11.fit_mlp does."""
    if set_name == "new_order_draw2":
        return fit_draw2(cfg, seed, Xtr, ytr, Xva, yva)
    random_state = seed if set_name == "same_order_local" else np.random.RandomState(seed)
    return F.fit_mlp(cfg, random_state, Xtr, ytr, Xva, yva)


def fit_draw2(cfg, seed, Xtr, ytr, Xva, yva):
    """The loop of fit_v11.fit_mlp with another integer seed for each epoch after the first."""
    mdl = MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]), alpha=cfg["alpha"], batch_size=1024,
                        early_stopping=False, random_state=seed)
    best, state, stale, best_epoch = np.inf, None, 0, None
    for epoch in range(F.EPOCHS):
        if epoch:
            mdl.random_state = seed + 100003 * epoch
        mdl.partial_fit(Xtr, ytr, classes=np.array([0, 1]))
        loss = F.log_loss(yva, mdl.predict_proba(Xva)[:, 1])
        if loss < best - 1e-4:
            best, state, stale, best_epoch = loss, copy.deepcopy(mdl), 0, epoch + 1
        else:
            stale += 1
            if stale >= 5:
                break
    return (lambda X: state.predict_proba(X)[:, 1]), best_epoch


def load_map(m):
    """Training matches in subset order, and the state tables of one map by partition."""
    df = F.read_states(C.P.STATES / f"{m}.parquet")
    train, validation, test = F.split_ids(C.P.ROOT / "data", m)
    frames = {"train": df[df.match_id.isin(train)], "validation": df[df.match_id.isin(validation)], "test": df[df.match_id.isin(test)]}
    if m in C.HOLDOUT_MAPS:
        frames["holdout"] = F.read_states(C.P.HOLDOUT_STATES / f"{m}.parquet")
    for split in set(frames) & set(C.SPLIT_MAPS):
        cols = F.KEY + ["label_ct"]
        assert (frames[split][cols].to_numpy() == C.A.D.keys(split, m)[cols].to_numpy()).all(), (split, m)
    return np.random.default_rng(F.SUBSET_SEED).permutation(train), frames


def reported_settings(m, scale):
    """The MLP setting that the version 1.1 search chose."""
    f = pd.read_csv(C.P.RESULTS / "fits.csv", index_col="job")
    row = f.loc[f"{m}__s{scale:g}__mlp__height__tuned__seed7"]
    return dict(hidden=json.loads(row.hidden), alpha=float(row.alpha))


def archived_settings(m, scale):
    """The MLP setting that the repeated search chose."""
    with np.load(ARCHIVED / "new_order" / f"{m}__s{scale:g}__mlp__height__tuned__seed7.npz") as z:
        return json.loads(str(z["meta"]))["cfg"]


def search(m, scale, out, data):
    """Validation loss of the six settings with seed 7 and new orders. Returns the setting with the lowest loss."""
    path = out / f"search__{m}__s{scale:g}.jsonl"
    log = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    Xva, yva = data["validation"]
    for cfg in F.MLP_GRID:
        if any(r["cfg"] == cfg for r in log):
            continue
        predict, epoch = fit("new_order", cfg, 7, *data["train"], Xva, yva)
        log.append(dict(map=m, scale=scale, cfg=cfg, val_ll=F.log_loss(yva, predict(Xva)), iterations=epoch))
        with path.open("a", newline="\n") as fh:
            fh.write(json.dumps(log[-1]) + "\n")
        print(json.dumps(log[-1]), flush=True)
    return min(log, key=lambda r: r["val_ll"])["cfg"]


def difference_from_archived(set_name, name, arrays):
    """Largest absolute difference from the archived probabilities, 0 for identical fits, None without an archived fit."""
    path = ARCHIVED / set_name / f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return max(float(np.abs(z[k] - v).max()) for k, v in arrays.items())


def run_cell(set_name, m, scale, what, features, order, frames, out):
    """The four seeds of one map, training scale, settings rule and feature set."""
    names = {s: f"{m}__s{scale:g}__mlp__{features}__{what}__seed{s}" for s in F.SEEDS}
    if all((out / f"{n}.npz").exists() for n in names.values()):
        return
    chosen = order[:min(len(order), max(10, int(round(scale * len(order)))))]
    train = frames["train"][frames["train"].match_id.isin(chosen)]
    Xtr, ytr, stats = F.prep(train, F.FEATURES[features])
    data = {"train": (Xtr, ytr)}
    data.update({k: F.prep(v, F.FEATURES[features], stats)[:2] for k, v in frames.items() if k != "train"})
    if what == "published":
        cfg = F.MLP_PUBLISHED
    elif set_name == "new_order":
        cfg = search(m, scale, out, data)
    else:
        cfg = archived_settings(m, scale) if set_name == "new_order_draw2" else reported_settings(m, scale)
    for seed, name in names.items():
        if (out / f"{name}.npz").exists():
            continue
        predict, epoch = fit(set_name, cfg, seed, *data["train"], *data["validation"])
        p = {k: predict(X) for k, (X, _) in data.items() if k != "train"}
        meta = dict(job=name, set=set_name, map=m, scale=scale, seed=seed, family="mlp", features=features, cfg=cfg,
                    val_ll=F.log_loss(data["validation"][1], p["validation"]), test_ll=F.log_loss(data["test"][1], p["test"]),
                    iterations=epoch, n_train_states=len(train), n_train_matches=len(chosen))
        arrays = {f"p_{k}": p[k].astype(np.float32) for k in ("test", "holdout") if k in p}
        tmp = out / f"{name}.tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
        tmp.rename(out / f"{name}.npz")
        print(json.dumps(dict(meta, difference_from_archived=difference_from_archived(set_name, name, arrays))), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=list(SCALES))
    ap.add_argument("--maps", nargs="+", choices=C.MAPS, default=C.MAPS, metavar="MAP")
    ap.add_argument("--scales", nargs="+", type=float, help="0.2, 0.5 and 1 for new_order, 0.2 and 1 for the other sets")
    ap.add_argument("--what", nargs="+", choices=["tuned", "published"], default=["tuned", "published"],
                    help="tuned: the settings of the set. published: the version 1.0 settings (new_order only)")
    ap.add_argument("--out", type=Path, default=C.FITS12 / "mlp_order_rerun")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.set != "new_order" and "tuned" not in a.what:
        ap.error("--what published is available for new_order only")
    out = a.out / a.set
    out.mkdir(parents=True, exist_ok=True)
    cells = [("tuned", "height")] if "tuned" in a.what else []
    if a.set == "new_order" and "published" in a.what:
        cells += [("published", "height"), ("published", "base")]
    with threadpool_limits(limits=a.threads):
        for m in a.maps:
            order, frames = load_map(m)
            for scale in a.scales or SCALES[a.set]:
                for what, features in cells:
                    run_cell(a.set, m, scale, what, features, order, frames, out)


if __name__ == "__main__":
    main()
