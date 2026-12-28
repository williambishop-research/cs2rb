"""Refits the selected aggregate models of CS2RB v1.1 at 20% and 100% on a second system.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. No reported fit is changed. second_system.py scores the fits written here.

Why. The reported aggregate fits were made on Linux. A fit with the same training matches, setting
and seed need not be the same model on another system, or on the same system with another number of
threads (measured here on Windows). These fits show how much of the selected gap at 20% and at 100%
of the training matches, and of its change, depends on that.

What. For every map and both scales, the aggregate family that the validation rule selected is
fitted again with the reported setting and the four reported seeds, by the functions of
benchmark/v1_1/fit_v11.py. The settings come from results/v1_1/results_test.json. The search and the
choice between the two families are not repeated, and the set models are not refitted.
  a   the inputs exactly as fit_v11.py makes them, and one thread per fit as in version 1.1
  b   the same, but the table is held in the other memory order (row by row). In single precision
      this changes the mean and standard deviation that standardise a feature, by up to 0.5% at the
      scale of 100% and by less than 0.1% at 20%. A tree uses only the order of the values within a
      feature. The other mean and standard deviation change that order slightly: different
      neighbouring values become equal when they are rounded, and the value that replaces a missing
      entry moves past a few others. For XGBoost this is the only difference between sets a and b.
      Set b also holds XGBoost on Anubis at 20%, where the MLP is selected, with one and with two
      threads per fit
  c   the inputs of set a and two threads per fit, the default of fit_v11.py

Usage
  python benchmark/v1_2/refit_second_system.py a
  python benchmark/v1_2/refit_second_system.py b --maps de_overpass de_nuke --scales 0.2 --jobs 2
Fits go to runs/v1_2_fits/second_system_rerun/<set>/, so the archived fits in
runs/v1_2_fits/second_system/ are kept, and each new fit is compared with the archived one of the
same name. Fits that the output folder already holds are skipped.

Needs data/states, data_holdout/states and the version 1.1 key files (locations in common.py), and
about 1.6 GB of memory. Each set takes about 25 minutes on two cores, 4 of them for the fits at 20%
(--jobs 2 for sets a and b, one fit at a time for set c). An MLP fit takes some 10 seconds and an
XGBoost fit up to two minutes. The number of threads per fit comes from the set alone and not from
the variable OMP_NUM_THREADS. The script sets the limit in every thread that makes fits, because
some OpenMP runtimes keep a separate limit for each thread. The fits of set c at 20% were made with
OMP_NUM_THREADS at 1 and at 8 and are bit-identical. This was checked on Windows only.

The archived fits were made on Windows with numpy 2.3.5, scikit-learn 1.8.0 and xgboost 3.1.2. The
reported fits used the same version of xgboost and scikit-learn 1.9.1. mlp_order.py describes how
the MLP differs between the two versions of scikit-learn. Earlier scripts wrote the fits of sets a
and b at 100% and the XGBoost fits on Anubis at 20%, 64 in all, and all of them were made again
there with this script. The 28 fits of set a and the 32 XGBoost fits of set b are bit-identical. The
four MLP fits of set b differ by less than 2e-7 in any probability, because the archived ones were
trained with one thread but predicted with two. This script wrote all other fits. Those at 20% were
made twice and are bit-identical. In set c, the 24 XGBoost fits at 100% are bit-identical to those
of separate code, and the 24 MLP fits to the archived ones of refit_mlp_order.py.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xgboost  # noqa: F401  fit_v11.py imports it late, and threadpool_limits reaches only libraries that are already loaded
from threadpoolctl import threadpool_limits

import common as C
import fit_v11 as F

ARCHIVED = C.FITS12 / "second_system"
FEATURES = F.FEATURES["height"]
SCALES = [0.2, 1.0]
REPORTED = {(r["map"], r["scale"]): r for r in C.reported("test")["models"]}


def selected_cell(set_name, m, scale):
    """(map, scale, family, threads) of the selected aggregate model of one map and scale in the set, four seeds each."""
    return m, scale, REPORTED[m, scale]["selected_aggregate"], 2 if set_name == "c" else 1


def cells(set_name):
    """Every group of four seeds in the set."""
    out = [selected_cell(set_name, m, scale) for scale in SCALES for m in C.MAPS]
    return out + [("de_anubis", 0.2, "xgboost", threads) for threads in (1, 2)] if set_name == "b" else out


def file_name(set_name, m, scale, family, threads, seed):
    if set_name == "a" and scale == 1.0:            # the names that the earlier script gave
        return f"{m}__{family}__{seed}.npz"
    return f"{m}__s{scale:g}__{family}__t{threads}__seed{seed}.npz"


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


def inputs(set_name, scale, order, frames):
    """Standardised features and labels of every partition. The training rows are those of the subset."""
    chosen = order[:min(len(order), max(10, int(round(scale * len(order)))))]
    frames = dict(frames, train=frames["train"][frames["train"].match_id.isin(chosen)])
    if set_name == "b":                 # added up row by row, which loses more digits than column by column
        X = np.ascontiguousarray(frames["train"][FEATURES].to_numpy(np.float32))
        stats = np.nanmean(X, 0), np.nanstd(X, 0)
        assert stats[1].min() > 1e-6
    else:
        stats = F.prep(frames["train"], FEATURES)[2]
    data = {k: F.prep(v, FEATURES, stats)[:2] for k, v in frames.items()}
    return {k: (np.ascontiguousarray(X), y) for k, (X, y) in data.items()} if set_name == "b" else data


def difference_from_archived(path, arrays):
    """Largest absolute difference from the archived probabilities, 0 for identical fits, None without an archived fit."""
    if not path.exists():
        return None
    with np.load(path) as z:
        return max(float(np.abs(z[k] - v).max()) for k, v in arrays.items() if k.startswith("p_"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=["a", "b", "c"])
    ap.add_argument("--maps", nargs="+", choices=C.MAPS, default=C.MAPS, metavar="map")
    ap.add_argument("--scales", nargs="+", type=float, choices=SCALES, default=SCALES, metavar="scale")
    ap.add_argument("--out", type=Path, default=C.FITS12 / "second_system_rerun")
    ap.add_argument("--jobs", type=int, default=1, help="fits to run at the same time")
    a = ap.parse_args()
    out = a.out / a.set
    out.mkdir(parents=True, exist_ok=True)

    for m in a.maps:
        order, frames = load_map(m)
        for _, scale, family, threads in [c for c in cells(a.set) if c[0] == m and c[1] in a.scales]:
            cfg = REPORTED[m, scale][family]["cfg"]
            data = inputs(a.set, scale, order, frames)

            def fit(seed):
                name = file_name(a.set, m, scale, family, threads, seed)
                if (out / name).exists():
                    return
                train_and_validation = *data["train"], *data["validation"]
                if family == "xgboost":
                    predict, iterations = F.fit_xgb(cfg, seed, threads, *train_and_validation)
                else:
                    predict, iterations = F.fit_mlp(cfg, seed, *train_and_validation)
                p = {k: predict(X) for k, (X, _) in data.items() if k != "train"}
                arrays = {f"p_{k}": p[k].astype(np.float32) for k in ("test", "holdout") if k in p}
                arrays.update(val=F.log_loss(data["validation"][1], p["validation"]), it=iterations)
                np.savez_compressed(out / name, **arrays)
                print(json.dumps(dict(fit=name, setting=cfg, iterations=iterations, test_loss=F.log_loss(data["test"][1], p["test"]),
                                      difference_from_archived=difference_from_archived(ARCHIVED / a.set / name, arrays))), flush=True)

            def limit():
                threadpool_limits(limits=threads)

            # In some OpenMP runtimes a limit holds only in the thread that sets it, so every worker sets its own.
            # The outer limit restores the settings that all threads share.
            with threadpool_limits(limits=threads), ThreadPoolExecutor(a.jobs, initializer=limit) as pool:
                list(pool.map(fit, F.SEEDS))


if __name__ == "__main__":
    main()
