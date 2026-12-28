"""Refits the set models without player space, with and without the six height summaries, and scores them on the holdout.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. No reported fit is changed. no_space.py scores the 80 archived fits in
runs/v1_2_fits/nospace/.

Why. The no-player-space models of version 1.0 (benchmark/ablation_spatial.py) were scored on the
test period only, and their weights were not kept, so they have no holdout predictions. They also
receive the 28 released aggregate features, which hold each side's spread in height but not its level,
while the aggregate models of version 1.1 receive six height summaries as well. A comparison of the
two therefore mixes the difference between the kinds of model with the value of the height summaries,
which is largest on Nuke.

What. Two kinds of model at 100% of the training matches, with the model and training code of
benchmark/models.py unchanged and the settings of benchmark/protocol.json.
  nosp   the version 1.0 ablation again: position, view direction and velocity of every player
         are zero in the training, validation, test and holdout rows
  nospH  the same, with the six height summaries of benchmark/v1_1/fit_v11.py added to the 28
         aggregate features of the set model
Both keep the side, health and alive flag of every player and the 28 aggregate features. Fourteen of
those features summarise where the players are: each side's smallest and mean distance to each
bombsite, its spread, its spread in height and its number of players on a bombsite. The models
therefore lack the individual positions, and not all information about position.

Usage: refit_nospace.py KIND FAMILY SEEDS MAP [MAP ...]
  python benchmark/v1_2/refit_nospace.py nosp deepsets 7,123,2024,31337 de_anubis de_nuke
  python benchmark/v1_2/refit_nospace.py nospH settransformer 7,123,2024,31337 de_nuke
Fits go to runs/v1_2_fits/nospace_rerun/, so the archived fits are kept, and each new fit is compared
with the archived one of the same name. Without the archive, add --out runs/v1_2_fits/nospace so that
no_space.py finds the fits. Fits that the output folder already holds are skipped.

The 80 archived fits are nosp for both families on the six holdout maps (Overpass has no holdout
states), nospH for Deep Sets on all seven maps and nospH for the Set Transformer on Nuke. They were
written by an earlier version of this script. The arrays have the same names, but the metadata has
other fields: arch for family, n_train for n_train_states, ep for epochs_run, and val, test and
holdout for val_ll, test_ll and holdout_ll. It has no best_epoch, and sec is the time in seconds. The
nosp files also hold a comparison with the version 1.0 fit of the same map, family and seed (max_dp,
n_diff, val_arch, test_arch and val_same).

Needs data/states, data_holdout/states and the version 1.1 key files (locations in common.py), and
about 2.2 GB of memory. The archived Deep Sets fits took from 22 seconds to nine minutes with four
threads, half of them under a minute and a half, and the Set Transformer fits four to eleven minutes.

Thirteen of the 80 fits were run again with this script, on Windows with torch 2.13.0, numpy 2.3.5 and
four threads, the number in protocol.json. They cover both kinds, both families and all seven maps,
and every prediction was bit-identical to the archived one. One fit was also run with two threads and
gave a different model, so the number of threads has to be the same.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import fit_v11 as F

sys.path.insert(0, str(C.P.ROOT / "benchmark"))
import models as M  # noqa: E402

PROTOCOL = json.loads((C.P.ROOT / "benchmark" / "protocol.json").read_text())
ARCHIVED = C.FITS12 / "nospace"
KEPT = ["side", "hp", "alive"]                          # what a player token still holds without player space
TOKENS = [f"p{i}_{f}" for i in range(M.N_SLOTS) for f in M.PLAYER_FEATS]
SPACE = [f"p{i}_{f}" for i in range(M.N_SLOTS) for f in M.PLAYER_FEATS if f not in KEPT]


def read_states(path: Path, kind: str) -> pd.DataFrame:
    """One state table with player space set to zero. Height is summarised before it is removed from the tokens."""
    df = pd.read_parquet(path, columns=F.KEY + ["label_ct"] + F.AGG_COLS + TOKENS)
    if kind == "nospH":
        df[F.HEIGHT_COLS] = F.add_height(df)[F.HEIGHT_COLS]
    df[SPACE] = np.float32(0)
    return df


def load_map(m: str, kind: str):
    """Training, validation and scored rows (the test rows followed by the holdout rows), and the number of test rows."""
    df = read_states(C.P.STATES / f"{m}.parquet", kind)
    train, validation, test = [df[df.match_id.isin(ids)] for ids in F.split_ids(C.P.ROOT / "data", m)]
    scored = {"test": test}
    if m in C.HOLDOUT_MAPS:
        scored["holdout"] = read_states(C.P.HOLDOUT_STATES / f"{m}.parquet", kind)
    for split, frame in scored.items():
        cols = F.KEY + ["label_ct"]
        assert (frame[cols].to_numpy() == C.A.D.keys(split, m)[cols].to_numpy()).all(), (split, m)
    return train, validation, pd.concat(scored.values(), ignore_index=True), len(test)


def same_as_archived(name: str, arrays: dict) -> bool | None:
    """Whether every prediction equals the archived one bit for bit. None if there is no archived fit."""
    if not (ARCHIVED / name).exists():
        return None
    with np.load(ARCHIVED / name) as z:
        return all(z[k].dtype == v.dtype and np.array_equal(z[k], v) for k, v in arrays.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["nosp", "nospH"])
    ap.add_argument("family", choices=["deepsets", "settransformer"])
    ap.add_argument("seeds", type=lambda s: [int(x) for x in s.split(",")], help="for example 7,123,2024,31337")
    ap.add_argument("maps", nargs="+", choices=C.MAPS, metavar="map")
    ap.add_argument("--out", type=Path, default=C.FITS12 / "nospace_rerun")
    ap.add_argument("--threads", type=int, default=PROTOCOL["threads"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    M.AGG_COLS = F.AGG_COLS + (F.HEIGHT_COLS if a.kind == "nospH" else [])
    M.THREADS, M.DIM, M.EPOCHS = a.threads, PROTOCOL["token_dim"], PROTOCOL["neural_max_epochs"]
    for m in a.maps:
        names = {s: f"{a.kind}_{a.family}_{m}_{s}.npz" for s in a.seeds}
        names = {s: n for s, n in names.items() if not (a.out / n).exists()}
        if not names:
            continue
        train, validation, scored, n_test = load_map(m, a.kind)
        y = scored.label_ct.to_numpy()
        for seed, name in names.items():
            M.SEED = seed
            val, _, p_val, p, trace = M.fit_deep(a.family, train, validation, scored)
            arrays = dict(p_val=p_val, p_test=p[:n_test], p_holdout=p[n_test:])
            meta = dict(kind=a.kind, family=a.family, map=m, seed=seed, threads=a.threads, n_train_states=len(train),
                        epochs_run=trace["epochs_run"], best_epoch=trace["best_epoch"], val_ll=val["log_loss"],
                        test_ll=F.log_loss(y[:n_test], p[:n_test]),
                        holdout_ll=F.log_loss(y[n_test:], p[n_test:]) if n_test < len(y) else None)
            print(json.dumps(dict(meta, same_as_archived=same_as_archived(name, arrays))), flush=True)
            np.savez(a.out / name, meta=json.dumps(meta), **arrays)


if __name__ == "__main__":
    main()
