"""Pack archived v1.0 set-model predictions into one .npz per map (keys plus one float32 array per fit).

The v1.1 scoring reads three groups of archived predictions through these packed files:
  test50    Deep Sets and Set Transformer test predictions at 50% of training matches   (runs/v1_full)
  nospace   the no-player-space refits at 100% and 20%                                  (runs/ablation_spatial)
  holdout   holdout predictions at 20%, 50% and 100%                                    (runs/holdout_v1)
Full-scale and 20% test predictions are read from runs/v1_full directly.

  python benchmark/v1_1/pack_archived_predictions.py RUNS_DIR OUT_DIR {test50|nospace|holdout} de_dust2 de_mirage ...

The scoring scripts look for the packed files in runs/v1_1_cache (benchmark/v1_1/README.md lists the commands).

The packed files used for v1.1 were made with this script on 29 November 2026. They can be deleted and rebuilt at any time. Needs numpy and pyarrow only.
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

runs = Path(sys.argv[1]); out = Path(sys.argv[2]); what = sys.argv[3]; maps = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
KEY = ["demo_id", "match_id", "round_num", "tick"]; SEEDS = [7, 123, 2024, 31337]


def read(path):
    t = pq.read_table(path, columns=KEY + ["probability"])
    return np.column_stack([t[c].to_numpy() for c in KEY]).astype(np.int64), t["probability"].to_numpy().astype(np.float32)


for m in maps:
    arrays, keys, n = {}, None, 0
    if what == "test50":
        jobs = [(f"{m}__s0.5__seed{s}__{f}", runs / "v1_full" / "jobs" / f"{m}__s0.5__seed{s}__{f}" / "test_predictions.parquet") for f in ("deepsets", "settransformer") for s in SEEDS]
    elif what == "nospace":
        jobs = [(f"{m}__s{sc}__seed{s}__{f}_nospace", runs / "ablation_spatial" / "jobs" / f"{m}__s{sc}__seed{s}__{f}_nospace" / "test_predictions.parquet") for sc in ("1", "0.2") for f in ("deepsets", "settransformer") for s in SEEDS]
    else:
        jobs = [(f"{m}__s{sc}__seed{s}__{f}", runs / "holdout_v1" / "jobs" / f"{m}__s{sc}__seed{s}__{f}" / "holdout_predictions.parquet") for sc in ("0.2", "0.5", "1") for f in ("deepsets", "settransformer") for s in SEEDS]
    for name, path in jobs:
        if not path.exists():
            print("MISSING", path); continue
        k, p = read(path)
        if keys is None:
            keys = k
        elif k.shape != keys.shape or not (k == keys).all():
            raise SystemExit(f"row order differs: {name}")
        arrays[name] = p; n += 1
    if n:
        np.savez(out / f"{what}_{m}.npz", keys=keys, **arrays)
        print(m, what, n, "files", keys.shape[0], "rows")
