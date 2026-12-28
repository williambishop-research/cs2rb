"""Shared setup for the CS2RB v1.2 checks.

The v1.2 checks score the same archived predictions as version 1.1, with the same scorer
(benchmark/v1_1/score_v11.py) and the same model selection (benchmark/v1_1/analyse_v11.py).
Neither file is changed. Results are written to results/v1_2/, so results/v1_1/ stays as it
was when the holdout was scored.

Locations follow benchmark/v1_1/paths.py. Four more can be set when the large inputs are
kept outside the repository: CS2RB_STATES (data/states), CS2RB_HOLDOUT_STATES
(data_holdout/states), CS2RB_RUNS (runs) and CS2RB_V12_FITS (runs/v1_2_fits).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1_1"))
import paths as P  # noqa: E402

for _name, _var in (("STATES", "CS2RB_STATES"), ("HOLDOUT_STATES", "CS2RB_HOLDOUT_STATES"), ("RUNS", "CS2RB_RUNS")):
    if os.environ.get(_var):
        setattr(P, _name, Path(os.environ[_var]))

import analyse_v11 as A  # noqa: E402
import score_v11 as S  # noqa: E402

RESULTS = P.ROOT / "results" / "v1_2"
FLAGS = P.ROOT / "evidence" / "quality_flags.parquet"
FITS12 = Path(os.environ.get("CS2RB_V12_FITS", P.ROOT / "runs" / "v1_2_fits"))     # the extra fits of version 1.2
MAPS, HOLDOUT_MAPS, SEEDS = S.MAPS, S.HOLDOUT_MAPS, S.SEEDS
RK = ["demo_id", "round_num"]
SPLIT_MAPS = {"test": MAPS, "holdout": HOLDOUT_MAPS}
STATE_DIR = {"test": P.STATES, "holdout": P.HOLDOUT_STATES}


def reported(split: str) -> dict:
    """The version 1.1 result file of one period, as released."""
    return json.loads((P.RESULTS / f"results_{split}.json").read_text())


def selected_specs(split: str):
    """The selected gap at 20% and 100% and its change, as in version 1.1."""
    return [("s0.2", lambda m: A.gap(split, m, 0.2, "set_sel", "agg_sel")),
            ("s1", lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel")),
            ("change", lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel") - A.gap(split, m, 0.2, "set_sel", "agg_sel"))]


def assert_baseline(split: str, maps=None) -> dict:
    """The unfiltered selected gap must reproduce the reported version 1.1 result exactly."""
    base = A.run(split, selected_specs(split), maps or SPLIT_MAPS[split])
    ref = reported(split)["selected" if split == "test" else "C1_C2_selected"]
    for k in base:
        for f in ("point", "lo", "hi"):
            assert abs(base[k][f] - ref[k][f]) < 1e-9, (split, k, f, base[k][f], ref[k][f])
    return base


def weighted_selected(split: str, weight, maps=None) -> dict:
    """The selected gap with a weight per state. `weight(m)` returns one number per state (0 removes it)."""
    maps = maps or SPLIT_MAPS[split]
    specs = selected_specs(split)
    out = A.run(split, specs, maps, weights={n: weight for n, _ in specs})
    n_all = int(sum(len(A.D.y(split, m)) for m in maps))
    kept = int(sum((weight(m) > 0).sum() for m in maps))
    rounds = [A.D.keys(split, m)[RK].assign(k=weight(m) > 0).groupby(RK).k.max() for m in maps]
    out.update(states_kept=kept, states=n_all, removed_states=n_all - kept, removed_share=1 - kept / n_all,
               rounds=int(sum(len(r) for r in rounds)), removed_rounds=int(sum((~r).sum() for r in rounds)))
    return out


def write(name: str, obj: dict) -> Path:
    """Strict JSON (no NaN) with Unix line endings, so that the file hash is the same on every system."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / f"{name}.json"
    f.write_bytes((json.dumps(obj, indent=1, allow_nan=False, default=_plain) + "\n").encode("utf-8"))
    return f


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))
