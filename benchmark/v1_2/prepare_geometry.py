"""How the bombsite centres in data/geometry.json were made, with a check that they can be made again.

This is a step of the dataset construction of version 1.0, not an analysis. data/geometry.json and
benchmark/build/finalize_dataset.py name the original script as reproduction/dataset/prepare_geometry.py.
That script was not published with versions 1.0 and 1.1. This file is a cleaned copy, added in version 1.2.
The rules and the calculation are the same. The original read the match and recording lists from an earlier
export of the state tables. This copy reads them from data/matches.parquet and data/rounds.parquet, which
hold the same matches and recordings. It checks the released file and does not replace it.

The steps, for each map:

  1. Roles. Matches are ordered by date. Those up to the 70% quantile of the match dates are training
     matches, those up to the 85% quantile are validation matches and the rest are test matches.
     The result must be data/splits.parquet.
  2. Pool. The training matches are sorted by date and match ID and shuffled with seed 42. The first
     20% are the smallest training subset of the benchmark (smallest_training_match_ids).
  3. Sample. The 40 lowest demo IDs among the recordings of these matches (sampled_demo_ids, and
     their matches in training_match_ids).
  4. Centres. For each sampled recording and each site, the median x and the median y of all samples
     taken once a second whose map callout is BombsiteA or BombsiteB (upper or lower case). The centre
     of a site is the median of these values over the recordings in which the site was visited. Samples
     of all rounds and both sides are used, including those before the freeze end.

Steps 1 to 3 need released files only. Step 4 needs the position files of the 280 sampled recordings,
which are not released. A position file is named <demo_id, seven digits>_<map>.parquet and has one row
per player and sample. The columns used here are kind ('1hz' for the samples taken once a second), place
(the callout), x and y.

One value of data/geometry.json cannot be made again. source_geometry_sha256 is the hash of the working
file that the original script wrote. That file also recorded the run time and the hashes of the earlier
export, so its hash changes with every run. With --out the value is copied from the released file.

Run:   python benchmark/v1_2/prepare_geometry.py                       steps 1 to 3
       python benchmark/v1_2/prepare_geometry.py --positions FOLDER    all steps
           Both compare the result with the released files, print one line per map and stop with an
           error at the first difference. The centres must be equal to the last digit.
       add --out FILE to a run with --positions to write the rebuilt geometry file
Needs: data/matches.parquet, data/rounds.parquet, data/splits.parquet and data/geometry.json.
Time:  a few seconds without the position files and under a minute with them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

DATA = C.P.ROOT / "data"
SUBSET_SEED, SMALLEST_SHARE, MIN_MATCHES, MAX_RECORDINGS = 42, 0.2, 10, 40
KEYS = ["map_name", "match_id"]


def roles(matches: pd.DataFrame) -> pd.DataFrame:
    """Step 1: the partition of every match, cut at the 70% and 85% quantiles of the match dates of each map."""
    out = []
    for _, g in matches.groupby("map_name", sort=False):
        lo, hi = g.datetime_utc.quantile([0.7, 0.85])
        out.append(g.assign(partition=np.where(g.datetime_utc <= lo, "train", np.where(g.datetime_utc <= hi, "validation", "test"))))
    return pd.concat(out, ignore_index=True)


def smallest_pool(train: pd.DataFrame) -> list[int]:
    """Step 2: the smallest nested training subset of one map, in the order of the shuffle."""
    ids = train.sort_values(["datetime_utc", "match_id"], kind="stable").match_id.to_numpy()
    n = min(len(ids), max(MIN_MATCHES, int(round(SMALLEST_SHARE * len(ids)))))
    return [int(i) for i in np.random.default_rng(SUBSET_SEED).permutation(ids)[:n]]


def sample(recordings: pd.DataFrame, pool: list[int]) -> pd.DataFrame:
    """Step 3: the sampled recordings of one map."""
    return recordings[recordings.match_id.isin(pool)].sort_values("demo_id").head(MAX_RECORDINGS)


def centres(positions: Path, map_name: str, demo_ids: list[int]) -> dict:
    """Step 4: the median over recordings of the median position on each site."""
    per_recording = {"A": [], "B": []}
    for d in demo_ids:
        f = pd.read_parquet(positions / f"{d:07d}_{map_name}.parquet", columns=["kind", "place", "x", "y"])
        f = f[f.kind == "1hz"]
        for site, rows in per_recording.items():
            xy = f.loc[f.place.str.lower() == f"bombsite{site.lower()}", ["x", "y"]].dropna()
            if len(xy):
                rows.append(xy.median().tolist())
    return {site: np.median(rows, axis=0).tolist() for site, rows in per_recording.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, help="folder with the position files (not released)")
    ap.add_argument("--out", type=Path, help="write the rebuilt geometry file here (needs --positions)")
    args = ap.parse_args()
    if args.out and not args.positions:
        ap.error("--out needs --positions")
    if args.out and args.out.resolve() == (DATA / "geometry.json").resolve():
        ap.error("--out must not be the released file")

    released = json.loads((DATA / "geometry.json").read_text(encoding="utf-8"))
    table = roles(pd.read_parquet(DATA / "matches.parquet"))
    splits = pd.read_parquet(DATA / "splits.parquet")
    same = table.merge(splits, on=KEYS, how="outer", suffixes=("", "_released"), validate="one_to_one")
    if not (same.partition == same.partition_released).all():
        raise SystemExit("The partitions differ from data/splits.parquet")
    print(f"partitions: {len(same):,} match-map entries, all as in data/splits.parquet")
    recordings = pd.read_parquet(DATA / "rounds.parquet", columns=["demo_id", *KEYS]).drop_duplicates()

    maps = {}
    for m in C.MAPS:
        pool = smallest_pool(table[(table.map_name == m) & (table.partition == "train")])
        s = sample(recordings[recordings.map_name == m], pool)
        demo_ids = [int(d) for d in s.demo_id]
        new = {"training_match_ids": sorted({int(i) for i in s.match_id}), "sampled_demo_ids": demo_ids,
               "smallest_training_match_ids": pool}
        if args.positions:
            new = {"centers": centres(args.positions, m, demo_ids), **new}
        for k, v in new.items():
            if v != released["maps"][m][k]:
                raise SystemExit(f"{m}: {k} differs from data/geometry.json")
        maps[m] = new
        print(f"{m}: pool of {len(pool)} matches and {len(demo_ids)} sampled recordings as released"
              + (", centres equal to the last digit" if args.positions else ""))
    if not args.positions:
        print("The centres were not checked, because this needs the position files (--positions).")
    if args.out:
        rebuilt = {**released, "maps": maps}
        # the released file has two-space indents and Windows line endings
        args.out.write_bytes(json.dumps(rebuilt, indent=2).replace("\n", "\r\n").encode("utf-8"))
        print("rebuilt file identical to data/geometry.json:", args.out.read_bytes() == (DATA / "geometry.json").read_bytes())


if __name__ == "__main__":
    main()
