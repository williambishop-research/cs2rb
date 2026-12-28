"""What the round records say about the plant of every released round: evidence/plant_records.parquet.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md. No state table is changed and no reported model is refitted.

Why. The column `planted` is set from the round record. It turns on once `elapsed_s` reaches the plant
time, which is counted in seconds from the end of freeze time (benchmark/build/build_holdout.py). In some
planted rounds it never turns on. The released states cannot show why. The round records can, and they
are not released, so this script exports the few facts that are needed.

Needs two inputs that are not released, each given as a path:
  --db         the project database that benchmark/build/build_holdout.py reads. Its table map_rounds has
               one record per round and its table demo_kills one per kill. It is opened read-only. Use a
               backup, never the live database.
  --positions  the folder with the position files (<demo_id, seven digits>_<map>.parquet). They hold one
               observation of all players per second and one more at the tick of every kill.
It also reads the state tables, data/, data_holdout/ and evidence/quality_flags.parquet.

The records agree with those that the dataset was built from. Before anything is written, the script
computes `planted` and `time_since_plant` from the records for every released state and compares them with
the released columns, and compares match, map, winner and way of ending for every round. It stops at any
difference.

There is one row for every round with at least one released state, corpus and holdout, as in
evidence/quality_flags.parquet. The columns are:

  split, demo_id, round_num
      The keys.
  plant_recorded
      The round record contains a plant. Two kinds of recorded plants are not plants before the decision of the
      round. First, a bomb can be planted in the seconds after the decision. In the 962 rounds that were parsed
      again from raw recordings, 18 of the 506 recorded plants are of this kind, 17 of them after the last CT player
      had died. Second, in 36 corpus and 11 holdout rounds, all later rounds with an equipment record, the recorded
      plant event lies before the end of freeze time. It is not a plant of the live round, and 12 of these rounds
      were won by the CT side by elimination.
  plant_time_missing
      The round record has a plant but no plant time in seconds. `planted` can then never turn on. The record has a
      plant time whenever the end of freeze time is known and the plant event lies after it. In the rounds without an
      equipment record the end of freeze time is not known. In the 47 rounds just named it is known, and the plant
      event lies before it. The script checks both statements in every round whose record holds the plant tick.
  export_ends_before_plant
      The round record has a plant and its time, but the last exported state of the round lies before it
      (last_exported_tick in rounds.parquet, on the clock of the released states). No exported state could
      then carry the flag. In rounds that the T side won by elimination this is usually an ordinary plant in
      the last seconds of the round or just after it. A round that ends by explosion or defusal lasts at least
      five more seconds after the plant, so there it means that the recording breaks off.
  recording_cut_short
      The recorded positions of the round stop before the round was decided. All observations of the round are
      used, those taken once per second and those taken at kills. Both conditions must hold.
      1. The recording breaks off after the last observation of the round. The first observation of the next
         round follows more than 5 s later or has a lower tick. In 95% of rounds it follows within 1 s.
      2. The round was not yet decided at its last observation:
           won by elimination    no observation after the end of freeze time shows every player of the eliminated
                                 side dead, and the kill records up to the last observation have fewer than five
                                 dead players of that side (not judged in rounds marked extra_entity in
                                 evidence/quality_flags.parquet)
           time ran out          less than 114 s have elapsed (the limit is 115 s)
           explosion             less than 40 s have passed since the plant (the bomb explodes after 41 s)
           defusal               less than 4 s have passed since the plant (a defusal takes at least 5 s)
           explosion or defusal  the record has no plant. The round cannot end this way without one, so the
                                 plant falls in the missing part.
         The three limits in seconds are one second short, because the estimated end of freeze time is up to
         about one second late. They are not used in rounds marked starts_after_freeze_end, whose clock is off
         by more in all but two of them (see build_quality_flags.py).
      The observations at kills are needed for the first rule. After the last round of a half and after a knife
      round the recording often breaks off within a second of the deciding kill. The last observation taken once
      per second then still shows a living player, although no live play is missing.
      Some rounds are not found. The last round of a recording is never marked, because a recording normally stops
      within a second of the final decision. A round that ended by defusal and is cut later than 4 s after the plant
      is not marked, and an explosion or defusal with a recorded plant but no plant time is not judged. A round
      that loses observations on the way but is recorded up to its decision is not marked either.
      The parser that made the position files drops every tick on which a timeout or pause flag of the game is
      set, and a timeout can be called while a round is still being played. This explains the missing part
      wherever it could be checked. results/v1_2/data_facts.json compares the column with the 962 rounds that
      were parsed again from raw recordings: it marks the four rounds in which such a flag was set before the
      decision and no other.

Run:   python benchmark/v1_2/export_plant_records.py --db FILE --positions FOLDER [--workers 2]
           writes evidence/plant_records.parquet
       python benchmark/v1_2/export_plant_records.py --db FILE --positions FOLDER --check
           rebuilds the table, compares it with the released file and writes nothing
Time:  about 5 to 12 minutes with two workers, nearly all of it for the 15,924 position files. Under 2 GB of memory.
The counts are written by benchmark/v1_2/data_facts.py, which needs released files only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C

TICK = 64
RK = C.RK
OUT = C.P.ROOT / "evidence" / "plant_records.parquet"
SPLITS = {"corpus": (C.P.STATES, C.P.ROOT / "data", C.MAPS), "holdout": (C.P.HOLDOUT_STATES, C.P.ROOT / "data_holdout", C.HOLDOUT_MAPS)}
SCHEMA = pa.schema([("split", pa.string()), ("demo_id", pa.int64()), ("round_num", pa.int64()), ("plant_recorded", pa.bool_()),
                    ("plant_time_missing", pa.bool_()), ("export_ends_before_plant", pa.bool_()), ("recording_cut_short", pa.bool_())])
BREAK = 5                                                       # seconds without an observation before the next round
ROUND_LIMIT, EXPLODES, SHORTEST_DEFUSAL = 115, 41, 5            # game rules, in seconds
CLOCK_ERROR = 1                                                 # the estimated end of freeze time is up to about this many seconds late


def query(db: Path, sql: str, **tables) -> pd.DataFrame:
    import duckdb
    con = duckdb.connect(str(db), read_only=True, config={"memory_limit": "1500MB", "threads": 2})
    try:
        for name, table in tables.items():
            con.register(name, table)
        return con.execute(sql).fetch_df()
    finally:
        con.close()


def round_records(db: Path) -> pd.DataFrame:
    """One record per round, read by a full scan of the table."""
    r = query(db, """SELECT demo_id, round_num, match_id AS record_match, LOWER(map_name) AS record_map, winner_side,
                            win_reason AS record_reason, bomb_planted, plant_time_s, plant_tick, freeze_end_tick FROM map_rounds""")
    r["bomb_planted"] = r.bomb_planted.fillna(False).astype(bool)
    assert not (r.plant_time_s.notna() & ~r.bomb_planted).any(), "no plant time without a plant"
    return r


def recorded_deaths(db: Path, t: pd.DataFrame) -> pd.DataFrame:
    """Players of each side that the kill records have as dead between the end of freeze time and the last observation."""
    return query(db, """SELECT demo_id, round_num, COUNT(DISTINCT victim_steamid) FILTER (LOWER(victim_side) = 'ct') AS ct_dead,
                               COUNT(DISTINCT victim_steamid) FILTER (LOWER(victim_side) = 't') AS t_dead
                        FROM demo_kills JOIN ends USING (demo_id, round_num) WHERE tick BETWEEN fe_tick AND last_tick
                        GROUP BY demo_id, round_num""", ends=t[RK + ["fe_tick", "last_tick"]])


def released_rounds(records: pd.DataFrame) -> pd.DataFrame:
    """One row per released round with its record, after the check that the records reproduce the released plant columns."""
    out, n_states = [], 0
    for split, (states, folder, maps) in SPLITS.items():
        rounds = pd.read_parquet(folder / "rounds.parquet").merge(records, on=RK, how="left", validate="one_to_one")
        for m in maps:
            s = pd.read_parquet(states / f"{m}.parquet", columns=RK + ["tick", "elapsed_s", "fe_tick", "planted", "time_since_plant"])
            g = s.groupby(RK).agg(fe_tick=("fe_tick", "first")).reset_index()
            g = g.merge(rounds[rounds.map_name == m], on=RK, how="left", validate="one_to_one")
            assert g.bomb_planted.notna().all(), "every released round has a record"
            assert (g.record_match == g.match_id).all() and (g.record_map == m).all() and (g.record_reason == g.win_reason).all()
            assert ((g.winner_side == "ct") == (g.label_ct == 1)).all()

            s = s.merge(g[RK + ["bomb_planted", "plant_time_s"]], on=RK, how="left", validate="many_to_one")
            elapsed = s.elapsed_s.astype(np.float64)
            on = s.bomb_planted.astype(bool) & (elapsed >= s.plant_time_s)
            since = np.where(on, elapsed - s.plant_time_s, 0.0).astype(np.float32)
            assert (on == (s.planted == 1)).all() and (since == s.time_since_plant.to_numpy(np.float32)).all(), (m, "plant columns")
            n_states += len(s)
            out.append(g.assign(split=split))
    t = pd.concat(out, ignore_index=True)
    print(f"the records reproduce planted and time_since_plant in all {n_states:,} states of {len(t):,} rounds", flush=True)
    return t


def ends_of_rounds(task: tuple[str, int]) -> pd.DataFrame:
    """Per round of one recording: the last observation, the seconds to the next round and the last tick at which a side had no living player."""
    path, demo_id = task
    p = pq.read_table(path, columns=["tick", "round_num", "side", "health"], use_threads=False).to_pandas()
    ticks = p.groupby("round_num").tick.agg(["min", "max"]).sort_index()
    alive = (p.health > 0).groupby([p.side, p.round_num, p.tick]).any()
    out = alive[~alive].reset_index().groupby(["side", "round_num"]).tick.max()
    return pd.DataFrame({"demo_id": demo_id, "round_num": ticks.index, "last_tick": ticks["max"].to_numpy(),
                         "to_next_s": ((ticks["min"].shift(-1) - ticks["max"]) / TICK).to_numpy(),
                         **{f"{side}_out_tick": out[out.index.get_level_values("side") == side].droplevel("side").reindex(ticks.index).to_numpy(np.float64)
                            for side in ("ct", "t")}})


def build(db: Path, positions: Path, workers: int) -> pa.Table:
    t = released_rounds(round_records(db))
    recordings = t[["demo_id", "map_name"]].drop_duplicates().sort_values("demo_id")
    tasks = [(str(positions / f"{int(d):07d}_{m}.parquet"), int(d)) for d, m in zip(recordings.demo_id, recordings.map_name)]
    ends = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, e in enumerate(pool.map(ends_of_rounds, tasks, chunksize=16), 1):
            ends.append(e)
            if i % 3000 == 0:
                print(f"{i:,} of {len(tasks):,} position files", flush=True)
    t = t.merge(pd.concat(ends, ignore_index=True), on=RK, how="left", validate="one_to_one")
    assert t.last_tick.notna().all(), "every released round is in the position files"
    t = t.merge(recorded_deaths(db, t), on=RK, how="left", validate="one_to_one")
    flags = pq.read_table(C.FLAGS, columns=RK + ["extra_entity", "starts_after_freeze_end", "equipment_missing"]).to_pandas()
    t = t.merge(flags, on=RK, how="left", validate="one_to_one")

    reason, plant = t.win_reason, t.plant_time_s
    t["plant_recorded"] = t.bomb_planted.astype(bool)
    t["plant_time_missing"] = t.plant_recorded & plant.isna()
    t["export_ends_before_plant"] = (t.last_exported_tick - t.fe_tick) / TICK < plant          # False without a plant time
    early, tick = t.plant_time_missing & ~t.equipment_missing, t.plant_tick.notna()             # early: the plant event lies before the live round
    assert (t.freeze_end_tick.isna() == t.equipment_missing)[tick].all() and (t.plant_tick < t.freeze_end_tick)[early & tick].all()
    print(f"plant event before the end of freeze time: {early.sum()} rounds, confirmed by the ticks in all {(early & tick).sum()} that have them")

    breaks_off = (t.to_next_s > BREAK) | (t.to_next_s < 0)      # to_next_s is missing in the last round of a recording
    seen = (t.last_tick - t.fe_tick) / TICK                     # seconds from the estimated end of freeze time to the last observation
    not_eliminated = pd.Series(False, index=t.index)
    for side in ("ct", "t"):
        not_eliminated |= (reason == f"{side}_killed") & ~(t[f"{side}_out_tick"] >= t.fe_tick) & ~(t[f"{side}_dead"] >= 5)
    before_limit = (((reason == "time_ran_out") & (seen < ROUND_LIMIT - CLOCK_ERROR))
                    | ((reason == "bomb_exploded") & (seen < plant + EXPLODES - CLOCK_ERROR))
                    | ((reason == "bomb_defused") & (seen < plant + SHORTEST_DEFUSAL - CLOCK_ERROR)))
    plant_not_seen = reason.isin(["bomb_exploded", "bomb_defused"]) & ~t.plant_recorded
    undecided = (not_eliminated & ~t.extra_entity) | (before_limit & ~t.starts_after_freeze_end) | plant_not_seen
    t["recording_cut_short"] = breaks_off & undecided
    print(f"next round follows within 1 s: {t.to_next_s.between(0, 1).sum() / t.to_next_s.notna().sum():.1%} of rounds that are not the last of a recording")

    t = t.sort_values(["split", "demo_id", "round_num"], kind="stable").reset_index(drop=True)
    return pa.Table.from_pandas(t[SCHEMA.names], schema=SCHEMA, preserve_index=False).replace_schema_metadata(None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True, help="database with the round records (a backup)")
    ap.add_argument("--positions", type=Path, required=True, help="folder with the position files")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check", action="store_true", help="compare with the released file and write nothing")
    args = ap.parse_args()
    tab = build(args.db, args.positions, args.workers)
    if args.check:
        assert pq.read_table(OUT).equals(tab), "the rebuilt table differs from the released file"
        print("identical to evidence/plant_records.parquet")
        return
    pq.write_table(tab, OUT, compression="zstd", compression_level=19, use_dictionary=["split"])
    print(f"evidence/plant_records.parquet: {tab.num_rows:,} rounds")


if __name__ == "__main__":
    main()
