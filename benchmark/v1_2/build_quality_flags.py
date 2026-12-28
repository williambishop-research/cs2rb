"""Known data faults of the released rounds, one row per round: evidence/quality_flags.parquet.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md. The state tables are left as they were released and no reported model is
refitted. The file marks the rounds with a known fault so that they can be corrected or removed. All
marks are for single rounds, except equipment_value_too_high, which marks whole recordings.

There is one row for every round with at least one released state (corpus and holdout), keyed by
demo_id and round_num. The columns that come from the released files alone are:

  split, map_name, demo_id, match_id, round_num, states
      The keys, and the number of released states of the round.
  equipment_missing
      ct_equip and t_equip are NaN: no economy record exists for the round.
  equipment_stored_as_zero
      ct_equip and t_equip are both 0. Five players always carry equipment, so 0 means missing. In
      one corpus round (19176, round 2) only t_equip is 0. It is not marked.
  plant_flag_missing
      The round ended by explosion or defusal, but no released state has planted = 1. Same rule as
      benchmark/v1_1/posthoc_plant_flag.py. The flag is a lower bound, because the released files
      cannot show a missing plant flag in a round that the T side won by elimination. In rounds that
      start late or have no equipment record the plant flag almost never turns on, whatever the ending
      (plant_flag_by_ending in the result file), and the position files show a plant in most of these
      rounds that the T side won by elimination (plants_seen in the result file). A user who needs a
      correct plant flag should therefore also remove the rounds marked by equipment_missing or
      starts_after_freeze_end. The other marked rounds are of a different kind. In nearly all of them
      no plant is seen that a released state follows, because the recording of the round breaks off.
  duplicate_copy
      The states of the round repeat the states of a round of the same map with a lower demo_id, or of
      an earlier round of the same recording. They are equal in every column except the keys (demo_id,
      match_id, round_num) and is_pistol, which follows the round number. The first copy is not marked.
      The second copy of a recording is stored under another match ID, which can be the lower one.
  starts_after_freeze_end (corpus)
      The estimated freeze end is one second after the first retained frame of the round, which is
      the earliest that the estimate allows for. The players are already moving when the recording of
      the round begins, so its clock starts too late. Four corpus rounds and three holdout rounds are
      the exception. In two of them (16822 and 18533, round 1, both knife rounds) the players still
      stand at their start positions in the first retained frame, so the clock is right. In the other
      five the clock starts too early (see clock_starts_too_early below). These seven are the only
      marked rounds with an equipment record (late_start_and_equipment_record in the result file). The
      first retained frames of the corpus are in evidence/freeze_rounds.parquet.
  equipment_value_too_high
      The mark is for whole recordings. It is set for every round of a recording in which the higher
      equipment value of the two sides lies between 6,500 and 15,000 in a round stored as number 1 or 13.
      A round in which a side has more than 15,000 is not a pistol round and does not count. In every such
      round with recorded weapons a primary weapon is held (weapons_in_stored_rounds_1_and_13 in the result
      file). The usual value of a side in a pistol round is about 4,300. The position files show only
      pistols, knives, grenades and the C4 in the 111 rounds with this sign, so their stored value is
      several thousand too high. In 55 of the 56 marked recordings both rounds show the sign, always on the
      same side or sides. Taken together, the other rounds of these recordings show the excess as well. On
      the sides concerned only 15 of 1,292 values are below 5,000, the limit of the eco buy class, and the
      lowest is 3,900. The unmarked recordings would lead one to expect about 82 such values in the same
      round numbers, and their lowest value is 1,000. On the other sides of the marked recordings 56 of 974
      values are below 5,000, close to the 61 expected (equipment_value_too_high_in_other_rounds in the
      result file). All rounds of these recordings are therefore marked. Recordings with a smaller excess
      would not be found, so the flag is a lower bound.

These columns need the position files, which are not released (option --positions):

  plant_site
      The bombsite of the plant, 'a' or 'b'. It is the callout of the living T player who holds the
      C4 inside a bombsite in the 3.5 s before the plant (last sample). If no carrier can be read, it
      is the only bombsite in which a living T player stands in that window. It is '' if the round
      has no planted state or neither reading is possible. The window closes 0.2 s after the plant to
      allow for rounding of the plant time. Only the samples taken once a second are used, not the
      additional samples taken at kills.
  plant_site_checked
      plant_site could be read and the released states name a site (site_a or site_b), so that the
      two can be compared. In a few rounds the released site is unknown (both columns 0). They have a
      plant_site but are not counted as checked.
  wrong_plant_site
      plant_site_checked, and the released site is the other one.
  knife_round
      After the estimated freeze end, more than 98% of the samples of living players hold a knife or
      the C4 (samples without a weapon name are left out), and this is seen in more than 50 samples or
      in every sample taken at a kill. A round is also marked if the equipment of both sides is 3,250,
      the value of five armour vests without a pistol. Wherever weapons are recorded, this value
      occurs in knife rounds only. The flag is a lower bound. The first recordings of the corpus have
      no weapon field, and a round that ends within a few samples cannot be judged, so False can also
      mean unknown.
  extra_entity
      In at least one released state an entity that is not a player is counted as a living player. The
      rule finds it as an entity that stays at the same position for as long as it is alive after the
      freeze end (path below 1 unit, at least 2 samples), on a side with more than five living entities
      since the freeze end. States with more than five living entities on a side at once are not
      released, so the states found here come after a player of that side has died. Motionless
      entities on a side with five or fewer are not marked, because they move in other rounds of the
      recording and are therefore players. An extra entity that moves, or that stands on a side with
      fewer than five living players, would not be found, so the flag is a lower bound.
  starts_after_freeze_end (holdout)
      Same rule as in the corpus. The released holdout states show it only where fe_tick is 128.
  clock_starts_too_early
      One entity jumps to its start position while everybody else stands still, and the freeze end was
      estimated at that jump. Nobody moves for at least 5 s afterwards, so elapsed_s is too high and
      some states are taken before the round goes live. The plant time is counted from the same wrong
      start, so planted, time_since_plant and the site columns turn on too early. In 21 of the 23
      marked rounds with planted states, 81 states have planted = 1 although a living T player holds
      the C4 later in the round. The rule does not find a clock that starts less than 5 s too early.
      The result file lists the marked rounds with the time until the next movement.

results/v1_2/quality_flags.json holds the counts per flag for the corpus, its partitions and the
holdout, the late starts with and without an equipment record, the duplicate pairs, the split of the
plant_flag_missing rounds, the plant flag by ending of the round, the equipment values of the recordings
marked by equipment_value_too_high outside the pistol rounds, the number of extra-entity states under a
stricter rule and two looser rules, and three counts about other round-level columns (pistol flag, buy
class, plants completed after time ran out). at_least_one_flag counts the rounds with any of the ten
flags.

plants_seen in the result file (needs the position files) compares the plant flag with the plants that
can be seen. A plant is seen if the last player who holds the C4 stands still with it on a bombsite for
at least 3 samples and is alive without it in the next sample. Only plants that a released state follows
are counted. The first recordings of the corpus have no weapon field and are left out.

Run:   python benchmark/v1_2/build_quality_flags.py --positions FOLDER [--workers 3]
           reads the position files (<demo_id, seven digits>_<map>.parquet) and writes both files
       python benchmark/v1_2/build_quality_flags.py --check
           rebuilds everything that the released files determine and compares it with both files
       python benchmark/v1_2/build_quality_flags.py --check --positions FOLDER
           rebuilds everything, compares it with both files and writes nothing
Needs: the state tables of both periods, data/, data_holdout/, evidence/freeze_rounds.parquet and
       results/v1_1/posthoc_plant_flag.json.
Time:  8 to 35 minutes with the position files and three workers, depending on what else the machine
       does, and 1 to 2 minutes without them. Under 3 GB of memory.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common as C

TICK = 64
RK = C.RK
SPLITS = {"corpus": (C.P.STATES, C.P.ROOT / "data", C.MAPS), "holdout": (C.P.HOLDOUT_STATES, C.P.ROOT / "data_holdout", C.HOLDOUT_MAPS)}
GROUPS = ["corpus", "train", "validation", "test", "holdout"]
BOMB_END = ["bomb_exploded", "bomb_defused"]
ENDINGS = {"explosion_or_defusal": BOMB_END, "t_side_won_by_elimination": ["ct_killed"]}
NOT_STATE = ["demo_id", "match_id", "round_num", "is_pistol"]   # differ between two copies of a state (is_pistol follows round_num)
TOKENS = [f"p{i}_{c}" for i in range(10) for c in ("x", "y", "hp")]

FLAGS = ["equipment_missing", "equipment_stored_as_zero", "wrong_plant_site", "plant_flag_missing", "duplicate_copy", "knife_round",
         "extra_entity", "starts_after_freeze_end", "clock_starts_too_early", "equipment_value_too_high"]
RELEASED = ["split", "map_name", "demo_id", "match_id", "round_num", "states", "equipment_missing", "equipment_stored_as_zero",
            "plant_flag_missing", "duplicate_copy", "equipment_value_too_high"]
BOOL = pa.bool_()
SCHEMA = pa.schema([
    ("split", pa.string()), ("map_name", pa.string()), ("demo_id", pa.int64()), ("match_id", pa.int32()), ("round_num", pa.int64()),
    ("states", pa.int32()), ("equipment_missing", BOOL), ("equipment_stored_as_zero", BOOL), ("wrong_plant_site", BOOL),
    ("plant_site", pa.string()), ("plant_site_checked", BOOL), ("plant_flag_missing", BOOL), ("duplicate_copy", BOOL),
    ("knife_round", BOOL), ("extra_entity", BOOL), ("starts_after_freeze_end", BOOL), ("clock_starts_too_early", BOOL),
    ("equipment_value_too_high", BOOL)])

PLANT_WINDOW = (-3.5 * TICK, 0.2 * TICK)
KNIFE_NAMES = ("knife", "karambit", "bayonet", "dagger")
C4 = "C4 Explosive"
PISTOLS = {"CZ75-Auto", "Desert Eagle", "Dual Berettas", "Five-SeveN", "Glock-18", "P2000", "P250", "R8 Revolver", "Tec-9", "USP-S"}
UTILITY = {"Decoy Grenade", "Flashbang", "High Explosive Grenade", "Incendiary Grenade", "Molotov", "Smoke Grenade", "Zeus x27"}
KNIFE_SHARE, KNIFE_SAMPLES = 0.98, 50
PLANT_SAMPLES = 3                                               # a plant takes 3.2 s
CLOCK_LIMIT, STILL_SECONDS = 115, 5
# Equipment value of a side: at most PISTOL_LIMIT is a pistol buy. In stored rounds 1 and 13 no higher value of the two sides lies
# between 11,850 and 18,000. Wherever weapons are recorded, somebody holds a primary weapon in every round above that gap and in
# one round below it (weapons_in_stored_rounds_1_and_13 in the result file).
PISTOL_LIMIT, TOO_HIGH, NOT_PISTOL_LIMIT, FIVE_VESTS = 5500, 6500, 15000, 3250
ECO_LIMIT = 5000                                                # a lower equipment value is an eco buy outside the pistol rounds

# Rules for an extra entity, from its path, extent and number of samples while it is alive after the freeze end of the round.
EXTRA_RULES = {
    "used": ("path below 1 unit, at least 2 samples, more than five living entities on the side",
             lambda e: (e.path < 1) & (e.samples >= 2) & (e.on_side > 5)),
    "stricter": ("path below 1 unit, at least 30 samples, more than five living entities on the side",
                 lambda e: (e.path < 1) & (e.samples >= 30) & (e.on_side > 5)),
    "looser_movement": ("extent below 100 units, at least 2 samples, more than five living entities on the side",
                        lambda e: (e.extent < 100) & (e.samples >= 2) & (e.on_side > 5)),
    "looser_side": ("path below 1 unit, at least 2 samples, any number of living entities on the side",
                    lambda e: (e.path < 1) & (e.samples >= 2)),
}


# ---------------------------------------------------------------- released files

def released_rounds(split: str, m: str) -> pd.DataFrame:
    """One row per round with states: keys, stored round-level fields, plant and a fingerprint of the states."""
    cols = RK + ["match_id", "tick", "fe_tick", "win_reason", "label_ct", "ct_hp", "t_hp", "ct_equip", "t_equip", "ct_buy", "t_buy", "is_pistol",
                 "planted", "time_since_plant", "site_a", "site_b"]
    s = pd.read_parquet(SPLITS[split][0] / f"{m}.parquet", columns=cols + TOKENS).sort_values(RK + ["tick"], kind="stable")
    g = s.groupby(RK, sort=True)
    fixed = ["match_id", "win_reason", "fe_tick", "ct_equip", "t_equip", "ct_buy", "t_buy", "is_pistol"]
    assert (g[fixed].nunique(dropna=False) == 1).all(axis=None), "round-level fields are constant within a round"
    r = g[fixed].first()
    r["states"] = g.size()

    # The fingerprint adds up one hash per state, which includes the position of the state in the round.
    content = s[["label_ct", "ct_hp", "t_hp"]].astype(np.float32)
    for c in ("x", "y", "hp"):
        slots = np.sort(s[[f"p{i}_{c}" for i in range(10)]].to_numpy(np.float32), axis=1)      # slot order carries no meaning
        content[[f"{c}{i}" for i in range(10)]] = slots
    content["position"] = g.cumcount()
    s["fingerprint"] = pd.util.hash_pandas_object(content, index=False)
    r["fingerprint"] = s.groupby(RK).fingerprint.sum()

    p = s[s.planted == 1]
    site = np.where(p.site_a == 1, "a", np.where(p.site_b == 1, "b", ""))
    p = p[RK].assign(stored_site=site, plant_tick=p.tick - p.time_since_plant.astype(np.float64) * TICK).groupby(RK)
    assert (p.stored_site.nunique() == 1).all(), "the stored site is constant within a round"
    r["planted_states"] = p.size()
    r["planted_states"] = r.planted_states.fillna(0).astype(int)
    r["stored_site"], r["plant_tick"] = p.stored_site.first(), p.plant_tick.first()
    r["stored_site"] = r.stored_site.fillna("")
    r = r.reset_index()
    r.insert(0, "split", split)
    r.insert(1, "map_name", m)
    return r


def too_high_in_pistol_round(t: pd.DataFrame) -> pd.Series:
    """Stored rounds 1 and 13 in which the higher equipment value of the two sides is above TOO_HIGH and at most NOT_PISTOL_LIMIT."""
    value = t[["ct_equip", "t_equip"]].max(axis=1)
    return (t.is_pistol == 1) & (value > TOO_HIGH) & (value <= NOT_PISTOL_LIMIT)


def released_table() -> pd.DataFrame:
    """The rounds of both periods with the columns that the released files determine."""
    t = pd.concat([released_rounds(split, m) for split, (_, _, maps) in SPLITS.items() for m in maps], ignore_index=True)
    assert not t.duplicated(RK).any()
    splits = pd.read_parquet(C.P.ROOT / "data" / "splits.parquet")
    t = t.merge(splits, on=["map_name", "match_id"], how="left", validate="many_to_one")
    t["partition"] = t.partition.where(t.split == "corpus", "holdout")
    assert t.partition.notna().all()
    for split, (_, data_dir, _) in SPLITS.items():              # the same rounds and state counts as rounds.parquet
        rounds = pd.read_parquet(data_dir / "rounds.parquet", columns=RK + ["v1_states"]).query("v1_states > 0").set_index(RK).v1_states
        assert t[t.split == split].set_index(RK).states.sort_index().astype(int).equals(rounds.sort_index().astype(int)), split

    assert (t.ct_equip.isna() == t.t_equip.isna()).all()
    t["equipment_missing"] = t.ct_equip.isna()
    t["equipment_stored_as_zero"] = (t.ct_equip == 0) & (t.t_equip == 0)
    t["plant_flag_missing"] = t.win_reason.isin(BOMB_END) & (t.planted_states == 0)
    t["equipment_value_too_high"] = t.demo_id.isin(t.demo_id[too_high_in_pistol_round(t)])
    same = ["map_name", "states", "fingerprint"]
    first = t.sort_values(RK).groupby(same, sort=False)[RK].transform("first")
    t["first_demo_id"], t["first_round_num"] = first.demo_id, first.round_num
    t["duplicate_copy"] = (t.first_demo_id != t.demo_id) | (t.first_round_num != t.round_num)

    freeze = pd.read_parquet(C.P.ROOT / "evidence" / "freeze_rounds.parquet", columns=RK + ["first_tick", "fe_tick"])
    t = t.merge(freeze, on=RK, how="left", validate="one_to_one", suffixes=("", "_evidence"))
    corpus = t.split == "corpus"
    assert (t.fe_tick == t.fe_tick_evidence)[corpus].all()
    t["starts_after_freeze_end"] = (t.fe_tick - t.first_tick == TICK).where(corpus)
    return t.drop(columns=["fe_tick_evidence", "first_tick"])


def distinct_matches(t: pd.DataFrame) -> int:
    """Matches left when a match is dropped if all of its recordings are also stored under another match ID that stays."""
    content = t.groupby("match_id").first_demo_id.agg(frozenset)
    shared = set(t.loc[t.duplicate_copy, "first_demo_id"])
    keep = content[[bool(c & shared) for c in content]].to_dict()
    candidates = len(keep)
    for match in sorted(keep, key=lambda k: (len(keep[k]), -k)):
        if any(keep[match] <= other for k, other in keep.items() if k != match):
            del keep[match]
    return len(content) - (candidates - len(keep))


def duplicates(t: pd.DataFrame) -> dict:
    """The recordings and rounds stored twice, confirmed on every column of the released states."""
    def recording(split: str, m: str, demo: int) -> pd.DataFrame:
        return pd.read_parquet(SPLITS[split][0] / f"{m}.parquet", filters=[("demo_id", "==", demo)]).sort_values(["round_num", "tick"])

    rec = t.groupby("demo_id").agg(split=("split", "first"), partition=("partition", "first"), map_name=("map_name", "first"),
                                   match_id=("match_id", "first"), rounds=("states", "size"), states=("states", "sum"))
    pairs, within = [], []
    for (m, first, second), g in t[t.duplicate_copy].groupby(["map_name", "first_demo_id", "demo_id"]):
        a, b = recording(rec.split[first], m, first), recording(rec.split[second], m, second)
        assert len(g) == g.first_round_num.nunique()
        if first == second:
            a, b = a[a.round_num.isin(g.first_round_num)], b[b.round_num.isin(g.round_num)]
            within.append({"demo_id": int(first), "map_name": m, "partition": rec.partition[first], "rounds_in_recording": int(rec.rounds[first]),
                           "copied_rounds": sorted(int(x) for x in g.round_num), "first_rounds": sorted(int(x) for x in g.first_round_num),
                           "states": int(g.states.sum())})
        else:
            assert len(g) == rec.rounds[second] == rec.rounds[first] and (g.round_num == g.first_round_num).all(), "the whole recording is a copy"
            pairs.append({"map_name": m, "rounds": int(len(g)), "states": int(g.states.sum()),
                          **{f"{n}_{k}": (int(rec[k][d]) if k == "match_id" else rec[k][d])
                             for n, d in (("first", first), ("second", second)) for k in ("match_id", "partition")},
                          "first_demo_id": int(first), "second_demo_id": int(second)})
        state = [c for c in a.columns if c not in NOT_STATE]
        assert first == second or a.is_pistol.to_numpy().tolist() == b.is_pistol.to_numpy().tolist()
        assert a[state].reset_index(drop=True).equals(b[state].reset_index(drop=True)), "both copies hold the same states"
    out = {"pairs": sorted(pairs, key=lambda x: x["second_demo_id"]), "repeated_rounds_within_a_recording": within,
           "columns_compared": len(state)}
    for split in SPLITS:
        a, b = t[t.split == split], t[(t.split == split) & ~t.duplicate_copy]
        out[split] = {"recordings": int(a.demo_id.nunique()), "recordings_without_second_copies": int(b.demo_id.nunique()),
                      "matches": int(a.match_id.nunique()), "matches_without_second_copies": int(b.match_id.nunique()), "distinct_matches": distinct_matches(a),
                      "second_copies": sum(rec.split[p["second_demo_id"]] == split for p in pairs)}
    return out


# ---------------------------------------------------------------- position files

def steps(p: pd.DataFrame, by: list[str]) -> np.ndarray:
    """Distance of every sample from the previous sample of the same group. It is NaN for the first sample."""
    d = p.groupby(by, sort=False, observed=True)[["x", "y"]].diff()
    return np.hypot(d.x, d.y)


def scan_recording(path: Path, rounds: pd.DataFrame, states: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the flags need from one position file: one row per round, and one row per state and suspected extra entity."""
    f = pq.ParquetFile(path)
    weapon = ["active_weapon"] if "active_weapon" in f.schema_arrow.names else []
    tab = f.read(columns=["tick", "round_num", "steamid", "side", "x", "y", "place", "health", "kind"] + weapon, use_threads=False)
    for i, name in enumerate(tab.column_names):
        if pa.types.is_string(tab.schema.field(i).type) or pa.types.is_large_string(tab.schema.field(i).type):
            tab = tab.set_column(i, name, tab.column(i).dictionary_encode())
    p = tab.to_pandas()
    p = p[p.round_num.isin(rounds.index)]
    out = rounds[["fe_tick", "plant_tick"]].copy()
    at_kill = p[(p.kind == "kill") & (p.health > 0) & (p.tick >= p.round_num.map(out.fe_tick))]
    p = p[p.kind == "1hz"].sort_values(["round_num", "steamid", "tick"])
    out["first_tick"] = p.groupby("round_num").tick.min()

    # movement at the estimated freeze end, and time until the next movement
    moving = p.loc[steps(p, ["round_num", "steamid"]) > 1, ["round_num", "tick"]]
    after = moving.tick - moving.round_num.map(out.fe_tick)
    out["moving_at_freeze_end"] = moving[after == 0].groupby("round_num").size()
    out["next_movement_s"] = after[after > 0].groupby(moving.round_num).min() / TICK

    p = p[p.side.isin(["ct", "t"]) & (p.health > 0)]
    p = p.assign(side=p.side.astype(str), entity=p.steamid.cat.codes)

    # plant site
    letter = {c: c[-1].lower() for c in p.place.cat.categories if c.lower().startswith("bombsite")}
    t = p[(p.side == "t") & p.place.isin(letter)]
    t = t[(t.tick - t.round_num.map(out.plant_tick)).between(*PLANT_WINDOW)].sort_values(["round_num", "tick"])
    t["site"] = [letter[c] for c in t.place]
    sites = t.groupby("round_num").site
    out["only_site"] = sites.first().where(sites.nunique() == 1)
    out["carrier_site"] = t[t.active_weapon == C4].groupby("round_num").site.last() if weapon else None

    # weapons in hand
    p = p[p.tick >= p.round_num.map(out.fe_tick)]
    out["weapon_recorded"] = bool(weapon)
    if weapon:
        names = p.active_weapon.cat.categories
        knife_or_c4 = {n for n in names if n == C4 or any(k in n.lower() for k in KNIFE_NAMES)}
        held, at_kill = p[p.active_weapon.notna()], at_kill[at_kill.active_weapon.notna()]
        knife = held.active_weapon.isin(knife_or_c4).groupby(held.round_num)
        out["weapon_samples"], out["knife_share"] = knife.size(), knife.mean()
        out["knife_share_at_kills"] = at_kill.active_weapon.isin(knife_or_c4).groupby(at_kill.round_num).mean()
        out["primary_samples"] = (~held.active_weapon.isin(knife_or_c4 | PISTOLS | UTILITY)).groupby(held.round_num).sum()

    # the last player who holds the C4, and whether this player plants it there
    out["last_c4_tick"], out["plant_seen_tick"] = np.nan, np.nan
    if weapon:
        t = p[p.side == "t"].sort_values(["round_num", "tick"], kind="stable")
        last = t[t.active_weapon == C4].groupby("round_num").tail(1).set_index("round_num")
        t = t[t.entity == t.round_num.map(last.entity)]
        since = t.tick - t.round_num.map(last.tick)
        distance = np.hypot(t.x - t.round_num.map(last.x), t.y - t.round_num.map(last.y))
        still = t[(t.active_weapon == C4) & since.between(-PLANT_SAMPLES * TICK, 0) & (distance < 1)].groupby("round_num").size()
        on_site = last.index[last.place.isin(letter)]
        plant = t[(since > 0) & t.round_num.isin(on_site) & t.round_num.isin(still.index[still >= PLANT_SAMPLES])]
        out["last_c4_tick"], out["plant_seen_tick"] = last.tick, plant.groupby("round_num").tick.min()

    # released states before the round goes live, with the plant flag on too early, and after a plant that can be seen
    def count(states_found: pd.Series) -> pd.Series:
        return states_found.groupby(states.round_num).sum()

    out["states_before_next_movement"] = count(states.tick < states.round_num.map(out.fe_tick + out.next_movement_s * TICK))
    out["planted_states_with_c4_in_hand_later"] = count((states.planted == 1) & (states.tick < states.round_num.map(out.last_c4_tick)))
    out["states_after_plant_seen"] = count(states.tick > states.round_num.map(out.plant_seen_tick))

    # entities that hardly move
    who = ["round_num", "side", "entity"]
    p = p.assign(step=steps(p, who))
    g = p.groupby(who)
    e = g.agg(samples=("tick", "size"), path=("step", "sum"), x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max")).reset_index()
    e["extent"] = np.maximum(e.x1 - e.x0, e.y1 - e.y0)
    e["recording_path"] = e.entity.map(e.groupby("entity").path.sum())
    e["on_side"] = e.groupby(["round_num", "side"]).entity.transform("size")
    e = e.loc[(e.extent < 100) & (e.samples >= 2), who + ["samples", "path", "extent", "recording_path", "on_side"]]
    e = p[who + ["tick"]].merge(e, on=who).merge(states[["round_num", "tick", "ct_alive", "t_alive"]], on=["round_num", "tick"])
    e["living_on_side"] = np.where(e.side == "ct", e.ct_alive, e.t_alive)
    return out.drop(columns=["fe_tick", "plant_tick"]).reset_index(), e.drop(columns=["ct_alive", "t_alive"])


def scan_map(task: tuple[str, str, Path, pd.DataFrame]) -> tuple[list, list]:
    """scan_recording for every recording of one map. Empty tables and columns are left out."""
    split, m, folder, rounds = task
    states = pd.read_parquet(SPLITS[split][0] / f"{m}.parquet", columns=RK + ["tick", "ct_alive", "t_alive", "planted"])
    states = dict(list(states.groupby("demo_id")[["round_num", "tick", "ct_alive", "t_alive", "planted"]]))
    out, ent = [], []
    for d, g in rounds.groupby("demo_id"):
        a, b = scan_recording(folder / f"{d:07d}_{m}.parquet", g.set_index("round_num"), states[d])
        out.append(a.assign(demo_id=d).dropna(axis=1, how="all"))
        if len(b):
            ent.append(b.assign(demo_id=d))
    print(split, m, len(out), "position files read", flush=True)
    return out, ent


def position_columns(t: pd.DataFrame, folder: Path, workers: int) -> tuple[pd.DataFrame, dict]:
    """The columns that need the position files, and the counts that only the position files can give."""
    tasks = [(split, m, folder, t.loc[(t.split == split) & (t.map_name == m), RK + ["fe_tick", "plant_tick"]])
             for split, (_, _, maps) in SPLITS.items() for m in maps]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(scan_map, tasks))
    s = t.merge(pd.concat([x for out, _ in parts for x in out], ignore_index=True), on=RK, how="left", validate="one_to_one")
    ent = pd.concat([x for _, ent in parts for x in ent], ignore_index=True)
    assert s.first_tick.notna().all()

    late = s.fe_tick - s.first_tick == TICK
    corpus = s.split == "corpus"
    assert (late == s.starts_after_freeze_end)[corpus].all(), "the position files agree with evidence/freeze_rounds.parquet"
    s["starts_after_freeze_end"] = late

    both = s.carrier_site.notna() & s.only_site.notna()
    s["plant_site"] = s.carrier_site.fillna(s.only_site).fillna("")
    s["plant_site_checked"] = (s.plant_site != "") & (s.stored_site != "")
    s["wrong_plant_site"] = s.plant_site_checked & (s.plant_site != s.stored_site)
    by_weapon = (s.knife_share > KNIFE_SHARE) & ((s.weapon_samples > KNIFE_SAMPLES) | (s.knife_share_at_kills == 1))
    vests = (s.ct_equip == FIVE_VESTS) & (s.t_equip == FIVE_VESTS)
    s["knife_round"] = by_weapon | vests
    used = ent[EXTRA_RULES["used"][1](ent)]
    s["extra_entity"] = pd.MultiIndex.from_frame(s[RK]).isin(pd.MultiIndex.from_frame(used[RK]))

    s["weapon_recorded"] = s.weapon_recorded.astype(bool)
    s["clock_starts_too_early"] = (s.moving_at_freeze_end == 1) & (s.next_movement_s >= STILL_SECONDS)
    early = s[s.clock_starts_too_early]
    ent = ent.merge(s[RK + ["split", "partition"]], on=RK, validate="many_to_one")
    info = {
        "plant_site_readings": {
            split: {"planted_rounds": int((g.planted_states > 0).sum()), "read_from_the_carrier": int(g.carrier_site.notna().sum()),
                    "read_from_the_only_occupied_site": int((g.carrier_site.isna() & g.only_site.notna()).sum()),
                    "not_readable": int(((g.planted_states > 0) & (g.plant_site == "")).sum()),
                    "both_readings_possible": int(both[g.index].sum()),
                    "both_readings_differ": int((both & (s.carrier_site != s.only_site))[g.index].sum()),
                    "carrier_reading_differs_from_the_stored_site": int((g.carrier_site.notna() & (g.stored_site != "") & (g.carrier_site != g.stored_site)).sum()),
                    "only_occupied_site_differs_from_the_stored_site": int((g.only_site.notna() & (g.stored_site != "") & (g.only_site != g.stored_site)).sum())}
            for split, g in s.groupby("split", sort=False)},
        "recordings_without_weapon_field": {split: int(g[~g.weapon_recorded].demo_id.nunique()) for split, g in s.groupby("split", sort=False)},
        "knife_round_readings": {
            split: {"by_weapon": int(by_weapon[g.index].sum()), "by_equipment_value_only": int((vests & ~by_weapon)[g.index].sum()),
                    "rounds_with_3250_on_both_sides_and_weapon_field": int((vests & s.weapon_recorded)[g.index].sum()),
                    "of_which_knife_round_by_weapon": int((vests & by_weapon)[g.index].sum())}
            for split, g in s.groupby("split", sort=False)},
        "weapons_in_stored_rounds_1_and_13": {split: weapon_counts(g) for split, g in s.groupby("split", sort=False)},
        "clock_starts_too_early": {
            "rule": f"exactly one entity moves at the estimated freeze end, and nobody moves in the next {STILL_SECONDS} s",
            **{name: early_clock_counts(group(early, name)) for name in GROUPS},
            "list": early[["split"] + RK + ["states", "next_movement_s", "starts_after_freeze_end", "states_before_next_movement", "planted_states",
                                            "planted_states_with_c4_in_hand_later"]].to_dict("records")},
        "plants_seen": {
            "rule": f"the last player who holds the C4 stands still with it on a bombsite for at least {PLANT_SAMPLES} samples and is alive without it in the "
                    "next sample, and at least one released state follows that sample",
            **{name: seen_plant_counts(group(s, name)) for name in GROUPS}},
        "extra_entity_rules": {name: {"rule": text, **extra_entity_counts(ent[rule(ent)])} for name, (text, rule) in EXTRA_RULES.items()},
    }
    return s, info


def weapon_counts(t: pd.DataFrame) -> dict:
    """Whether players hold more than a pistol after the freeze end of stored rounds 1 and 13, by the higher equipment value of the sides."""
    t = t[t.round_num.isin([1, 13]) & t.weapon_recorded]
    value = t[["ct_equip", "t_equip"]].max(axis=1)
    bands = {"no_equipment_value": ~(value > 0), f"up_to_{TOO_HIGH}": (value > 0) & (value <= TOO_HIGH),
             f"{TOO_HIGH}_to_{NOT_PISTOL_LIMIT}": (value > TOO_HIGH) & (value <= NOT_PISTOL_LIMIT), f"above_{NOT_PISTOL_LIMIT}": value > NOT_PISTOL_LIMIT}
    return {name: {**size(t[band]), "with_a_primary_weapon": size(t[band & (t.primary_samples > 0)])} for name, band in bands.items()}


def early_clock_counts(t: pd.DataFrame) -> dict:
    """The rounds whose clock starts too early, and what this does to the plant columns. The C4 can be followed where weapons are recorded."""
    planted = t[t.planted_states > 0]
    return {**size(t), "of_which_starts_after_freeze_end": size(t[t.starts_after_freeze_end]),
            "states_before_next_movement": int(t.states_before_next_movement.sum()),
            "rounds_with_planted_states": int(len(planted)), "planted_states": int(planted.planted_states.sum()),
            "rounds_with_planted_states_and_weapon_field": int(planted.weapon_recorded.sum()),
            "rounds_planted_with_c4_in_hand_later": int((planted.planted_states_with_c4_in_hand_later > 0).sum()),
            "planted_states_with_c4_in_hand_later": int(planted.planted_states_with_c4_in_hand_later.sum())}


def seen_plant_counts(t: pd.DataFrame) -> dict:
    """Plants seen in the position files that released states follow, in rounds with and without the plant flag."""
    def counts_of(g: pd.DataFrame) -> dict:
        seen = g[g.states_after_plant_seen > 0]
        return {"rounds": int(len(g)), "rounds_with_a_plant_seen": int(len(seen)), "recordings_with_a_plant_seen": int(seen.demo_id.nunique()),
                "states_after_these_plants": int(seen.states_after_plant_seen.sum())}

    return {ending: {name: {"with_plant_flag": counts_of(g[g.planted_states > 0]), "without_plant_flag": counts_of(g[g.planted_states == 0])}
                     for name, g in by_start(t[t.weapon_recorded & t.win_reason.isin(reasons)]).items()} for ending, reasons in ENDINGS.items()}


def extra_entity_counts(e: pd.DataFrame) -> dict:
    """Released states in which the entities found by one rule are counted as living players."""
    def states(g: pd.DataFrame) -> int:
        return int(len(g.drop_duplicates(RK + ["tick"])))

    e = e.assign(moves=e.recording_path >= 1)
    sides = e.groupby(["split", "partition"] + RK + ["tick", "side"]).agg(extra=("entity", "size"), living=("living_on_side", "first"),
                                                                       moves=("moves", "max")).reset_index()
    out = {}
    for name in GROUPS:
        g = group(sides, name)
        out[name] = {"states": states(g), "rounds": int(len(g.drop_duplicates(RK))), "recordings": int(g.demo_id.nunique()),
                     "states_with_two_extra_entities_on_a_side": states(g[g.extra >= 2]),
                     "states_with_no_other_living_entity_on_that_side": states(g[g.extra >= g.living]),
                     "states_in_which_the_entity_moves_in_another_round": states(g[g.moves])}
    return out


# ---------------------------------------------------------------- counts

def group(t: pd.DataFrame, name: str) -> pd.DataFrame:
    return t[t.split == name] if name in SPLITS else t[t.partition == name]


def size(t: pd.DataFrame) -> dict:
    """Number of rounds in a table and of released states in these rounds."""
    return {"rounds": int(len(t)), "states": int(t.states.sum())}


def flag_counts(t: pd.DataFrame, flag: str) -> dict:
    """Rounds, states and recordings of one flag. First rounds are the rounds stored with number 1."""
    f, first = t[t[flag]], t.round_num == 1
    return {"rounds": int(len(f)), "share_of_rounds": len(f) / len(t), "states": int(f.states.sum()), "share_of_states": float(f.states.sum() / t.states.sum()),
            "recordings": int(f.demo_id.nunique()), "first_rounds": int((f.round_num == 1).sum()), "later_rounds": int((f.round_num != 1).sum()),
            "share_of_first_rounds": float(t.loc[first, flag].mean()), "share_of_later_rounds": float(t.loc[~first, flag].mean())}


def plant_site_counts(t: pd.DataFrame) -> dict:
    checked, wrong = t[t.plant_site_checked], t[t.wrong_plant_site]
    unknown = t[(t.planted_states > 0) & (t.stored_site == "")]
    return {"planted_rounds": int((t.planted_states > 0).sum()), "planted_states": int(t.planted_states.sum()), "checked_rounds": int(len(checked)),
            "wrong_rounds": int(len(wrong)), "wrong_share_of_checked_rounds": len(wrong) / len(checked), "wrong_recordings": int(wrong.demo_id.nunique()),
            "planted_states_in_wrong_rounds": int(wrong.planted_states.sum()), "stored_site_unknown_rounds": int(len(unknown)),
            "stored_site_unknown_states": int(unknown.planted_states.sum()), "stored_site_unknown_but_readable_rounds": int((unknown.plant_site != "").sum())}


def plant_flag_split(t: pd.DataFrame) -> dict:
    """The bomb-ended rounds without a plant flag, in first and later rounds, and how many of them start late."""
    bomb = t[t.win_reason.isin(BOMB_END)]
    out = {}
    for name, g in (("all_rounds", bomb), ("first_rounds", bomb[bomb.round_num == 1]), ("later_rounds", bomb[bomb.round_num != 1])):
        f = g[g.plant_flag_missing]
        out[name] = {"bomb_ended_rounds": int(len(g)), "plant_flag_missing": int(len(f)), "share": len(f) / len(g),
                     "of_which_starts_after_freeze_end": int(f.starts_after_freeze_end.sum()), "of_which_equipment_missing": int(f.equipment_missing.sum())}
    return out


def by_start(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The rounds that start late or have no equipment record, and all other rounds."""
    incomplete = t.starts_after_freeze_end | t.equipment_missing
    return {"late_start_or_no_equipment_record": t[incomplete], "other_rounds": t[~incomplete]}


def plant_flag_by_ending(t: pd.DataFrame) -> dict:
    """How often the plant flag turns on, by ending of the round, in rounds that start late or have no equipment record and in all others."""
    return {ending: {name: {"rounds": int(len(g)), "rounds_with_plant_flag": int((g.planted_states > 0).sum()), "share": float((g.planted_states > 0).mean())}
                     for name, g in by_start(t[t.win_reason.isin(reasons)]).items()} for ending, reasons in ENDINGS.items()}


def late_start_counts(t: pd.DataFrame) -> dict:
    """The rounds that start late, with and without an equipment record, and the other rounds without one."""
    late, missing = t.starts_after_freeze_end, t.equipment_missing
    return {"starts_after_freeze_end": size(t[late]), "of_which_equipment_missing": size(t[late & missing]),
            "of_which_with_equipment_record": size(t[late & ~missing]), "equipment_missing_without_late_start": size(t[~late & missing])}


def pistol_counts(t: pd.DataFrame) -> dict:
    """How often is_pistol (stored round number 1 or 13) marks a round that is not a pistol round. Three signs are used:
    a knife round, more than 15,000 of equipment on a side, and an extra opening round without a pistol buy. An extra
    opening round is a round 1 that is followed by a round 2 in which both sides hold a pistol buy (1 to 5,500). It has
    no pistol buy of its own if its equipment is missing or is that of five armour vests on each side (3,250). Where it has
    one, the first pistol round was probably annulled and replayed, and round 1 is not counted. The counts are lower bounds:
    a round without an equipment value is counted only if one of the other two signs applies. In weapon_counts the position
    files show which of these rounds are played with primary weapons."""
    f = t[t.is_pistol == 1]
    assert f.round_num.isin([1, 13]).all() and (f.round_num.isin([1, 13]).sum() == t.round_num.isin([1, 13]).sum())
    value, lower = t[["ct_equip", "t_equip"]].max(axis=1), t[["ct_equip", "t_equip"]].min(axis=1)
    second = t[(t.round_num == 2) & (lower > 0) & (value <= PISTOL_LIMIT)]
    opening = f[(f.round_num == 1) & f.demo_id.isin(second.demo_id)]
    no_buy = opening[opening.equipment_missing | ((opening.ct_equip == FIVE_VESTS) & (opening.t_equip == FIVE_VESTS))]
    rich = f[value[f.index] > NOT_PISTOL_LIMIT]
    wrong = f[f.knife_round | f.index.isin(rich.index) | f.index.isin(no_buy.index)]
    thirteen = f[f.round_num == 13]
    return {"flagged": size(f), "not_a_pistol_round": {**size(wrong), "share_of_rounds": len(wrong) / len(f), "share_of_states": float(wrong.states.sum() / f.states.sum())},
            "knife_round": size(f[f.knife_round]),
            "extra_opening_round": {**size(opening), "of_which_knife_round": size(opening[opening.knife_round]), "of_which_without_pistol_buy": size(no_buy)},
            "recordings_with_a_pistol_buy_in_round_2": int(second.demo_id.nunique()),
            f"equipment_above_{NOT_PISTOL_LIMIT}": size(rich), "recordings_with_round_13": int(thirteen.demo_id.nunique()),
            f"recordings_with_round_13_above_{NOT_PISTOL_LIMIT}": int(rich[rich.round_num == 13].demo_id.nunique())}


def high_equipment_counts(t: pd.DataFrame) -> dict:
    """Recordings whose stored equipment value is several thousand too high, found from stored rounds 1 and 13."""
    g = t[t.equipment_value_too_high]
    return {"rounds_found": int(too_high_in_pistol_round(t).sum()), "recordings": int(g.demo_id.nunique()), "rounds_in_these_recordings": int(len(g)),
            "states_in_these_recordings": int(g.states.sum()), "share_of_states": float(g.states.sum() / t.states.sum()), "demo_ids": sorted(int(d) for d in g.demo_id.unique())}


def high_equipment_in_other_rounds(t: pd.DataFrame) -> dict:
    """Whether the excess found in stored rounds 1 and 13 also shows in the other rounds of the marked recordings. A side that is
    stored several thousand too high should seldom have a low value. The expected number of low values comes from the unmarked
    recordings of both periods, on the same side and in the same round numbers. Rounds without an equipment value are left out."""
    sign = t[too_high_in_pistol_round(t)]
    sides = []
    for side in ("ct", "t"):
        v = t[["split", "demo_id", "round_num", "equipment_value_too_high"]].assign(side=side, value=t[f"{side}_equip"])
        sides.append(v.assign(sign=v.demo_id.isin(sign.demo_id[sign[f"{side}_equip"] > TOO_HIGH])))
    v = pd.concat(sides, ignore_index=True)
    v = v[~v.round_num.isin([1, 13]) & (v.value > 0)]
    v["low"] = v.value < ECO_LIMIT
    unmarked, marked = v[~v.equipment_value_too_high], v[v.equipment_value_too_high]
    rate = unmarked.groupby(["side", "round_num"]).low.mean().rename("expected")
    marked = marked.merge(rate, on=["side", "round_num"], how="left", validate="many_to_one")
    assert marked.expected.notna().all()

    def values(g: pd.DataFrame) -> dict:
        return {"recording_sides": int(len(g.drop_duplicates(["demo_id", "side"]))), "values": int(len(g)), "lowest_value": int(g.value.min()),
                f"values_below_{ECO_LIMIT}": int(g.low.sum())}

    def compared(g: pd.DataFrame) -> dict:
        return {name: {**values(h), f"expected_below_{ECO_LIMIT}": float(h.expected.sum())}
                for name, h in (("sides_with_the_sign", g[g.sign]), ("other_sides", g[~g.sign]))}

    pattern = (sign[["ct_equip", "t_equip"]] > TOO_HIGH).groupby(sign.demo_id)
    twice = pattern.size() == 2
    return {"recordings_with_the_sign_in_rounds_1_and_13": int(twice.sum()),
            "of_which_on_the_same_sides": int((twice & (pattern.nunique() == 1).all(axis=1)).sum()),
            "both_periods": compared(marked), **{split: compared(marked[marked.split == split]) for split in SPLITS},
            "unmarked_recordings": values(unmarked)}


def buy_class_counts(t: pd.DataFrame) -> dict:
    """Rounds in which ct_buy or t_buy differs from the class that the round number and the equipment value give."""
    def expected(v: pd.Series) -> np.ndarray:
        by_value = np.select([v < ECO_LIMIT, v < 10000, v < 20000], [1, 2, 3], 4)
        return np.where(v.isna(), -1, np.where(t.is_pistol == 1, 0, by_value))
    bad = t[(t.ct_buy != expected(t.ct_equip)) | (t.t_buy != expected(t.t_equip))]
    return {"rounds": int(len(bad)), "states": int(bad.states.sum()), "share_of_states": float(bad.states.sum() / t.states.sum()), "recordings": int(bad.demo_id.nunique())}


def late_plant_counts(t: pd.DataFrame) -> dict:
    """Released states after a plant that was completed when the round time had already run out."""
    late = t[(t.win_reason == "time_ran_out") & (t.planted_states > 0)]
    assert ((late.plant_tick - late.fe_tick) / TICK >= CLOCK_LIMIT - 0.01).all()
    return {"rounds": int(len(late)), "states": int(late.planted_states.sum())}


def counts(t: pd.DataFrame, dup: dict) -> dict:
    """Everything in the result file that the flag table and the released files determine."""
    groups = {name: group(t, name) for name in GROUPS}
    any_flag = t.assign(any_flag=t[FLAGS].any(axis=1))
    exceptions = t[t.starts_after_freeze_end & ~t.equipment_missing].sort_values(RK)
    out = {
        "totals": {name: {"rounds": int(len(g)), "states": int(g.states.sum()), "recordings": int(g.demo_id.nunique()), "matches": int(g.match_id.nunique()),
                          "first_rounds": int((g.round_num == 1).sum())} for name, g in groups.items()},
        "flags": {flag: {name: flag_counts(g, flag) for name, g in groups.items()} for flag in FLAGS},
        "at_least_one_flag": {name: flag_counts(group(any_flag, name), "any_flag") for name in GROUPS},
        "plant_site": {name: {**plant_site_counts(g), "by_map": {m: plant_site_counts(h) for m, h in g.groupby("map_name", sort=False)}} for name, g in groups.items()},
        "plant_flag_missing_split": {name: plant_flag_split(g) for name, g in groups.items()},
        "plant_flag_by_ending": {name: plant_flag_by_ending(g) for name, g in groups.items()},
        "late_start_and_equipment_record": {
            **{name: late_start_counts(g) for name, g in groups.items()},
            "late_starts_with_equipment_record": exceptions[["split", "partition"] + RK + ["states", "knife_round",
                                                                                           "clock_starts_too_early"]].to_dict("records")},
        "duplicates": dup,
        "pistol_flag": {name: pistol_counts(g) for name, g in groups.items()},
        "equipment_value_too_high": {name: high_equipment_counts(g) for name, g in groups.items()},
        "equipment_value_too_high_in_other_rounds": high_equipment_in_other_rounds(t),
        "buy_class_disagrees": {name: buy_class_counts(g) for name, g in groups.items()},
        "plant_completed_after_time_ran_out": {name: late_plant_counts(g) for name, g in groups.items()},
    }
    released = json.loads((C.P.RESULTS / "posthoc_plant_flag.json").read_text())
    for split in SPLITS:                                        # the version 1.1 check used the same rule
        ref, now = released[split]["by_round"], out["plant_flag_missing_split"][split]
        for a, b in (("round_1", "first_rounds"), ("later_rounds", "later_rounds")):
            assert (ref[a]["bomb_ended_rounds"], ref[a]["flag_never_on_rounds"]) == (now[b]["bomb_ended_rounds"], now[b]["plant_flag_missing"]), (split, a)
    return out


# ---------------------------------------------------------------- output

def write_flags(t: pd.DataFrame) -> None:
    tab = pa.Table.from_pandas(t[SCHEMA.names], schema=SCHEMA, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(tab, C.FLAGS, compression="zstd", compression_level=19, use_dictionary=["split", "map_name", "plant_site"])


def check(t: pd.DataFrame, dup: dict, info: dict | None) -> None:
    """Compares a rebuilt table with the released flag file and result file. Stops at the first difference."""
    have = pq.read_table(C.FLAGS)
    assert have.schema.equals(SCHEMA), "columns and types"
    have = have.to_pandas()
    columns = SCHEMA.names if info is not None else RELEASED
    for c in columns:
        assert (have[c].to_numpy() == t[c].to_numpy()).all(), f"{c} differs from the released file"
    print("identical to the released file:", ", ".join(columns))
    if info is None:
        corpus = t.split == "corpus"
        late = t.starts_after_freeze_end.where(corpus, t.fe_tick == 2 * TICK).astype(bool)
        assert (have.starts_after_freeze_end[corpus] == late[corpus]).all() and have.starts_after_freeze_end[late].all(), \
            "starts_after_freeze_end differs from the released files"
        print("starts_after_freeze_end: identical in the corpus, and in the", int(late[~corpus].sum()), "holdout rounds with fe_tick 128.",
              int((have.starts_after_freeze_end & ~late).sum()), "more holdout rounds are marked from the position files")
        planted, site = t.planted_states > 0, have.plant_site
        assert (planted | (site == "")).all(), "plant_site is given for a round without a planted state"
        assert (have.plant_site_checked == ((site != "") & (t.stored_site != ""))).all(), "plant_site_checked disagrees with plant_site"
        assert (have.wrong_plant_site == (have.plant_site_checked & (site != t.stored_site))).all(), "wrong_plant_site disagrees with plant_site"
        print("plant_site_checked and wrong_plant_site: consistent with plant_site and the released site")
        assert have.knife_round[(t.ct_equip == FIVE_VESTS) & (t.t_equip == FIVE_VESTS)].all(), "knife_round misses a round with 3,250 on both sides"
        t = t.assign(**{c: have[c] for c in SCHEMA.names if c not in RELEASED})
    result = json.loads((C.RESULTS / "quality_flags.json").read_text(encoding="utf-8"))
    listed = pd.DataFrame(result["position_files"]["clock_starts_too_early"]["list"])
    assert sorted(zip(listed.demo_id, listed.round_num)) == sorted(t.loc[t.clock_starts_too_early, RK].itertuples(index=False, name=None)), \
        "clock_starts_too_early differs from the list in the result file"
    rebuilt = json.loads(json.dumps(counts(t, dup)))
    for k, v in rebuilt.items():
        assert result[k] == v, f"{k} differs from the released result file"
    if info is not None:
        assert result["position_files"] == json.loads(json.dumps(info)), "position_files differs from the released result file"
    print("the counts are identical to results/v1_2/quality_flags.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, help="folder with the position files")
    ap.add_argument("--workers", type=int, default=3, help="maps read at the same time")
    ap.add_argument("--check", action="store_true", help="compare with the released files and write nothing")
    args = ap.parse_args()
    if not args.check and args.positions is None:
        ap.error("the flag file needs the position files (--positions). Use --check to verify it from the released files")

    t = released_table()
    dup = duplicates(t)
    info = None
    if args.positions is not None:
        t, info = position_columns(t, args.positions, args.workers)
    if args.check:
        check(t, dup, info)
        return
    write_flags(t)
    note = "Post hoc: added in version 1.2 after the holdout results were known. Not part of PROTOCOL_v1.1.md. Rules in benchmark/v1_2/build_quality_flags.py."
    out = C.write("quality_flags", {"note": note, **counts(t, dup), "position_files": info})
    print("written", C.FLAGS.name, len(t), "rounds, and", out.name)


if __name__ == "__main__":
    main()
