"""Single facts about the data that the paper, the dataset card or a README states: results/v1_2/data_facts.json.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md. No model is scored and no reported result changes. The script writes counts and
times that the text of version 1.1 gave without a result file, or did not give at all.

Every value comes from released files only. Blocks of the result file:

  checked_recordings       The 48 recordings that were parsed again from raw events (evidence/canary_rounds.parquet).
                           How many of their rounds were checked, and what the unchecked rounds are.
  export_end_after_decision
                           Seconds from the decision of a checked round to its last exported tick (last_exported_tick in
                           data/rounds.parquet minus resolution_tick). The last exported tick is the last sampled state
                           of the unscreened export.
  explosions               Seconds from the plant to the explosion in the checked rounds, and the states of checked
                           rounds that were still live but were removed by the eligibility rules. time_since_plant of
                           a removed state follows from the kept states of its round, which share the plant time.
  export_end_after_stored_plant
                           Corpus rounds that ended by explosion and have a stored plant tick: how many have a last
                           exported tick less than 41 s after the plant, the time at which the bomb explodes.
  time_since_plant         The released column minus the time since the plant tick, for every corpus state with
                           planted = 1 and a plant tick. Once against the stored timestamps
                           (evidence/stored_round_timestamps.parquet) and once against the raw recordings.
  partition_roles          Matches whose maps are in different partitions (data/splits.parquet).
  refit_agreement          The version 1.0 comparisons, scored with the version 1.1 refits of the version 1.0 aggregate
                           models, minus the values that version 1.0 published (x 10^-3 log loss). The loss formula and
                           the set-model predictions are the same, so the difference comes from the refits.
  plant_records            Counts from evidence/plant_records.parquet: rounds with a recorded plant, rounds with a plant but
                           no plant time, why 635 corpus rounds and 180 holdout rounds that ended by explosion or defusal have no
                           planted state, and rounds whose recording stops before the decision. The rule for the last is
                           in benchmark/v1_2/export_plant_records.py. That script needs files that are not released, this
                           one needs its output only. The records are compared with the released states, the stored
                           timestamps and the raw recordings.

Two related facts are elsewhere. The share of rounds with a wrong pistol flag is in results/v1_2/quality_flags.json
(pistol_flag), and the level and coverage of the matches are in results/v1_2/composition.json.

"First round" is the round with round_num 1. Percentiles are linear interpolations. Shares are fractions of 1.

Run:   python benchmark/v1_2/data_facts.py   ->  results/v1_2/data_facts.json
Needs: the state tables of both periods, data/, data_holdout/, evidence/, results/v1_1/, results/evaluation/results.json and
       results/holdout/holdout_results.json.
Time:  under a minute, under 2 GB of memory.
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

import common as C

TICK, RK = 64, C.RK
EVIDENCE, DATA = C.P.ROOT / "evidence", C.P.ROOT / "data"
BOMB_END = ["bomb_exploded", "bomb_defused"]
EXPLODES = 41                                                   # seconds from the plant to the explosion
GROUPS = ["corpus", "train", "validation", "test", "holdout"]
PUBLISHED = {"selected pair": "validation_selected_tracks", "deepsets-xgboost": "deepsets_minus_xgboost", "deepsets-mlp": "deepsets_minus_mlp",
             "settransformer-xgboost": "settransformer_minus_xgboost", "settransformer-mlp": "settransformer_minus_mlp"}


def spread(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    p5, p95 = np.percentile(x, [5, 95])
    return {"n": len(x), "mean": x.mean(), "median": np.median(x), "p5": p5, "p95": p95, "min": x.min(), "max": x.max()}


def load() -> dict:
    d = {name: pd.read_parquet(EVIDENCE / f"{name}.parquet") for name in
         ("canary_rounds", "canary_v01_states", "stored_round_timestamps", "quality_flags", "plant_records")}
    d["rounds"] = pd.read_parquet(DATA / "rounds.parquet")
    d["all_rounds"] = pd.concat([d["rounds"], pd.read_parquet(C.P.ROOT / "data_holdout" / "rounds.parquet")], ignore_index=True)
    d["splits"] = pd.read_parquet(DATA / "splits.parquet")
    planted, has_flag = [], []
    for split, folder in (("corpus", C.P.STATES), ("holdout", C.P.HOLDOUT_STATES)):
        for m in C.MAPS if split == "corpus" else C.HOLDOUT_MAPS:
            s = pd.read_parquet(folder / f"{m}.parquet", columns=RK + ["tick", "planted", "time_since_plant"])
            s = s[s.planted == 1]
            has_flag.append(s[RK].drop_duplicates())
            if split == "corpus":
                planted.append(s)
    d["planted_states"], d["rounds_with_flag"] = pd.concat(planted, ignore_index=True), pd.concat(has_flag, ignore_index=True)
    return d


# ---------------------------------------------------------------- the rounds parsed again from raw recordings

def checked_recordings(d: dict) -> dict:
    c, r = d["canary_rounds"], d["rounds"]
    r = r[r.demo_id.isin(c.demo_id)].merge(c[RK].assign(checked=True), on=RK, how="left", validate="one_to_one")
    r = r.merge(d["quality_flags"][RK + ["equipment_missing", "starts_after_freeze_end"]], on=RK, how="left", validate="one_to_one")
    assert r.equipment_missing.notna().all()
    open_ = r.checked.isna()
    late, bare = r.starts_after_freeze_end.astype(bool), r.equipment_missing.astype(bool)
    assert (~open_).sum() == len(c)
    return {"recordings": r.demo_id.nunique(), "rounds": len(r), "checked": len(c), "unchecked": open_.sum(),
            "unchecked_first_rounds": (open_ & (r.round_num == 1)).sum(),
            "unchecked_starts_after_freeze_end": (open_ & late).sum(), "unchecked_equipment_missing": (open_ & bare).sum(),
            "unchecked_either": (open_ & (late | bare)).sum(), "unchecked_either_and_first_round": (open_ & (late | bare) & (r.round_num == 1)).sum(),
            "checked_starts_after_freeze_end": (~open_ & late).sum(), "checked_equipment_missing": (~open_ & bare).sum()}


def with_export_end(d: dict) -> pd.DataFrame:
    r = d["rounds"]
    c = d["canary_rounds"].merge(r[RK + ["last_exported_tick"]], on=RK, how="left", validate="one_to_one")
    c = c.merge(d["plant_records"].drop(columns="split"), on=RK, how="left", validate="one_to_one")
    assert c.last_exported_tick.notna().all() and c.recording_cut_short.notna().all()
    c["last_round"] = c.round_num == c.demo_id.map(r.groupby("demo_id").round_num.max())
    c["after_decision_s"] = (c.last_exported_tick - c.resolution_tick) / TICK
    return c


def export_end_after_decision(c: pd.DataFrame) -> dict:
    def part(q: pd.DataFrame) -> dict:
        return {**spread(q.after_decision_s), "below_zero": (q.after_decision_s < 0).sum()}
    long = c[c.after_decision_s > 10]
    return {"unit": "seconds, last_exported_tick minus resolution_tick", "all_checked_rounds": part(c),
            "last_round_of_the_recording": part(c[c.last_round]), "other_rounds": part(c[~c.last_round]),
            "other_rounds_not_cut_short": part(c[~c.last_round & ~c.recording_cut_short]),
            "more_than_10_s_after_the_decision": {"rounds": len(long), "by_round_num": {str(k): v for k, v in sorted(long.round_num.value_counts().items())}}}


def explosions(d: dict) -> dict:
    c = d["canary_rounds"]
    e = c[c.win_reason == "bomb_exploded"]
    assert e.explode_tick.notna().all() and (e.explode_tick == e.resolution_tick).all() and c.explode_tick.notna().sum() == len(e)
    s = d["canary_v01_states"].drop(columns="map_name").merge(c, on=RK, how="left", validate="many_to_one")
    live = s[(s.tick >= s.freeze_end_tick) & (s.tick < s.resolution_tick)]
    since = (live.tick - live.plant_tick).astype(np.float64) / TICK
    # The released column time_since_plant for every live state: the tick of its zero, in ticks, follows from any kept state with the flag.
    p = d["planted_states"]
    zero = (p.tick - p.time_since_plant.astype(np.float64) * TICK).groupby([p.demo_id, p.round_num]).first().rename("zero")
    column = ((live.tick - live.join(zero, on=RK).zero) / TICK).round(4)
    gone, kept_late = live[~live.kept_in_v1], live.kept_in_v1 & (since >= 40)
    left = (gone.resolution_tick - gone.tick) / TICK
    assert column[gone.index].notna().all() and (live.kept_in_v1 == ~(column >= 40)).all(), "the 40 s rule alone decides which live states are kept"
    return {"exploded_rounds": len(e), "plant_to_explosion_s": spread((e.explode_tick - e.plant_tick).astype(np.float64) / TICK),
            "live_states": len(live), "live_states_kept": live.kept_in_v1.sum(),
            "live_states_removed": {
                "states": len(gone), "rounds": gone[RK].drop_duplicates().shape[0], "in_exploded_rounds": (gone.win_reason == "bomb_exploded").sum(),
                "with_plant_flag_in_the_export": (gone.v01_planted == 1).sum(), "seconds_after_plant": spread(since[gone.index]),
                "time_since_plant_s": spread(column[gone.index]), "seconds_before_explosion": spread(left)},
            "live_states_kept_at_least_40_s_after_plant": kept_late.sum(), "time_since_plant_s_of_these_kept_states": spread(column[kept_late]),
            "note": "The eligibility rule removes a state once time_since_plant is 40 s or more. This column runs about 0.6 s behind the plant tick, "
                    "so live states at least 40 s after the tick can be kept. All removed live states have the plant flag and a time_since_plant of 40 s "
                    "or more, and they lie in exploded rounds. No live state with a time_since_plant of 40 s or more is kept."}


# ---------------------------------------------------------------- stored timestamps

def export_end_after_stored_plant(d: dict) -> dict:
    t = d["stored_round_timestamps"][RK + ["stored_plant_tick"]].dropna()
    r = d["rounds"][d["rounds"].win_reason == "bomb_exploded"].merge(t, on=RK, validate="one_to_one")
    r["last_round"] = r.round_num == r.demo_id.map(d["rounds"].groupby("demo_id").round_num.max())
    r = r.merge(d["plant_records"][RK + ["recording_cut_short"]], on=RK, how="left", validate="one_to_one")
    after = (r.last_exported_tick - r.stored_plant_tick).astype(np.float64) / TICK
    short = after < EXPLODES
    cut = r.recording_cut_short.fillna(False).astype(bool)
    return {"exploded_rounds_with_stored_plant_tick": len(r), "export_ends_before_the_explosion": short.sum(), "share": short.mean(),
            "of_which_recording_cut_short": (short & cut).sum(), "of_which_last_round_of_the_recording": (short & r.last_round & ~cut).sum(),
            "of_which_neither": (short & ~r.last_round & ~cut).sum(), "seconds_after_plant": spread(after)}


def time_since_plant(d: dict) -> dict:
    s = d["planted_states"]

    def against(ticks: pd.DataFrame) -> dict:
        q = s.merge(ticks.dropna().set_axis(RK + ["plant_tick"], axis=1), on=RK, validate="many_to_one")
        error = q.time_since_plant.astype(np.float64) - (q.tick - q.plant_tick.astype(np.int64)) / TICK
        return {"rounds": q[RK].drop_duplicates().shape[0], "states": len(q), "error_s": spread(error), "share_too_low": (error < 0).mean(),
                "share_within_1_s": (error.abs() <= 1).mean()}
    return {"unit": "seconds, time_since_plant minus (tick - plant tick) / 64, corpus states with planted = 1",
            "against_stored_timestamps": against(d["stored_round_timestamps"][RK + ["stored_plant_tick"]]),
            "against_raw_recordings": against(d["canary_rounds"][RK + ["plant_tick"]])}


# ---------------------------------------------------------------- partitions and refits

def partition_roles(d: dict) -> dict:
    s = d["splits"]
    has = pd.crosstab(s.match_id, s.partition) > 0
    return {"matches": len(has), "matches_with_different_roles_on_different_maps": (has.sum(axis=1) > 1).sum(),
            **{f"{a}_and_{b}": (has[a] & has[b]).sum() for a, b in combinations(["train", "validation", "test"], 2)},
            "all_three": has.all(axis=1).sum()}


def refit_agreement() -> dict:
    def published(contrasts: list, name: str) -> dict:
        rows = [r for r in contrasts if r["map"].startswith("pooled_") and r["comparison"] == name]
        out = {f"s{r['scale']:g}" if r["estimand"] == "gap" else "change": r["point"] * 1e3 for r in rows}
        assert len(rows) == 4 and set(out) == {"s0.2", "s0.5", "s1", "change"}
        return out

    def compare(old: dict, new: dict) -> dict:
        return {k: {"published_v1.0": old[k], "refit_v1.1": new[k]["point"], "difference": new[k]["point"] - old[k]} for k in ("s0.2", "s0.5", "s1", "change")}

    test, hold = C.reported("test"), C.reported("holdout")
    v10 = json.loads((C.P.ROOT / "results" / "evaluation" / "results.json").read_text())["contrasts"]
    v10_hold = json.loads((C.P.ROOT / "results" / "holdout" / "holdout_results.json").read_text())["holdout_contrasts"]
    rows = {k: compare(published(v10, name), test["v10_refit_selected"] if k == "selected pair" else test["fixed_v10_refit"][k]) for k, name in PUBLISHED.items()}

    def largest(names: list, keys: tuple) -> float:
        return max(abs(rows[n][k]["difference"]) for n in names for k in keys)
    scales = ("s0.2", "s0.5", "s1")
    families = {"selected_pair": ["selected pair"], "pairs_against_mlp": [k for k in rows if k.endswith("-mlp")],
                "pairs_against_xgboost": [k for k in rows if k.endswith("-xgboost")]}
    return {"unit": "x 10^-3 log loss, set model minus aggregate model, pooled over maps", "test": rows,
            "test_largest_absolute_difference": {f: {"single_scale": largest(n, scales), "change": largest(n, ("change",))} for f, n in families.items()},
            "holdout": {"selected pair": compare(published(v10_hold, PUBLISHED["selected pair"]), hold["v10_refit_selected"])}}


# ---------------------------------------------------------------- round records of the plant

def plant_records(d: dict, checked: pd.DataFrame) -> dict:
    p, f = d["plant_records"], d["quality_flags"]
    t = f[["split", "map_name", "match_id"] + RK + ["states", "equipment_missing", "starts_after_freeze_end", "plant_flag_missing"]]
    t = t.merge(p, on=["split"] + RK, how="outer", validate="one_to_one", indicator=True)
    assert (t._merge == "both").all(), "one record for every released round"
    t = t.merge(d["all_rounds"][RK + ["win_reason"]], on=RK, how="left", validate="one_to_one")
    t = t.merge(d["rounds_with_flag"].assign(flag=True), on=RK, how="left", validate="one_to_one")
    t["flag"] = t.flag.notna()
    t = t.merge(d["splits"], on=["map_name", "match_id"], how="left", validate="many_to_one")
    first, bomb, no_time, cut = t.round_num == 1, t.win_reason.isin(BOMB_END), t.plant_time_missing, t.recording_cut_short

    # Agreement with the other released files.
    assert (t.plant_flag_missing == (bomb & ~t.flag)).all()
    assert not (t.flag & (~t.plant_recorded | no_time | t.export_ends_before_plant)).any(), "a round with the flag has a plant, its time and a state after it"
    stored = d["stored_round_timestamps"].merge(t[RK + ["plant_recorded", "plant_time_missing"]], on=RK, validate="one_to_one")
    has_tick = stored.stored_plant_tick.notna()
    agree = (stored.plant_recorded == has_tick) & (stored.plant_time_missing == (has_tick & stored.stored_plant_time_s.isna()))
    no_freeze_end, early = stored.stored_freeze_end_tick.isna(), stored.stored_plant_tick < stored.stored_freeze_end_tick
    assert (stored.plant_time_missing == (has_tick & (no_freeze_end | early.fillna(False)))).all(), "the only two reasons for a missing plant time"
    raw = checked.plant_tick.notna()
    paused = checked.pause_ticks_before_resolution > 0

    groups = {g: t.split == g if g in ("corpus", "holdout") else t.partition == g for g in GROUPS}

    def three(g, mask, **more) -> dict:
        """Rounds in all, first and later rounds."""
        k = g & mask
        return {"rounds": k.sum(), "first_rounds": (k & first).sum(), "later_rounds": (k & ~first).sum(), **{n: (k & v).sum() for n, v in more.items()}}

    def by_ending(k) -> dict:
        return {str(n): int(v) for n, v in sorted(t.win_reason[k].value_counts().items())}

    def overlap(k) -> dict:
        """How many of the rounds, and of the first rounds, have no equipment record or start late."""
        bare, late = t.equipment_missing, t.starts_after_freeze_end
        return {"equipment_missing": (k & bare).sum(), "starts_after_freeze_end": (k & late).sum(),
                "first_rounds_equipment_missing": (k & first & bare).sum(), "first_rounds_starts_after_freeze_end": (k & first & late).sum()}

    cause = {"plant_time_missing": no_time, "recording_cut_short": ~no_time & cut, "other": ~no_time & ~cut}
    out = {}
    for name, g in groups.items():
        lost = g & t.plant_flag_missing
        split = {k: three(lost, v) for k, v in cause.items()}
        split["plant_time_missing"].update(overlap(lost & no_time))
        split["recording_cut_short"].update(no_plant_in_the_record=(lost & cause["recording_cut_short"] & ~t.plant_recorded).sum(),
                                            export_ends_before_the_recorded_plant=(lost & cause["recording_cut_short"] & t.export_ends_before_plant).sum())
        split["other"].update(no_plant_in_the_record=(lost & cause["other"] & ~t.plant_recorded).sum(),
                              export_reaches_past_the_recorded_plant=(lost & cause["other"] & t.plant_recorded & ~t.export_ends_before_plant).sum())
        assert sum(v["rounds"] for v in split.values()) == lost.sum()
        assert not (lost & t.export_ends_before_plant & ~cut).any()
        out[name] = {
            "rounds": g.sum(), "first_rounds": (g & first).sum(),
            "plant_recorded": three(g, t.plant_recorded),
            "plant_time_missing": {**three(g, no_time, with_plant_flag=t.flag), **overlap(g & no_time),
                                   "with_equipment_record": {**three(g, no_time & ~t.equipment_missing), "by_ending": by_ending(g & no_time & ~t.equipment_missing)},
                                   "share_of_planted_rounds": (g & no_time).sum() / (g & t.plant_recorded).sum(),
                                   "share_of_planted_first_rounds": (g & no_time & first).sum() / (g & t.plant_recorded & first).sum(),
                                   "states": t.states[g & no_time].sum(), "by_ending": by_ending(g & no_time)},
            **{k: three(g, t[k], plant_recorded=t.plant_recorded, plant_time_missing=no_time, with_plant_flag=t.flag)
               for k in ("equipment_missing", "starts_after_freeze_end")},
            "export_ends_before_plant": {"rounds": (g & t.export_ends_before_plant).sum(), "by_ending": by_ending(g & t.export_ends_before_plant)},
            "bomb_ended_rounds_without_plant_flag": {**three(g, t.plant_flag_missing), "by_cause": split},
            "recording_cut_short": {**three(g, cut), "share_of_rounds": (g & cut).sum() / g.sum(), "recordings": t.demo_id[g & cut].nunique(),
                                    "states": t.states[g & cut].sum(), "share_of_states": t.states[g & cut].sum() / t.states[g].sum(),
                                    "by_ending": by_ending(g & cut)},
        }
    marked = checked[checked.recording_cut_short]
    return {
        "source": "evidence/plant_records.parquet, rules in benchmark/v1_2/export_plant_records.py",
        "agreement": {
            "with_stored_timestamps": {"rounds": len(stored), "rounds_with_stored_plant_tick": has_tick.sum(),
                                       "of_which_without_stored_plant_time": (has_tick & stored.stored_plant_time_s.isna()).sum(),
                                       "of_which_no_stored_end_of_freeze_time": (has_tick & no_freeze_end).sum(),
                                       "of_which_plant_event_before_the_end_of_freeze_time": early.sum(), "differences": (~agree).sum()},
            "with_raw_recordings": {
                "note": "evidence/canary_rounds.parquet holds plants before the decision only. A plant just after the decision is in the round record alone.",
                "rounds": len(checked), "rounds_with_raw_plant": raw.sum(), "raw_plant_not_in_the_record": (raw & ~checked.plant_recorded).sum(),
                "recorded_plant_without_raw_plant": (~raw & checked.plant_recorded).sum(),
                "recorded_plant_without_raw_plant_by_ending": {str(k): v for k, v in sorted(checked.win_reason[~raw & checked.plant_recorded].value_counts().items())}}},
        "recording_cut_short_against_raw_recordings": {
            "note": "pause_ticks_before_resolution in evidence/canary_rounds.parquet counts the ticks before the decision on which a timeout or pause flag is "
                    "set. The parser drops these ticks from the position files.",
            "checked_rounds": len(checked), "marked_as_cut_short": len(marked), "with_pause_ticks_before_the_decision": paused.sum(),
            "both": (paused & checked.recording_cut_short).sum(),
            "marked_rounds": [{"demo_id": r.demo_id, "round_num": r.round_num, "win_reason": r.win_reason, "pause_ticks_before_the_decision": r.pause_ticks_before_resolution,
                               "last_exported_tick_after_the_decision_s": r.after_decision_s} for r in marked.sort_values(RK).itertuples()]},
        **out,
    }


def main() -> None:
    d = load()
    checked = with_export_end(d)
    f = C.write("data_facts", {
        "note": "Post hoc: added in version 1.2 after the holdout results were known. Not part of PROTOCOL_v1.1.md. Definitions in benchmark/v1_2/data_facts.py.",
        "checked_recordings": checked_recordings(d),
        "export_end_after_decision": export_end_after_decision(checked),
        "explosions": explosions(d),
        "export_end_after_stored_plant": export_end_after_stored_plant(d),
        "time_since_plant": time_since_plant(d),
        "partition_roles": partition_roles(d),
        "refit_agreement": refit_agreement(),
        "plant_records": plant_records(d, checked),
    })
    print(f"wrote {f.relative_to(C.P.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
