"""The selected gap without the last 10 s of each round, without rounds marked for a data fault, and with equal round weights.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md and has no correction for multiple comparisons. No model is refitted. The archived
predictions are scored again on fewer states, so a fault that also occurs in the training rounds
still acts through the fitted models.

For the test period and the holdout, each check gives the gap at 20% and 100% of the training
matches, the change between them, and the states, rounds, recordings and matches that it removes:

  last_10s                             the states less than 10 s before the last exported frame of
                                       their round. This is the rule of version 1.0
                                       (benchmark/secondary.py), and the kept states per map are
                                       checked against its results. Version 1.1 counted the 10 s back
                                       from the last kept state instead, which removes more.
  equipment_stored_as_zero             rounds in which the equipment of both sides is stored as 0,
                                       which means missing
  equipment_stored_as_zero_or_missing  these rounds and the rounds without an economy record
  wrong_plant_site                     rounds in which the released plant site is the other bombsite
  duplicate_copy                       rounds that repeat a round of another or the same recording
  knife_round                          knife rounds
  extra_entity                         rounds in which something other than a player is counted as one
  starts_after_freeze_end              rounds whose recording begins after the freeze time. Four marked
                                       corpus rounds and three marked holdout rounds are exceptions
                                       (see build_quality_flags.py). The four are in training matches,
                                       so none of them is in the test period.
  six_faults                           rounds with any of six faults: equipment stored as 0, wrong plant
                                       site, duplicate copy, knife round, extra entity, late start
  six_faults_except_late_starts        the same without the late starts, so five faults
  any_flag                             rounds with any of the ten flags of the flag file, which are the
                                       six faults, no economy record, a missing plant flag, a clock that
                                       starts too early and an equipment value that is too high (this
                                       last flag marks every round of the recordings concerned)

The flags come from evidence/quality_flags.parquet. benchmark/v1_2/build_quality_flags.py describes the
rules and their limits. Several of the rules find only a part of the affected rounds.

The two checks of six faults do not remove every marked round. Unless a round also has one of the six,
they keep the rounds with one of the other four flags. The rounds with a missing plant flag have their
own check in benchmark/v1_1/posthoc_plant_flag.py. any_flag removes all marked rounds. It is still not
complete, because the wrong pistol flags and buy classes that results/v1_2/quality_flags.json counts
have no flag.

Without duplicate copies the interval of the holdout change has its lower end at +0.001. This end
reaches zero, and its sign depends on the bootstrap draw. duplicate_copy_change_by_draw repeats the
match bootstrap with 20 other seeds: the lower end lies between -0.003 and +0.009 and is above zero in
14 of the 20 draws. The check is therefore not evidence that the gap changes.

None of the 34,149 holdout rounds whose plant site could be checked has a wrong one, so that check
leaves the holdout as it is. The site could not be checked in 3 further holdout rounds with a planted
state and in 7 of the 19,986 such rounds of the test period. That check keeps them.

The end of a round and the site of its plant are not known at the time of an earlier state, so these
are sensitivity checks and not benchmark rules.

round_weighted gives every round the same weight, so that long rounds do not count for more. Its
field `states` holds the sum of the weights, which is the number of rounds. The test-period row is
checked against version 1.1, which printed it. The holdout row is new.

bomb_phase repeats the pre-plant and post-plant gaps at 100% and their contrasts without the planted
states that carry the wrong site. The site columns are 0 before the plant, so the pre-plant states of
these rounds stay. The gaps with all states are checked against version 1.1 on the test period.

last_10s_after_the_decision counts the kept states that fall after the decision of the round and how
many of them the 10 s rule removes. That needs the tick of the decision. The stored timestamps of the
test period (evidence/stored_round_timestamps.parquet) hold the freeze end and the plant but not the
decision, so the count covers the 48 recordings parsed again from raw files. Only one of them is from
the test period, so its count (test_period) says nothing about the period as a whole. For the periods
themselves, last_10s_by_ending gives the states removed by how the round ended.

Run:   python benchmark/v1_2/exclusions.py   ->  results/v1_2/exclusions.json
Needs: the version 1.1 fits, the packed set-model predictions, runs/v1_full, the state tables of both
       periods (locations in common.py), data/, data_holdout/ and evidence/.
Time:  one to three minutes, depending on what else the machine does. Under 2 GB of memory.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import breakdowns as B
import common as C
from build_quality_flags import FLAGS
from common import A, S

TICK, LAST_S = 64, 10
OTHER_DRAWS = 20
SITUATIONS = [B.PRE, B.POST, B.POST_TWO]
SIX_FAULTS = ["equipment_stored_as_zero", "wrong_plant_site", "duplicate_copy", "knife_round", "extra_entity", "starts_after_freeze_end"]
FAULT_CHECKS = {
    "equipment_stored_as_zero": ["equipment_stored_as_zero"],
    "equipment_stored_as_zero_or_missing": ["equipment_stored_as_zero", "equipment_missing"],
    **{fault: [fault] for fault in SIX_FAULTS[1:]},
    "six_faults": SIX_FAULTS,
    "six_faults_except_late_starts": SIX_FAULTS[:-1],
    "any_flag": FLAGS,
}
ROUNDS = {"test": C.P.ROOT / "data" / "rounds.parquet", "holdout": C.P.ROOT / "data_holdout" / "rounds.parquet"}
V10_LAST_10S = {"test": ("secondary/tail_trim_sensitivity.json", "rows"), "holdout": ("holdout/holdout_results.json", "holdout_tail_trim")}


def state_table(split: str, m: str) -> pd.DataFrame:
    """The keys of the scored states with the flags and the ending of their round, in the row order of the predictions."""
    keys = A.D.keys(split, m)[S.KEY]
    flags = pd.read_parquet(C.FLAGS)
    assert set(flags.select_dtypes("bool")) == {*FLAGS, "plant_site_checked"}, "every flag of the file is used"
    flags = flags[(flags.split == ("holdout" if split == "holdout" else "corpus")) & (flags.map_name == m)]
    rounds = pd.read_parquet(ROUNDS[split], columns=C.RK + ["last_exported_tick", "win_reason"])
    df = keys.merge(flags[C.RK + ["states", *FLAGS]], on=C.RK, how="left", validate="many_to_one").merge(rounds, on=C.RK, how="left", validate="many_to_one")
    assert (df[S.KEY].to_numpy() == keys.to_numpy()).all() and df.notna().all(axis=None), (split, m)
    assert (df.groupby(C.RK).tick.transform("size") == df.states).all(), (split, m)
    return df


def before_last_10s(df: pd.DataFrame) -> np.ndarray:
    return (df.tick <= df.last_exported_tick - LAST_S * TICK).to_numpy()


def removed_units(tables: dict, keep: dict) -> dict:
    """Recordings and matches that lose all of their states."""
    df = pd.concat([t[["demo_id", "match_id"]].assign(keep=keep[m]) for m, t in tables.items()])
    return {f"removed_{name}": int((~df.groupby(key).keep.max()).sum()) for name, key in (("recordings", "demo_id"), ("matches", "match_id"))}


def exclusion(split: str, tables: dict, keep: dict) -> dict:
    return {**C.weighted_selected(split, lambda m: keep[m].astype(np.float64)), **removed_units(tables, keep)}


def lower_end_by_draw(split: str, keep: dict) -> dict:
    """The lower end of the change when the match bootstrap is drawn again with other seeds."""
    spec, released, lower = C.selected_specs(split)[2:], S.BOOT_SEED, []
    for seed in range(OTHER_DRAWS):
        S.BOOT_SEED = seed
        lower.append(A.run(split, spec, list(keep), weights={"change": lambda m: keep[m].astype(np.float64)})["change"]["lo"])
    S.BOOT_SEED = released
    return {"draws": OTHER_DRAWS, "lowest_lower_end": min(lower), "highest_lower_end": max(lower),
            "draws_with_lower_end_above_zero": sum(x > 0 for x in lower)}


def round_weighted(split: str, tables: dict) -> dict:
    rows = C.weighted_selected(split, lambda m: 1.0 / tables[m].states.to_numpy())
    return {k: rows[k] for k in ("s0.2", "s1", "change")}


def by_ending(tables: dict, keep: dict) -> dict:
    df = pd.concat([t[["win_reason"]].assign(removed=~keep[m]) for m, t in tables.items()])
    return {reason: {"states": len(g), "removed_states": int(g.removed.sum())} for reason, g in df.groupby("win_reason")}


def bomb_phase(split: str, tables: dict) -> dict:
    """The bomb-phase gaps at 100% with all states, and without the planted states of the rounds with a wrong plant site."""
    masks, removed_states = {}, 0
    for m, t in tables.items():
        slices = A.slices(B.state_columns(split, m))
        wrong = slices[B.POST] & t.wrong_plant_site.to_numpy()
        masks[m] = {("all_states", s): slices[s] for s in SITUATIONS} | {("without_wrong_site", s): slices[s] & ~wrong for s in SITUATIONS}
        removed_states += int(wrong.sum())
    names = [(keep, s) for keep in ("all_states", "without_wrong_site") for s in SITUATIONS]
    specs = [(n, lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel")) for n in names]
    weights = {n: (lambda m, n=n: masks[m][n].astype(np.float64)) for n in names}
    rows, draws, seeds = A.run(split, specs, list(tables), weights=weights, return_draws=True)

    def minus(a, b):
        i, j = names.index(a), names.index(b)
        return S.combine((rows[a]["point"] - rows[b]["point"]) / 1e3, draws[:, i] - draws[:, j], seeds[i] - seeds[j])

    out = {keep: {"gaps": {s: rows[keep, s] for s in SITUATIONS},
                  "contrasts": {label: minus((keep, a), (keep, b)) for label, (a, b) in B.CONTRASTS.items()}}
           for keep in ("all_states", "without_wrong_site")}
    return {**out, "removed_states": removed_states}


def after_the_decision() -> dict:
    """Kept states after the decision in the rounds parsed again from raw files, and how many the 10 s rule removes."""
    evidence = C.P.ROOT / "evidence"
    decided = pd.read_parquet(evidence / "canary_rounds.parquet", columns=C.RK + ["match_id", "resolution_tick"])
    df = pd.read_parquet(evidence / "canary_v01_states.parquet").merge(decided, on=C.RK, validate="many_to_one")
    df = df[df.kept_in_v1].merge(pd.read_parquet(ROUNDS["test"], columns=C.RK + ["last_exported_tick", "win_reason"]), on=C.RK, validate="many_to_one")
    df = df.merge(pd.read_parquet(C.P.ROOT / "data" / "splits.parquet"), on=["map_name", "match_id"], validate="many_to_one")
    removed, late, test = ~before_last_10s(df), df.tick >= df.resolution_tick, df.partition == "test"
    audit = json.loads((C.P.ROOT / "results" / "eligibility_audit.json").read_text())["canary_reference"]
    assert len(df) == audit["v1_kept_states"] and late.sum() == audit["v1_kept_states_after_resolution"]

    def count(mask):
        return {"states": int(mask.sum()), "removed_states": int((mask & removed).sum())}

    return {"recordings": audit["recordings"], "rounds": audit["rounds"], "kept_states": count(df.kept_in_v1), "after_the_decision": count(late),
            "after_a_defusal": count(late & (df.win_reason == "bomb_defused")),
            "test_period": {"recordings": int(df[test].demo_id.nunique()), "kept_states": count(test), "after_the_decision": count(late & test)}}


def check_last_10s(split: str, keep: dict):
    """The kept states per map must be those of version 1.0, which used the same rule on the same states."""
    file, key = V10_LAST_10S[split]
    rows = json.loads((C.P.ROOT / "results" / file).read_text())[key]
    v10 = {r["map"]: r["n_states"] for r in rows if r["map"] in keep and "n_states" in r}
    assert v10 == {m: int(k.sum()) for m, k in keep.items()}, split


def check_against_v11(rows: dict, reported: dict):
    """Records that version 1.1 also computed must be the same."""
    for name, new in rows.items():
        for f, value in reported[name].items():
            if f not in ("share_of_states", "share_of_advantage"):
                assert np.allclose(new[f], value, rtol=0, atol=1e-9), (name, f)


def analyse(split: str) -> dict:
    out = {"reported": C.assert_baseline(split)}
    tables = {m: state_table(split, m) for m in C.SPLIT_MAPS[split]}
    keep = {"last_10s": {m: before_last_10s(t) for m, t in tables.items()}}
    check_last_10s(split, keep["last_10s"])
    for name, faults in FAULT_CHECKS.items():
        keep[name] = {m: ~t[faults].any(axis=1).to_numpy() for m, t in tables.items()}
    out["exclusions"] = {name: exclusion(split, tables, k) for name, k in keep.items()}
    if split == "holdout":
        out["duplicate_copy_change_by_draw"] = lower_end_by_draw(split, keep["duplicate_copy"])
    out["round_weighted"] = round_weighted(split, tables)
    out["last_10s_by_ending"] = by_ending(tables, keep["last_10s"])
    out["bomb_phase"] = bomb_phase(split, tables)
    A._memo.clear()
    return out


def main():
    out = {"note": "Post hoc, added in version 1.2 after the holdout results were known. Not part of PROTOCOL_v1.1.md. Gaps, changes, contrasts and their "
                   "intervals are log loss x 1e-3, and a negative gap favours the set model. s0.2 and s1 are the gaps at 20% and 100% of the training "
                   "matches, and change is the second minus the first. In an interval record, states is the sum of the state weights and matches the "
                   "number of matches resampled. removed_rounds, removed_recordings and removed_matches count those that lose all of their states. "
                   "six_faults removes the rounds with equipment stored as zero, a wrong plant site, a duplicate copy, a knife round, an extra entity or "
                   "a late start. any_flag removes the rounds with any flag of evidence/quality_flags.parquet, which adds a missing economy record, a "
                   "missing plant flag, a clock that starts too early and an equipment value that is too high. In the holdout, the lower end of the "
                   "change without duplicate copies reaches zero, and its sign depends on the bootstrap draw (duplicate_copy_change_by_draw).",
           **{split: analyse(split) for split in ("test", "holdout")},
           "last_10s_after_the_decision": after_the_decision()}
    v11 = C.reported("test")
    check_against_v11(out["test"]["round_weighted"], v11["sensitivity"]["round_weighted"])
    check_against_v11(out["test"]["bomb_phase"]["all_states"]["gaps"], v11["breakdown"])
    check_against_v11(out["test"]["bomb_phase"]["all_states"]["contrasts"], v11["breakdown_contrasts"])
    print("written", C.write("exclusions", out))


if __name__ == "__main__":
    main()
