"""Post hoc check of the plant flag, added on 21 December 2026 and refined on 22 December 2026, after the holdout
results were known.

This check is not part of PROTOCOL_v1.1.md and changes no reported estimate. It writes
results/v1_1/posthoc_plant_flag.json with three things:

1. The states that the stored-timestamp audit (results/eligibility_audit.json) counts as "plant flag late",
   split by whether the round has a stored plant time. The exporter needs that time to turn the flag on. Where it
   is known, the late states are single states just after the plant. Where it is missing, the flag never turns on,
   either because the stored freeze end is absent or because the stored plant tick precedes the stored freeze end.
2. The number of rounds, in the corpus and in the holdout, that ended by explosion or defusal without any
   state with planted = 1 (the limitation listed in DATASET_CARD.md), for first rounds and later rounds.
3. The selected gap with those rounds removed, on the test period and on the holdout, with the interval
   method of score_v11.py. The removal uses the round's ending, so it is a sensitivity check and not a
   benchmark rule. On the test period a second version also removes the rounds without a stored plant time that
   have states after the stored plant tick (the stored timestamps do not cover the holdout).

Run: python benchmark/v1_1/posthoc_plant_flag.py [--out FILE]
Needs the state tables (data/states, data_holdout/states), evidence/, the v1.1 fits and the archived v1.0
predictions, as analyse_v11.py does.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyse_v11 as A  # noqa: E402
from score_v11 import HOLDOUT_MAPS, MAPS  # noqa: E402

import paths as P  # noqa: E402

TICK = 64
BOMB_END = ["bomb_exploded", "bomb_defused"]
RK = ["demo_id", "round_num"]


def round_flags(states_dir: Path, rounds: pd.DataFrame, maps) -> pd.DataFrame:
    """One row per round that has states: whether planted is ever 1, and how the round ended."""
    out = []
    for m in maps:
        v = pd.read_parquet(states_dir / f"{m}.parquet", columns=RK + ["match_id", "planted"])
        g = v.groupby(RK, sort=False).agg(match_id=("match_id", "first"), states=("planted", "size"), ever=("planted", "max")).reset_index()
        g["map_name"] = m
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    assert not t.duplicated(RK).any()
    t = t.merge(rounds[RK + ["win_reason"]].drop_duplicates(RK), on=RK, how="left", validate="one_to_one")
    t["bomb_end"] = t.win_reason.isin(BOMB_END)
    t["missed"] = t.bomb_end & (t.ever == 0)
    return t


def count_block(t: pd.DataFrame) -> dict:
    b, ms = t[t.bomb_end], t[t.missed]
    return {
        "rounds_with_states": int(len(t)), "bomb_ended_rounds": int(len(b)), "flag_never_on_rounds": int(len(ms)),
        "flag_never_on_share_of_bomb_ended": float(len(ms) / len(b)),
        "by_round": missed_by_round(t), "by_win_reason": by_reason(ms),
        "states_in_those_rounds": int(ms.states.sum()), "share_of_states": float(ms.states.sum() / t.states.sum()),
        "recordings_involved": int(ms.demo_id.nunique()),
    }


def missed_by_round(t: pd.DataFrame) -> dict:
    """The bomb-ended rounds without the flag, split into the first round of a map and all later rounds."""
    out = {}
    for name, g in (("round_1", t[t.round_num == 1]), ("later_rounds", t[t.round_num != 1])):
        b, ms = int(g.bomb_end.sum()), int(g.missed.sum())
        out[name] = {"bomb_ended_rounds": b, "flag_never_on_rounds": ms, "flag_never_on_share_of_bomb_ended": ms / b}
    return out


def by_reason(g: pd.DataFrame) -> dict:
    return {str(k): int(v) for k, v in g.win_reason.value_counts().sort_index().items()}


def stored_breakdown(rounds: pd.DataFrame, matches: pd.DataFrame):
    """Splits the audit's late-flag states (same definition as benchmark/audit_eligibility.py, part B) by whether the
    round has a stored plant time. The exporter turns the flag on only when that time is known (round_fields in
    benchmark/build/build_holdout.py), so a round without it can never carry the flag.
    Returns the summary and the rounds without a stored plant time that have states after the stored plant tick."""
    stored = pd.read_parquet(P.ROOT / "evidence" / "stored_round_timestamps.parquet")
    b = []
    for m in MAPS:
        v = pd.read_parquet(P.STATES / f"{m}.parquet", columns=RK + ["tick", "planted"])
        b.append(v.merge(stored[RK + ["match_id", "map_name", "stored_freeze_end_tick", "stored_plant_tick", "stored_plant_time_s"]], on=RK))
    b = pd.concat(b, ignore_index=True)
    bp = b[b.stored_plant_tick.notna()].copy()
    late = bp[(bp.planted == 0) & (bp.tick >= bp.stored_plant_tick)].copy()
    late["late_s"] = ((late.tick - late.stored_plant_tick) / TICK).astype(float)
    pr = bp.groupby(RK).agg(
        match_id=("match_id", "first"), map_name=("map_name", "first"), ever=("planted", "max"), plant_tick=("stored_plant_tick", "first"),
        freeze_end_tick=("stored_freeze_end_tick", "first"), plant_time_s=("stored_plant_time_s", "first")).reset_index()
    pr = pr.merge(rounds[RK + ["win_reason", "last_exported_tick"]].drop_duplicates(RK), on=RK, how="left", validate="one_to_one")
    pr = pr.merge(late.groupby(RK).agg(late_states=("late_s", "size"), max_late=("late_s", "max")).reset_index(), on=RK, how="left", validate="one_to_one")
    pr["late_states"] = pr.late_states.fillna(0).astype(int)
    pr["export_end_after_plant_s"] = ((pr.last_exported_tick - pr.plant_tick) / TICK).astype(float)
    n_states, n_rounds = int(len(bp)), int(len(pr))

    audit = json.loads((P.ROOT / "results" / "eligibility_audit.json").read_text())["stored_timestamp_reference"]
    assert n_states == audit["v1_states_in_rounds_with_stored_plant"] and n_rounds == audit["rounds_with_stored_plant"]
    assert len(late) == audit["plant_flag_late"] and abs(late.late_s.max() - audit["plant_flag_late_max_seconds"]) < 1e-9

    known, missing = pr[pr.plant_time_s.notna()], pr[pr.plant_time_s.isna()]
    no_freeze = missing[missing.freeze_end_tick.isna()]
    before_freeze = missing[missing.freeze_end_tick.notna() & (missing.plant_tick < missing.freeze_end_tick)]
    assert len(no_freeze) + len(before_freeze) == len(missing), "every missing plant time has one of the two causes"
    assert known.freeze_end_tick.notna().all() and (known.plant_tick >= known.freeze_end_tick).all(), "neither cause occurs where the plant time is known"
    assert missing.ever.max() == 0, "the flag never turns on without a stored plant time"
    kl, ml = known[known.late_states > 0], missing[missing.late_states > 0]
    assert len(kl) + len(ml) == int((pr.late_states > 0).sum()) and int(kl.late_states.sum() + ml.late_states.sum()) == len(late)

    def group(g: pd.DataFrame) -> dict:
        h = g[g.late_states > 0]
        return {"rounds": int(len(g)), "round_1": int((g.round_num == 1).sum()), "rounds_with_late_states": int(len(h)),
                "round_1_with_late_states": int((h.round_num == 1).sum()), "late_states": int(h.late_states.sum()),
                "max_seconds": float(h.max_late.max()), "by_win_reason": by_reason(h)}

    kl_off = kl[kl.ever == 0]
    exploded_missing = no_freeze[(no_freeze.late_states > 0) & (no_freeze.win_reason == "bomb_exploded")]
    exploded_ok = pr[(pr.ever == 1) & (pr.win_reason == "bomb_exploded")]
    dates = matches.merge(pr[["map_name", "match_id"]].drop_duplicates(), on=["map_name", "match_id"], validate="one_to_one").datetime_utc
    summary = {
        "states_checked": n_states, "rounds_checked": n_rounds,
        "matches_checked_utc": {"first": str(dates.min())[:10], "last": str(dates.max())[:10]},
        "late_states": int(len(late)), "late_share_of_states": float(len(late) / n_states), "rounds_with_late_states": int(len(kl) + len(ml)),
        "plant_time_known": {
            "rounds": int(len(known)), "rounds_with_late_states": int(len(kl)), "late_states": int(kl.late_states.sum()),
            "max_states_per_round": int(kl.late_states.max()), "rounds_within_1s": int((kl.max_late <= 1.0).sum()), "max_seconds": float(kl.max_late.max()),
            "flag_turns_on_later": {"rounds": int((kl.ever == 1).sum()), "rounds_within_1s": int(((kl.ever == 1) & (kl.max_late <= 1.0)).sum())},
            "last_kept_state": {"rounds": int(len(kl_off)), "max_seconds": float(kl_off.max_late.max()), "by_win_reason": by_reason(kl_off)},
        },
        "plant_time_missing": {
            "rounds": int(len(missing)), "rounds_flag_ever_on": int((missing.ever > 0).sum()),
            "rounds_with_late_states": int(len(ml)), "late_states": int(ml.late_states.sum()),
            "share_of_rounds_checked": float(len(ml) / n_rounds), "share_of_states_checked": float(ml.late_states.sum() / n_states),
            "freeze_end_missing": group(no_freeze),
            "plant_before_freeze_end": {**group(before_freeze),
                                        "seconds_before_freeze_end": sorted(float(x) for x in (before_freeze.freeze_end_tick - before_freeze.plant_tick) / TICK)},
        },
        "exploded_rounds_export_end_after_stored_plant_seconds": {
            "freeze_end_missing": {"rounds": int(len(exploded_missing)), "median": float(exploded_missing.export_end_after_plant_s.median()),
                                   "min": float(exploded_missing.export_end_after_plant_s.min()), "max": float(exploded_missing.export_end_after_plant_s.max())},
            "flag_on": {"rounds": int(len(exploded_ok)), "median": float(exploded_ok.export_end_after_plant_s.median()),
                        "p01": float(exploded_ok.export_end_after_plant_s.quantile(.01)), "p99": float(exploded_ok.export_end_after_plant_s.quantile(.99))},
        },
    }
    return summary, ml[RK].reset_index(drop=True)


def exclusion(split: str, maps, flags: pd.DataFrame, reference: dict, also: pd.DataFrame | None = None) -> dict:
    """Selected gap with the rounds in `flags.missed` removed (and the rounds in `also`, if given), and the
    unchanged gap as a consistency check."""
    missed = pd.MultiIndex.from_frame(flags.loc[flags.missed, RK])
    if also is not None:
        missed = missed.union(pd.MultiIndex.from_frame(also[RK]))

    def keep(m):
        return (~pd.MultiIndex.from_frame(A.D.keys(split, m)[RK]).isin(missed)).astype(np.float64)

    specs = [("s0.2", lambda m: A.gap(split, m, 0.2, "set_sel", "agg_sel")), ("s1", lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel")),
             ("change", lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel") - A.gap(split, m, 0.2, "set_sel", "agg_sel"))]
    base = A.run(split, specs, maps)
    for k in ("s0.2", "s1", "change"):          # the unfiltered run must reproduce the reported result exactly
        assert abs(base[k]["point"] - reference[k]["point"]) < 1e-9 and abs(base[k]["hi"] - reference[k]["hi"]) < 1e-9, (split, k)
    res = A.run(split, specs, maps, weights={n: keep for n, _ in specs})
    n_all = int(sum(len(A.D.y(split, m)) for m in maps))
    kept = int(sum(keep(m).sum() for m in maps))
    rounds_in_split = pd.concat([A.D.keys(split, m)[RK].drop_duplicates() for m in maps], ignore_index=True)
    res.update(excluded_states=n_all - kept, excluded_share_of_states=float(1 - kept / n_all),
               excluded_rounds=int(pd.MultiIndex.from_frame(rounds_in_split).isin(missed).sum()), rounds=int(len(rounds_in_split)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=P.RESULTS / "posthoc_plant_flag.json")
    args = ap.parse_args()

    rounds = pd.read_parquet(P.ROOT / "data" / "rounds.parquet")
    hrounds = pd.read_parquet(P.ROOT / "data_holdout" / "rounds.parquet")
    splits = pd.read_parquet(P.ROOT / "data" / "splits.parquet")
    corpus = round_flags(P.STATES, rounds, MAPS)
    holdout = round_flags(P.HOLDOUT_STATES, hrounds, HOLDOUT_MAPS)

    corpus_block = count_block(corpus)
    cp = corpus.merge(splits, on=["map_name", "match_id"], how="left", validate="many_to_one")
    corpus_block["by_partition"] = {str(p): {"bomb_ended_rounds": int(g.bomb_end.sum()), "flag_never_on_rounds": int(g.missed.sum())}
                                    for p, g in cp.groupby("partition")}

    stored_summary, stored_rounds = stored_breakdown(rounds, pd.read_parquet(P.ROOT / "data" / "matches.parquet"))
    T = json.loads((P.RESULTS / "results_test.json").read_text())
    H = json.loads((P.RESULTS / "results_holdout.json").read_text())
    res = {
        "note": "Post hoc check added on 21 December 2026 and refined on 22 December 2026, after the holdout results were known. Not in PROTOCOL_v1.1.md.",
        "stored_timestamp_check": stored_summary,
        "corpus": corpus_block,
        "holdout": count_block(holdout),
        "exclusion": {"test": exclusion("test", MAPS, corpus, T["selected"]),
                      "test_with_stored_check": exclusion("test", MAPS, corpus, T["selected"], also=stored_rounds),
                      "holdout": exclusion("holdout", HOLDOUT_MAPS, holdout, H["C1_C2_selected"])},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print("written", args.out)


if __name__ == "__main__":
    main()
