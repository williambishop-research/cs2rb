"""Which matches CS2RB contains, compared with the matches in our match list for the same period.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md. It counts matches and maps only. No model is scored and no released file changes.

Why. The released files hold no team, ranking or event, so a reader cannot see the level of the
matches or which matches are missing. The main gap: nearly all matches between two teams in the top
30 that were played before 11 June 2026 are missing. For nearly all of them (351 of 355), recordings
had been processed with an earlier parser that did not keep player positions, and they were not
processed again. Such matches therefore almost never occur in the training matches but do occur in
the test period and the holdout.

The match list is NOT released. It is an extract of the project database named in
benchmark/holdout_protocol.md. It holds the matches, teams and rankings that the database collected
from the source of the recordings, with starts from 22 January to 25 September 2026. A match that the
list lacks cannot be counted. The list gives the level of each single match, so it stays unpublished
and the result file holds aggregate counts only. Its location is given by --match-list or by the
environment variable CS2RB_MATCH_LIST. It is a folder with two files:

  matches.parquet   one row per match
      match_id, datetime_utc (start), team_a and team_b (the number that the source gives each team; a
      team that changes its name keeps its number, so it stays the same team; present for every match in
      CS2RB), rank_a and rank_b (position in the source's own world team ranking, as shown on the page of
      the match, empty for an unranked team; the pages of matches from 11 September 2026 also show a
      second ranking, which is not used here), online (true if the source marks the match as online,
      false for a LAN match)
  maps.parquet      one row per match and map with a final score, a processed recording or both
      match_id, map_name, played (the list has a final score for the map), recording:
        with_positions        a recording processed with player positions was in the project database
                              when the holdout was built (database backup of 26 September 2026,
                              benchmark/holdout_protocol.md)
        with_positions_later  the same, but the recording was added after that
        without_positions     the map was processed with the earlier parser only
        none                  no processed recording is in the project database; a recording that was
                              obtained but could not be processed would also count here, and so do the maps of one show
                              match (23 February 2026), whose recordings carry the names of modified map versions

What is counted (blocks of the result file):

  released_files           Matches, recordings and first and last start of the released periods. A match-map
                           entry is one map of one match, and each has one recording.
  top_30_matches           Matches in the list between two teams in the top 30, and how many of them
                           CS2RB contains, before and from 11 June 2026.
  entries_by_partition     Level of the match-map entries in training, validation, test and holdout.
  matches_by_period        Level of the corpus and holdout matches, each match counted once.
  team_overlap             Test and holdout entries of which both teams, one team or neither team also
                           appear in the training matches of the same map.
  coverage                 Matches and maps in the list that CS2RB contains, by level and over time. The rule
                           for a thin stretch (at least 30% of the known maps of a UTC day without any
                           processed recording) was set after the three stretches had been noticed. The
                           script checks that every threshold from 30% to 50% gives the same three and
                           that 25% adds 6 March and 10 March.
  holdout_recordings       Maps played in the holdout window, against the recordings of the holdout.
  recordings_held          Processed recordings on the benchmark maps, by the parser that processed them.
  overpass_and_cache       The last start on Overpass in the list (a benchmark map that the holdout does
                           not have), and the maps played on Cache (not a benchmark map).

The definitions are repeated in the result file.

Run:   python benchmark/v1_2/composition.py --match-list FOLDER   ->  results/v1_2/composition.json
       python benchmark/v1_2/composition.py
           without the match list: recomputes the block released_files, compares it with the result
           file and writes nothing
Needs: data/, data_holdout/ and the unreleased match list.
Time:  a few seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

KEY = ["match_id", "map_name"]
PARTS = ["train", "validation", "test", "holdout"]
JUNE = pd.Timestamp("2026-06-11")
CORPUS_DAYS = (pd.Timestamp("2026-01-22"), pd.Timestamp("2026-08-19"))          # whole days, end excluded
HOLDOUT_DAYS = (pd.Timestamp("2026-08-19"), pd.Timestamp("2026-09-26"))
NO_RECORDING_SHARE = 0.3                                                          # rule for a thin stretch, set after they had been noticed

DEFINITIONS = {
    "rank": "The source of the recordings has its own world team ranking. The rank of a team is its position in that ranking as shown "
            "on the page of the match, which is the position at the time of the match. The pages of matches from 11 September 2026 "
            "also show a second ranking, which is not used here. A team without a position is unranked, and a_team_unranked means "
            "that at least one of the two teams is unranked. "
            "both_top_30 means that both teams hold position 30 or better. A match with an unranked team is never in a both_top group.",
    "by_level": "In the block coverage, each listed match is in exactly one of five groups. If both teams are ranked, the lower-placed "
                "team decides: position 1 to 30 (both_top_30), 31 to 50 (both_top_50_not_30), 51 to 100 (both_top_100_not_50) or "
                "beyond 100 (both_ranked_not_both_top_100, in which one team or both teams are beyond 100). All matches with at least "
                "one unranked team are in a_team_unranked. In the other blocks the groups both_top_30, both_top_50 and both_top_100 "
                "overlap: each contains the one before it.",
    "listed_match": "A match in our match list with a final score on at least one of the seven benchmark maps (six maps, without "
                    "Overpass, in the holdout window).",
    "known_map": "One of these maps in a listed match with a final score in the list.",
    "included": "The match, or that map of the match, has released states in CS2RB.",
    "corpus_window": "From the first to the last start of a corpus match, both included. The calendar window begins at 22 January 2026 "
                     "00:00 UTC instead and ends with 18 August.",
    "holdout_window": "19 August 2026 00:00 UTC to the end of 25 September 2026 UTC.",
    "11_june": "before_11_june and from_11_june split at the start of the match, 11 June 2026 00:00 UTC.",
    "entry": "A match-map entry is one map of one match. It has exactly one recording. In released_files and entries_by_partition, "
             "matches and both_top_30_matches count different matches. A match with maps in more than one partition counts in each "
             "of them.",
    "online": "The source marks the match as played online. All other matches are LAN matches.",
    "median_rank_of_ranked_teams": "Median over the two sides of every match, without unranked teams. In matches_by_period "
                                   "each match counts once, and in entries_by_partition each entry. ranked_teams is the "
                                   "number of these sides, so a team counts once for each of its matches or entries.",
    "share": "In the blocks top_30_matches, coverage and holdout_recordings, included divided by listed. Elsewhere, n divided by the "
             "number of matches or entries of the block.",
    "team_overlap": "For each entry, whether its teams also play in a training entry of the same map. A team is identified by the "
                    "source's own team number, so a renamed team stays the same team. Its players can have changed. A line-up "
                    "that moves to another organisation gets that organisation's number and then counts as a different team, so "
                    "neither_team does not mean that the players are new.",
    "thin_stretches": f"Days (UTC) on which at least {NO_RECORDING_SHARE:.0%} of the known maps have no processed recording at all. Such "
                      "days are joined when at most one other day lies between them. The threshold was set after these stretches had "
                      "been noticed. Any threshold from 30% to 50% gives the same three. At 25%, 6 March and 10 March are added. The block "
                      "days_with_less_than_half_of_the_known_maps lists single days (UTC) by the share of known maps that are included.",
    "recording": "Only processed recordings can be counted. with_positions: processed with player positions and in the project database "
                 "when the holdout was built (backup of 26 September 2026). with_positions_later: added after that. without_positions: "
                 "processed only with an earlier parser that did not keep positions. The block recordings_held counts these recordings. "
                 "not_included_with_a_recording_without_positions counts the matches in which this holds for at least one known map.",
    "overpass_and_cache": "Overpass is one of the seven benchmark maps. The list has no Overpass map after the start given here, so the "
                          "holdout has none. Cache is not a benchmark map. The Cache counts and all_maps_in_the_holdout_window count "
                          "maps with a final score in the list. The list also has four such maps on Train and one on Cobblestone, all "
                          "before March 2026. They are not benchmark maps either and are not counted in any block.",
    "no_recording": "Known maps for which no processed recording is in the project database. A recording that was obtained but could not "
                    "be processed would also count here, and so do the maps of one show match (23 February 2026), whose recordings "
                    "carry the names of modified map versions. In coverage and holdout_recordings, without_positions and no_recording count "
                    "maps that are not included.",
}


def released() -> tuple[pd.DataFrame, dict]:
    """The match-map entries of CS2RB and what the released files say about each period."""
    parts = []
    for folder in ("data", "data_holdout"):
        d = pd.read_parquet(C.P.ROOT / folder / "matches.parquet")
        if folder == "data":
            d = d.merge(pd.read_parquet(C.P.ROOT / folder / "splits.parquet"), on=KEY, validate="one_to_one")
        else:
            d["partition"] = "holdout"
        r = pd.read_parquet(C.P.ROOT / folder / "rounds.parquet", columns=["demo_id", *KEY, "v1_states"])
        n = r[r.v1_states > 0].groupby(KEY).demo_id.nunique().rename("recordings").reset_index()
        parts.append(d.merge(n, on=KEY, how="outer", validate="one_to_one"))
    e = pd.concat(parts, ignore_index=True)
    assert not e.isna().any().any() and (e.recordings == 1).all() and not e.duplicated(KEY).any()
    groups = {"corpus": e.partition != "holdout", **{p: e.partition == p for p in PARTS}}
    return e, {k: {"entries": int(g.sum()), "recordings": int(e.recordings[g].sum()), "matches": int(e.match_id[g].nunique()),
                   "maps": int(e.map_name[g].nunique()), "first_start_utc": stamp(e.datetime_utc[g].min()),
                   "last_start_utc": stamp(e.datetime_utc[g].max())} for k, g in groups.items()}


def stamp(t) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def part(mask) -> dict:
    return {"n": int(mask.sum()), "share": float(mask.mean())}


def covered(d: pd.DataFrame, unit: str) -> dict:
    n = int(d.included.sum())
    return {f"listed_{unit}": len(d), "included": n, "share": n / len(d) if len(d) else None}


def with_level(m: pd.DataFrame) -> pd.DataFrame:
    a, b = m.rank_a.astype("float64"), m.rank_b.astype("float64")
    m["unranked"] = a.isna() | b.isna()
    for k in (30, 50, 100):
        m[f"top{k}"] = (a <= k) & (b <= k)
    m["band"] = np.select([m.top30, m.top50, m.top100, ~m.unranked],
                          ["both_top_30", "both_top_50_not_30", "both_top_100_not_50", "both_ranked_not_both_top_100"], "a_team_unranked")
    return m


def level(d: pd.DataFrame, unit: str) -> dict:
    ranks = pd.concat([d.rank_a, d.rank_b]).dropna().astype("float64")
    return {unit: len(d), "both_top_30": part(d.top30), "both_top_50": part(d.top50), "both_top_100": part(d.top100),
            "a_team_unranked": part(d.unranked), "online": part(d.online), "ranked_teams": len(ranks),
            "median_rank_of_ranked_teams": float(ranks.median())}


def by_june(d: pd.DataFrame, f) -> dict:
    return {"before_11_june": f(d[d.datetime_utc < JUNE]), "from_11_june": f(d[d.datetime_utc >= JUNE])}


def stretches(known: pd.DataFrame, threshold: float) -> list[tuple[str, str]]:
    """First and last day of the stretches in which at least this share of the known maps has no processed recording."""
    share = (known.recording == "none").groupby(known.datetime_utc.dt.normalize()).mean()
    out = []
    for d in share.index[share >= threshold]:
        if out and (d - out[-1][1]).days <= 2:
            out[-1][1] = d
        else:
            out.append([d, d])
    return [(f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}") for a, b in out]


def thin_stretches(known: pd.DataFrame) -> list[dict]:
    found = stretches(known, NO_RECORDING_SHARE)
    assert len(found) == 3 and all(stretches(known, t / 100) == found for t in range(30, 51))      # as DEFINITIONS says
    assert stretches(known, 0.25) == sorted([*found, ("2026-03-06", "2026-03-06"), ("2026-03-10", "2026-03-10")])
    day = known.datetime_utc.dt.strftime("%Y-%m-%d")
    return [{"first_day": a, "last_day": b, **with_cause(known[day.between(a, b)])} for a, b in found]


def with_cause(d: pd.DataFrame) -> dict:
    return {**covered(d, "maps"), "without_positions": int((d.recording == "without_positions").sum()),
            "no_recording": int((d.recording == "none").sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-list", type=Path, default=os.environ.get("CS2RB_MATCH_LIST"), help="folder with the unreleased match list")
    args = ap.parse_args()
    entries, files = released()
    if not args.match_list:
        old = json.loads((C.RESULTS / "composition.json").read_text(encoding="utf-8"))
        if old["released_files"] != files:
            raise SystemExit("released_files differs from results/v1_2/composition.json")
        print("released_files agrees with results/v1_2/composition.json. The other blocks need the unreleased match list (--match-list).")
        return

    folder = Path(args.match_list)
    m = with_level(pd.read_parquet(folder / "matches.parquet"))
    maps = pd.read_parquet(folder / "maps.parquet")
    assert m.match_id.is_unique and not maps.duplicated(KEY).any()

    # every released match is in the list with the same start, and every released map has a recording with positions
    e = entries.merge(m.drop(columns="datetime_utc"), on="match_id", how="left", validate="many_to_one", indicator=True)
    assert (e._merge == "both").all() and e[["team_a", "team_b"]].notna().all().all()
    start = entries.match_id.map(m.set_index("match_id").datetime_utc)
    assert (start == entries.datetime_utc).all()
    x = maps.merge(entries[KEY].assign(included=True), on=KEY, how="outer", validate="one_to_one")
    x["included"] = x.included.eq(True)
    assert (x.recording[x.included] == "with_positions").all()
    x = x.merge(m, on="match_id", validate="many_to_one")
    x["in_holdout_window"] = (x.datetime_utc >= HOLDOUT_DAYS[0]) & (x.datetime_utc < HOLDOUT_DAYS[1])

    bench = x[x.map_name.isin(C.MAPS)]
    known = bench[bench.played]
    first, last = (entries.datetime_utc[entries.partition != "holdout"].agg(f) for f in ("min", "max"))
    known_corpus = known[known.datetime_utc.between(first, last)]
    known_calendar = known[(known.datetime_utc >= CORPUS_DAYS[0]) & (known.datetime_utc < CORPUS_DAYS[1])]
    known_holdout = known[known.in_holdout_window]
    assert known_holdout.map_name.isin(C.HOLDOUT_MAPS).all()                     # Overpass was not played in the holdout window

    ids = {p: set(entries.match_id[g]) for p, g in (("corpus", entries.partition != "holdout"), ("holdout", entries.partition == "holdout"))}

    def matches(k: pd.DataFrame, period: str) -> pd.DataFrame:
        """The listed matches of a window, one row each."""
        d = m[m.match_id.isin(k.match_id)].copy()
        d["included"] = d.match_id.isin(ids[period])
        d["old_recording"] = d.match_id.isin(k.match_id[k.recording == "without_positions"])
        return d

    listed, listed_calendar, listed_holdout = matches(known_corpus, "corpus"), matches(known_calendar, "corpus"), matches(known_holdout, "holdout")

    def top30(d: pd.DataFrame) -> dict:
        d = d[d.top30]
        return {**covered(d, "matches"), "not_included": int((~d.included).sum()),
                "not_included_with_a_recording_without_positions": int((~d.included & d.old_recording).sum())}

    def bands(d: pd.DataFrame) -> dict:
        return {b: covered(d[d.band == b], "matches") for b in ("both_top_30", "both_top_50_not_30", "both_top_100_not_50",
                                                                "both_ranked_not_both_top_100", "a_team_unranked")}

    e["matches_top30"] = e.match_id.where(e.top30)
    by_partition = {p: {**level(g, "entries"), "matches": int(g.match_id.nunique()), "both_top_30_matches": int(g.matches_top30.nunique())}
                    for p, g in e.groupby("partition")}

    overlap = {}
    train = {mp: set(g.team_a) | set(g.team_b) for mp, g in e[e.partition == "train"].groupby("map_name")}
    for p in ("test", "holdout"):
        g = e[e.partition == p]
        seen = pd.Series([(a in train[mp]) + (b in train[mp]) for a, b, mp in zip(g.team_a, g.team_b, g.map_name)], index=g.index)
        overlap[p] = {"entries": len(g), "both_teams": part(seen == 2), "one_team": part(seen == 1), "neither_team": part(seen == 0)}

    days = [(d, with_cause(g)) for d, g in known_calendar.groupby(known_calendar.datetime_utc.dt.normalize())]
    missing = known_holdout[~known_holdout.included]
    last_holdout = entries.datetime_utc[entries.partition == "holdout"].max()
    cache, overpass = x[x.played & (x.map_name == "de_cache")], known[known.map_name == "de_overpass"]
    assert overpass.datetime_utc.max() == x.datetime_utc[x.map_name == "de_overpass"].max() < HOLDOUT_DAYS[0]      # as DEFINITIONS says
    others = x[x.played & ~x.map_name.isin([*C.MAPS, "de_cache"])]
    assert others.map_name.value_counts().to_dict() == {"de_train": 4, "de_cobblestone": 1}
    assert others.datetime_utc.max() < pd.Timestamp("2026-03-01")

    res = {
        "check": "Matches and maps in CS2RB, compared with the matches in our match list for the same period",
        "status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md. Counts only, no model is scored.",
        "source": {
            "note": "Teams, rankings, online status and results come from a match list that is not released. The match list is an extract "
                    "of the project database named in benchmark/holdout_protocol.md. It holds the matches that the database collected "
                    "from the source of the recordings, with starts from 22 January to 25 September 2026 (UTC). A match that the list "
                    "lacks cannot be counted here. Only the counts below are published. The block released_files comes from the "
                    "released files alone.",
            "match_list_sha256": {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in ("matches.parquet", "maps.parquet")}},
        "definitions": DEFINITIONS,
        "released_files": files,
        "top_30_matches": {
            "corpus_window": {"first_start_utc": stamp(first), "last_start_utc": stamp(last), **by_june(listed, top30)},
            "calendar_window": {"first_day": "2026-01-22", "last_day": "2026-08-18", **by_june(listed_calendar, top30)}},
        "entries_by_partition": {p: by_partition[p] for p in PARTS},
        "matches_by_period": {p: level(m[m.match_id.isin(ids[p])], "matches") for p in ("corpus", "holdout")},
        "team_overlap": overlap,
        "coverage": {
            "corpus_window": {
                "matches": {**covered(listed, "matches"), "by_level": bands(listed)},
                "matches_by_june": by_june(listed, lambda d: {**covered(d, "matches"), "by_level": bands(d)}),
                "maps": covered(known_corpus, "maps"),
                "corpus_matches_without_a_final_score_in_the_list": len(ids["corpus"] - set(listed.match_id))},
            "calendar_window": {"matches": covered(listed_calendar, "matches"), "maps": covered(known_calendar, "maps")},
            "holdout_window": {"matches": {**covered(listed_holdout, "matches"), "by_level": bands(listed_holdout)},
                               "maps": covered(known_holdout, "maps")},
            "thin_stretches": thin_stretches(known_calendar),
            "days_with_less_than_half_of_the_known_maps": [
                {"day": f"{d:%Y-%m-%d}", **c} for d, c in days if c["share"] < 0.5]},
        "holdout_recordings": {
            "recordings": files["holdout"]["recordings"], "last_start_utc": files["holdout"]["last_start_utc"],
            **covered(known_holdout, "maps"),
            "recordings_of_maps_without_a_final_score_in_the_list": files["holdout"]["recordings"] - int(known_holdout.included.sum()),
            "not_included": {"maps": len(missing), "recording_added_later": int((missing.recording == "with_positions_later").sum()),
                             "no_recording": int((missing.recording == "none").sum()),
                             "started_after_the_last_holdout_match": int((missing.datetime_utc > last_holdout).sum())}},
        "recordings_held": {
            "with_positions": int((bench.recording == "with_positions").sum()),
            "with_positions_included": int(((bench.recording == "with_positions") & bench.included).sum()),
            "with_positions_later": int((bench.recording == "with_positions_later").sum()),
            "without_positions": {"recordings": int((bench.recording == "without_positions").sum()),
                                  "both_top_30": int(((bench.recording == "without_positions") & bench.top30).sum()),
                                  "last_match_start_utc": stamp(bench.datetime_utc[bench.recording == "without_positions"].max())}},
        "overpass_and_cache": {
            "overpass_last_listed_start_utc": stamp(overpass.datetime_utc.max()),
            "cache_maps_by_month": {k: int(v) for k, v in cache.groupby(cache.datetime_utc.dt.strftime("%Y-%m")).size().items()},
            "cache_maps_in_the_corpus_window": int(cache.datetime_utc.between(first, last).sum()),
            "cache_maps_in_the_holdout_window": int(cache.in_holdout_window.sum()),
            "all_maps_in_the_holdout_window": int((x.played & x.in_holdout_window).sum())},
    }
    f = C.write("composition", res)
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
