"""Section 3 and Appendices A and E: the corpus, the state representations, the screening rules and the data faults."""
import math

from paper_format import MAPS, NAMES, count, estimate, excludes_zero, magnitude, percent, table, word

PARTS = ("train", "validation", "test")

# First and last match start (UTC) of each partition, from data/splits.parquet and data/matches.parquet. No JSON file has them by map,
# so checks(R) compares them with the first and last starts over all maps in results/v1_2/composition.json.
PARTITION_DATES = {
    "de_dust2": (("2026-01-22", "2026-05-28"), ("2026-05-28", "2026-07-17"), ("2026-07-17", "2026-08-18")),
    "de_mirage": (("2026-01-22", "2026-05-30"), ("2026-05-30", "2026-07-19"), ("2026-07-19", "2026-08-18")),
    "de_inferno": (("2026-01-23", "2026-05-29"), ("2026-05-29", "2026-07-18"), ("2026-07-18", "2026-08-18")),
    "de_ancient": (("2026-01-22", "2026-05-29"), ("2026-05-29", "2026-07-18"), ("2026-07-18", "2026-08-18")),
    "de_nuke": (("2026-01-22", "2026-05-25"), ("2026-05-25", "2026-07-15"), ("2026-07-15", "2026-08-18")),
    "de_anubis": (("2026-01-23", "2026-06-08"), ("2026-06-10", "2026-07-25"), ("2026-07-25", "2026-08-18")),
    "de_overpass": (("2026-01-23", "2026-05-01"), ("2026-05-02", "2026-05-28"), ("2026-05-28", "2026-07-03")),
}

# Table E1: the name of each group of rounds, its flags, and the key of the gap without these rounds in exclusions.json or, where that file has
# none, in contrasts.json under weighted_rows. The plant flag has its own check in posthoc_plant_flag.json.
FAULTS = [
    ("Wrong plant site", ("wrong_plant_site",), "wrong_plant_site"),
    ("Equipment stored as zero", ("equipment_stored_as_zero",), "equipment_stored_as_zero"),
    ("Equipment stored as zero or not recorded", ("equipment_stored_as_zero", "equipment_missing"), "equipment_stored_as_zero_or_missing"),
    ("Recording starts late", ("starts_after_freeze_end",), "starts_after_freeze_end"),
    ("Plant flag missing", ("plant_flag_missing",), "plant flag"),
    ("Knife round", ("knife_round",), "knife_round"),
    ("Second copy of a round", ("duplicate_copy",), "duplicate_copy"),
    ("Extra entity counted as a player", ("extra_entity",), "extra_entity"),
    ("Equipment value too high", ("equipment_value_too_high",), "equipment_value_too_high"),
    ("Clock starts too early", ("clock_starts_too_early",), "clock_starts_too_early"),
]


# ------------------------------------------------------------------ helpers

def build_maps(R):
    return R.D["build_report"]["maps"]


def train_rounds(R):
    return {m: build_maps(R)[m]["partitions"]["train"]["rounds_after"] for m in MAPS}


def site_distances(R):
    """Distance between the two bombsite centres of each map in x and y, in game units."""
    centres = {m: R.D["geometry"]["maps"][m]["centers"] for m in MAPS}
    return {m: math.dist(c["A"][:2], c["B"][:2]) for m, c in centres.items()}


def gap_without(R, period, key):
    """The full-scale gap of the selected pair without a group of rounds."""
    if key == "plant flag":
        return R.X["exclusion"][period]["s1"]
    removed = R.C["exclusions"][period]["exclusions"]
    return (removed if key in removed else R.C["contrasts"]["weighted_rows"][period])[key]["s1"]


def rescored(R, period):
    """The full-scale gaps of Table E1, without each group on its own and without all marked rounds."""
    return [gap_without(R, period, key) for _, _, key in FAULTS] + [gap_without(R, period, "any_flag")]


def largest_move(R):
    return max(abs(g["point"] - R.C["exclusions"][period]["reported"]["s1"]["point"]) for period in ("test", "holdout") for g in rescored(R, period))


# ------------------------------------------------------------------ named values

def values(R):
    reports, rounds, flags = build_maps(R), train_rounds(R), R.C["quality_flags"]
    excluded = sum(r["excluded_states"] for r in reports.values())
    distances = site_distances(R)
    others = [distances[m] for m in MAPS if m != "de_nuke"]
    entities = flags["position_files"]["extra_entity_rules"]["used"]
    return {
        # 3.1
        "train_rounds_min": count(round(min(rounds.values()), -2)),
        "train_rounds_max": count(round(max(rounds.values()), -2)),
        # 3.2
        "sites_apart_nuke": count(round(distances["de_nuke"])),
        "sites_apart_others": f"{count(round(min(others)))} to {count(round(max(others)))}",
        # 3.3
        "excluded_states": count(excluded),
        "excluded_share": percent(excluded / (excluded + R.D["dataset_manifest"]["totals"]["states"])),
        "rounds_without_movement": count(sum(r["rounds_freeze_end_unobserved"] for r in reports.values())),
        # 3.4
        "late_exceptions": word(flags["late_start_and_equipment_record"]["corpus"]["of_which_with_equipment_record"]["rounds"]),
        # 5.7 and Appendix D
        "fault_largest_move": magnitude(largest_move(R)),
        # Appendix E
        "extra_entity_states_corpus": count(entities["corpus"]["states"]),
        "extra_entity_states_holdout": count(entities["holdout"]["states"]),
    }


# ------------------------------------------------------------------ tables

def tables(R):
    return {"corpus": corpus(R), "partitions": partitions(), "faults": faults(R), "composition": composition(R)}


def corpus(R):
    """Table 1."""
    manifest = R.D["dataset_manifest"]
    size = lambda r: [count(r["recordings"]), count(r["rounds"]), count(r["states"])]
    rows = []
    for m in MAPS:
        parts = build_maps(R)[m]["partitions"]
        rows.append([NAMES[m], *size(manifest["per_map"][m]), " / ".join(count(parts[p]["matches_after"]) for p in PARTS),
                     " – ".join(day(d) for d in PARTITION_DATES[m][2])])
    rows.append(["Total", *size(manifest["totals"]), "", ""])
    return table(["Map", "Recordings", "Rounds", "States", "Train / val. / test matches", "Test period (2026)"], "lrrrrr", rows)


def day(iso):
    """17 Jul"""
    _, month, number = iso.split("-")
    return f"{int(number)} {['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug'][int(month) - 1]}"


def partitions():
    """Table A1."""
    return table(["Map", "Train", "Validation", "Test"], "llll", [[NAMES[m], *(" to ".join(p) for p in PARTITION_DATES[m])] for m in MAPS])


def faults(R):
    """Table E1."""
    q, exclusions = R.C["quality_flags"], R.C["exclusions"]
    size = lambda blocks: [count(sum(b[k] for b in blocks)) for k in ("rounds", "states")]
    gaps = lambda key: [estimate(gap_without(R, period, key)) for period in ("test", "holdout")]
    rows = [["All rounds, as reported", *size([q["totals"]["corpus"]]), *size([q["totals"]["holdout"]]),
             *(estimate(exclusions[period]["reported"]["s1"]) for period in ("test", "holdout"))]]
    for name, columns, key in FAULTS:
        rows.append([name, *(cell for period in ("corpus", "holdout") for cell in size([q["flags"][c][period] for c in columns])), *gaps(key)])
    rows.append(["Any data-quality flag",
                 *(cell for period in ("corpus", "holdout") for cell in size([q["at_least_one_flag"][period]])), *gaps("any_flag")])
    return table(["Rounds marked", "Corpus rounds", "Corpus states", "Holdout rounds", "Holdout states", "Test gap without them", "Holdout gap without them"],
                 "lrrrrrr", rows)


def composition(R):
    """Table E2."""
    c = R.C["composition"]
    groups = [c["entries_by_partition"][p] for p in (*PARTS, "holdout")]
    shares = lambda key: [percent(g[key]["share"]) for g in groups]
    overlap = lambda key: ["–", "–", *(percent(c["team_overlap"][p][key]["share"]) for p in ("test", "holdout"))]
    return table(["", "Training", "Validation", "Test period", "Holdout"], "lrrrr", [
        ["Recordings", *(count(g["entries"]) for g in groups)],
        ["Both teams in the top 30", *shares("both_top_30")],
        ["Both teams in the top 50", *shares("both_top_50")],
        ["Both teams in the top 100", *shares("both_top_100")],
        ["At least one team unranked", *shares("a_team_unranked")],
        ["Played online", *shares("online")],
        ["Both teams also in the training matches of the map", *overlap("both_teams")],
        ["Neither team in the training matches of the map", *overlap("neither_team")]])


# ------------------------------------------------------------------ checks

def checks(R):
    yield from checks_corpus(R)
    yield from checks_screening(R)
    yield from checks_faults(R)
    yield from checks_appendix_e(R)


def checks_corpus(R):
    manifest, c = R.D["dataset_manifest"], R.C["composition"]
    released, rounds, distances = c["released_files"], train_rounds(R), site_distances(R)
    for i, p in enumerate(PARTS):
        dates = [PARTITION_DATES[m][i] for m in MAPS]
        overall = (released[p]["first_start_utc"][:10], released[p]["last_start_utc"][:10])
        yield (min(d[0] for d in dates), max(d[1] for d in dates)) == overall, f"Table A1: the dates of the {p} partition fit composition.json"
        yield sum(build_maps(R)[m]["partitions"][p]["matches_after"] for m in MAPS) == released[p]["entries"], f"Table 1: the {p} matches fit composition.json"
    yield all(PARTITION_DATES[m][i][1] <= PARTITION_DATES[m][i + 1][0] for m in MAPS for i in (0, 1)), "Table A1: the partitions follow each other"
    yield all(manifest["per_map"][m]["recordings"] == manifest["per_map"][m]["matches"] for m in MAPS), "Table 1: each map of a match is one recording"
    yield released["corpus"]["first_start_utc"][:10] == "2026-01-22" and released["corpus"]["last_start_utc"][:10] == "2026-08-18", "3.1: first and last day"
    last = c["overpass_and_cache"]["overpass_last_listed_start_utc"][:10]
    yield last == "2026-07-03" == PARTITION_DATES["de_overpass"][2][1], "3.1: the last day of Overpass"
    update, others = "2026-07-08", [PARTITION_DATES[m] for m in MAPS if m != "de_overpass"]
    yield all(train[1] < update < test[0] and val[0] < update < val[1] for train, val, test in others), "A: on six maps the update of 8 July falls in the validation period"
    yield PARTITION_DATES["de_overpass"][2][1] < update < released["holdout"]["first_start_utc"][:10], "A: it came after the last Overpass match and before the holdout"
    cache = c["overpass_and_cache"]["cache_maps_by_month"]
    yield cache["2026-07"] > 100 and sum(n for month, n in cache.items() if month < "2026-07") < 10, "3.1: Cache replaced Overpass in July"
    top = c["top_30_matches"]["calendar_window"]
    yield (top["first_day"], top["last_day"]) == ("2026-01-22", "2026-08-18"), "3.1: the top-30 counts cover the days of the corpus"
    earlier = top["before_11_june"]
    yield earlier["not_included_with_a_recording_without_positions"] > 0.95 * earlier["listed_matches"], "3.1: almost all of them had been processed without positions"
    yield earlier["share"] < 0.02 and top["from_11_june"]["share"] > 0.9, "3.1: nearly absent before 11 June only"
    yield c["matches_by_period"]["corpus"]["both_top_100"]["share"] < 0.5, "3.1: most matches are not between two top-100 teams"
    yield c["matches_by_period"]["corpus"]["matches"] == released["corpus"]["matches"], "3.1 and E: the shares of the whole corpus in Section 3.1 count matches"
    yield all(c["entries_by_partition"][p]["entries"] == released[p]["entries"] for p in (*PARTS, "holdout")), "E: those of Table E2 count recordings"
    yield all(c["team_overlap"][p]["neither_team"]["share"] < 0.5 for p in ("test", "holdout")), "E: at least one team is shared in most recordings"
    yield min(rounds, key=rounds.get) == "de_overpass" and max(rounds, key=rounds.get) == "de_dust2", "3.1: the maps with the fewest and most training rounds"
    yield min(distances, key=distances.get) == "de_nuke", "3.2: the bombsite centres of Nuke are the closest"


def checks_screening(R):
    canary, facts = R.E["canary_reference"], R.C["data_facts"]
    yield all(p["matches_before"] == p["matches_after"] for r in build_maps(R).values() for p in r["partitions"].values()), "3.3: no whole match is removed"
    freeze = R.E["stored_timestamp_reference"]
    yield freeze["freeze_end_estimate_minus_stored_seconds"]["median"] > 0, "3.1: the estimate of the freeze end is late"
    yield freeze["freeze_end_estimate_within_2s_share"] < 1, "3.1: not every estimate is within 2 s"
    removed = facts["explosions"]["live_states_removed"]
    yield removed["states"] == removed["in_exploded_rounds"] == canary["v1_live_states_dropped"], "E: all removed live states lie before an explosion"
    yield removed["seconds_before_explosion"]["max"] < 1 and removed["time_since_plant_s"]["min"] >= 40, "E: in the last second, by the rule of 40 s"
    yield facts["explosions"]["plant_to_explosion_s"]["min"] == facts["explosions"]["plant_to_explosion_s"]["max"] == 41, "E: the bomb explodes 41 s after the plant"
    defused = R.C["exclusions"]["last_10s_after_the_decision"]["after_a_defusal"]
    yield defused["states"] == canary["v1_kept_after_resolution_by_raw_win_reason"]["bomb_defused"], "3.3: Table B9 counts the same states after a defusal"
    yield defused["removed_states"] > 0.9 * defused["states"], "3.3: nearly all of them lie in the last 10 s"


def checks_faults(R):
    q, e = R.C["quality_flags"], R.C["exclusions"]
    flags, site = q["flags"], q["plant_site"]
    by_map = site["corpus"]["by_map"]
    yield max(by_map, key=lambda m: by_map[m]["wrong_share_of_checked_rounds"]) == "de_nuke", "3.4: the wrong site is most frequent on Nuke"
    yield site["holdout"]["wrong_rounds"] == 0 and site["holdout"]["checked_rounds"] > 0, "3.4: no wrong site in the holdout"
    for period in ("corpus", "holdout"):
        late, overlap = flags["starts_after_freeze_end"][period], q["late_start_and_equipment_record"][period]
        records = R.C["data_facts"]["plant_records"][period]["starts_after_freeze_end"]
        yield late["first_rounds"] > 0.99 * late["rounds"], f"3.4: nearly all late starts are first rounds ({period})"
        yield overlap["of_which_equipment_missing"]["rounds"] > 0.99 * late["rounds"], f"3.4: nearly all late starts lack equipment ({period})"
        yield records["plant_time_missing"] >= 0.99 * records["plant_recorded"] and records["with_plant_flag"] <= 2, f"3.4: and the plant flag ({period})"
    yield {c for _, columns, _ in FAULTS for c in columns} == set(flags), "Table E1: every flag has a row"
    yield len(FAULTS) == 10 and "any_flag" not in [key for _, _, key in FAULTS], "5.7: ten groups of marked rounds in Table E1"
    yield flags["extra_entity"]["test"]["rounds"] == 1, "Table E1: one test round with an extra entity"
    yield flags["equipment_value_too_high"]["test"]["rounds"] == 0, "Table E1: no test round with equipment values that are too high"
    yield largest_move(R) < 0.1, "5.7: leaving out the marked rounds moves the main result by less than 0.1"
    yield all(excludes_zero(g) and g["hi"] < 0 for period in ("test", "holdout") for g in rescored(R, period)), "5.7: every full-scale interval of Table E1 is below zero"
    for period in ("test", "holdout"):
        reported = (R.T["selected"] if period == "test" else R.H["C1_C2_selected"])["s1"]
        yield abs(e[period]["reported"]["s1"]["point"] - reported["point"]) < 1e-6, f"Table E1: the reported gap ({period})"
        removed, single = e[period]["exclusions"], R.C["contrasts"]["weighted_rows"][period]
        marked = lambda group: q["flags"][group][period]["states"]
        yield removed["any_flag"]["removed_states"] == q["at_least_one_flag"][period]["states"], f"Table E1: the marked rounds are those removed ({period})"
        yield all(single[k]["removed_states"] == marked(k) and single[k]["removed_rounds"] == flags[k][period]["rounds"] for k in flags), \
            f"Table E1: contrasts.json removes the marked rounds of each fault, also where only that file has the gap ({period})"
        yield all(abs(gap_without(R, period, key)[end] - single[key]["s1"][end]) < 1e-6 for _, _, key in FAULTS if key in single
                  for end in ("point", "lo", "hi")), f"Table E1: the two files agree on every gap that both have ({period})"
        yield R.X["exclusion"][period]["excluded_states"] == marked("plant_flag_missing"), f"Table E1: the plant flag rows are the marked rounds ({period})"
        yield (removed["equipment_stored_as_zero_or_missing"]["removed_states"]
               == marked("equipment_stored_as_zero") + marked("equipment_missing")), f"Table E1: zero and missing equipment do not overlap ({period})"


def checks_appendix_e(R):
    q, facts, stored = R.C["quality_flags"], R.C["data_facts"], R.X["stored_timestamp_check"]
    checked, records, canary = facts["checked_recordings"], facts["plant_records"], R.E["canary_reference"]
    yield checked["unchecked"] == checked["rounds"] - canary["rounds"] and checked["recordings"] == canary["recordings"], "E: the unmatched rounds"
    yield checked["checked_starts_after_freeze_end"] == checked["checked_equipment_missing"] == 0, "E: no matched round starts late or lacks equipment"
    yield 0 < checked["unchecked_either"] == checked["unchecked_either_and_first_round"], "E: every round with one of these faults is an unmatched first round"
    yield canary["v1_kept_after_resolution_by_raw_win_reason"] == {"bomb_defused": 120, "time_ran_out": 1}, "3.3 and E: all but one of these states follow a defusal"
    yield records["agreement"]["with_raw_recordings"]["recorded_plant_without_raw_plant_by_ending"]["time_ran_out"] == 1, "E: its plant came after time ran out"
    yield canary["plant_flag_on_before_raw_plant"] == 0 and canary["plant_flag_late_seconds_max"] < 1, "E: the plant flag against raw events"

    # The plant flag against the stored timestamps and in the round records.
    known, missing = stored["plant_time_known"], stored["plant_time_missing"]
    yield stored["matches_checked_utc"]["first"] == "2026-07-21", "E: first match with stored timestamps"
    yield known["late_states"] == known["rounds_with_late_states"] and known["late_states"] + missing["late_states"] == stored["late_states"], "E: single states"
    yield known["late_states"] - known["rounds_within_1s"] == 1, "E: all but one within one second"
    yield missing["rounds_flag_ever_on"] == 0, "E: the flag never turns on without a plant time"
    reasons = records["agreement"]["with_stored_timestamps"]
    yield reasons["differences"] == 0 and (reasons["of_which_no_stored_end_of_freeze_time"] + reasons["of_which_plant_event_before_the_end_of_freeze_time"]
                                           == reasons["of_which_without_stored_plant_time"]), "E: the two reasons for a missing plant time"
    for period in ("corpus", "holdout"):
        rec = records[period]
        no_time, bare = rec["plant_time_missing"], rec["plant_time_missing"]["equipment_missing"]
        yield no_time["with_plant_flag"] == 0, f"E: no flag without a plant time ({period})"
        yield bare + no_time["with_equipment_record"]["rounds"] == no_time["rounds"], f"E: with and without the equipment record ({period})"
        yield bare > 0.9 * no_time["rounds"], f"E: nearly all missing plant times lie in rounds without an equipment record ({period})"
        yield bare + no_time["starts_after_freeze_end"] - no_time["rounds"] > 0.9 * bare, f"E: nearly all of those without it start late ({period})"
        causes = rec["bomb_ended_rounds_without_plant_flag"]
        cut = causes["by_cause"]["recording_cut_short"]
        yield cut["no_plant_in_the_record"] + cut["export_ends_before_the_recorded_plant"] == cut["rounds"], f"E: no released state after the plant ({period})"
        yield causes["by_cause"]["other"]["rounds"] < 0.05 * causes["rounds"], f"3.4: nearly all have one of the two causes ({period})"
        yield all(rec[k]["plant_time_missing"] >= 0.99 * rec[k]["plant_recorded"] for k in ("starts_after_freeze_end", "equipment_missing")), \
            f"E: with either mark, a recorded plant has no time ({period})"
        seen = [ending[start]["without_plant_flag"]["rounds_with_a_plant_seen"] for start in ("late_start_or_no_equipment_record", "other_rounds")
                for ending in q["position_files"]["plants_seen"][period].values()]
        yield sum(seen[:2]) > 0.95 * sum(seen), f"E: these rounds are nearly all of those in which a plant is seen without the flag ({period})"
        yield sum(c["rounds"] for c in causes["by_cause"].values()) == causes["rounds"] == q["flags"]["plant_flag_missing"][period]["rounds"], f"3.4 and E: the causes ({period})"
        first, later = (R.X[period]["by_round"][k]["flag_never_on_share_of_bomb_ended"] for k in ("round_1", "later_rounds"))
        yield first > 10 * later, f"E: missing flags are concentrated in the first round ({period})"
    cut = records["recording_cut_short_against_raw_recordings"]
    yield cut["marked_as_cut_short"] == cut["with_pause_ticks_before_the_decision"] == cut["both"] == 4, "E: all four rounds that break off had a timeout or pause"
    yield all(-64 * r["last_exported_tick_after_the_decision_s"] >= r["pause_ticks_before_the_decision"] for r in cut["marked_rounds"]), "E: nothing is kept after it"

    # Late starts and early clocks. The round with the early plant flag is round 10 of recording 21107 (evidence/stored_round_timestamps.parquet).
    clock = q["position_files"]["clock_starts_too_early"]["list"]
    yield all(r["next_movement_s"] >= 5 for r in clock), "E: nobody else moves for at least 5 s"
    yield any((r["demo_id"], r["round_num"]) == (21107, 10) and r["planted_states_with_c4_in_hand_later"] > 0 for r in clock), \
        "E: the round with the early plant flag has an early clock and a T player who still holds the bomb"
    exceptions = q["late_start_and_equipment_record"]["late_starts_with_equipment_record"]
    early = [r for r in exceptions if r["clock_starts_too_early"]]
    yield len(early) == 5 == sum(r["starts_after_freeze_end"] for r in clock), "E: five late starts have an early clock"
    yield [r["knife_round"] for r in exceptions if r not in early] == [True, True], "E: the other two exceptions are knife rounds"

    # Equipment.
    high = q["flags"]["equipment_value_too_high"]
    yield high["train"]["recordings"] == high["corpus"]["recordings"], "E: all corpus recordings with values that are too high are in training"
    for period in ("corpus", "holdout"):
        sides, marked = q["equipment_value_too_high_in_other_rounds"][period]["sides_with_the_sign"]["recording_sides"], high[period]["recordings"]
        yield marked < sides < 1.25 * marked, f"E: one side in most of these recordings, both in a few ({period})"

    # Copies.
    d = q["duplicates"]
    pairs = [(p["first_partition"], p["second_partition"]) for p in d["pairs"]]
    yield sorted(pairs) == sorted([("train", "train")] * 5 + [("test", "test"), ("holdout", "holdout")] + [("test", "holdout")] * 2), "E: the pairs of copies"
    yield all(p["first_match_id"] != p["second_match_id"] for p in d["pairs"]), "E: the copies have different match IDs"
    yield d["corpus"]["second_copies"] == 6 and d["holdout"]["second_copies"] == 3, "E: six and three second copies"
    yield [r["partition"] for r in d["repeated_rounds_within_a_recording"]] == ["train", "train"], "E: two training recordings with repeated rounds"

    # Knife rounds.
    knife = q["flags"]["knife_round"]
    yield all(knife[p]["first_rounds"] >= 0.99 * knife[p]["rounds"] for p in ("corpus", "holdout")), "E: nearly all knife rounds are first rounds"
    yield all(q["pistol_flag"][p]["knife_round"]["rounds"] >= 0.99 * knife[p]["rounds"] for p in ("corpus", "holdout")), "E: and carry the pistol-round indicator"

    # Coverage. The text names every day with less than half of the listed maps.
    coverage = R.C["composition"]["coverage"]
    thin, days = coverage["thin_stretches"], coverage["days_with_less_than_half_of_the_known_maps"]
    stretches = [(s["first_day"], s["last_day"]) for s in thin]
    yield stretches == [("2026-01-22", "2026-01-25"), ("2026-02-19", "2026-02-21"), ("2026-07-06", "2026-07-11")], "E: the stretches with few recordings"
    yield all(s["share"] < 0.5 for s in thin + days), "E: fewer than half of the maps"
    yield all(s["no_recording"] > 0.8 * (s["listed_maps"] - s["included"]) for s in thin), "E: for most of the others there is no processed recording"
    single = [d for d in days if not any(first <= d["day"] <= last for first, last in stretches)]
    yield single == [days[4], days[7]] and [d["day"] for d in single] == ["2026-01-28", "2026-04-13"], "E: the two single days"
    yield all(d["without_positions"] > 0.9 * (d["listed_maps"] - d["included"]) for d in single), "E: most of the others had no player positions"
