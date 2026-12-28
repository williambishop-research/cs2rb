"""Sections 5.5 to 5.7 and 6, and Tables 6 to 9, B6 to B10 and B13: situations, later matches, sensitivity checks and practical size."""
import hashlib
import re

from paper_format import (FAMILIES, HOLDOUT_MAPS, NAMES, advantage_interval, count, estimate, excludes_zero, listing, magnitude, models_by_cell,
                          percent, scaled, signed, table)

SETS, AGGREGATES = ("deepsets", "settransformer"), ("xgboost", "mlp")
PERIODS = {"test": "Test period", "holdout": "Later matches"}
GAPS = ("s0.2", "s1", "change")
REFITS = {"a": "Refitted on a second system, one thread per fit", "b": "The same, inputs standardised slightly differently",
          "c": "The same as the first refit, two threads per fit"}                                           # sets of second_system.json
REPEATS = {"repeated": "MLP search and fits with reshuffled rows, first set", "second_draw": "MLP fits with reshuffled rows, second set"}      # of mlp_order.json
ENSEMBLES = {"xgboost": "XGBoost", "mlp": "MLP", "xgboost+mlp": "XGBoost + MLP", "deepsets": "Deep Sets",
             "settransformer": "Set Transformer", "deepsets+settransformer": "Deep Sets + Set Transformer"}
C3 = "xgboost published: height minus base"
C4 = "xgboost: tuned minus published, height features"
SELECTED, EIGHT = "selected set minus selected aggregate", "deepsets+settransformer minus xgboost+mlp"         # differences between ensembles

# The situations of Table B6 by group, as breakdowns.json and Figure 3 name them.
GROUPS = {
    "Bomb phase": ("pre-plant", "post-plant", "post-plant, at least two players alive"),
    "Players alive (CT v T)": ("5v5", "even, below five", "CT +1", "CT +2 or more", "T +1", "T +2 or more"),
    "Total players alive": ("10", "8-9", "6-7", "4-5", "2-3", "1"),
    "Time since freeze end": ("0-15 s", "15-30 s", "30-45 s", "45-60 s", "60-90 s", "90+ s"),
    "Economy (freeze-end equipment)": ("pistol round", "T richer by 10k+", "T richer by 3-10k", "within 3k", "CT richer by 3-10k", "CT richer by 10k+", "unknown"),
}
SITUATIONS = [f"{group}|{name}" for group, names in GROUPS.items() for name in names]
CLEAREST = ["Time since freeze end|60-90 s", "Total players alive|6-7"]                                             # quoted in Section 5.5
T_RICHER, FIRST_15 = "Economy (freeze-end equipment)|T richer by 10k+", "Time since freeze end|0-15 s"
ONE_ALIVE, TWO_THREE, PISTOL = "Total players alive|1", "Total players alive|2-3", "Economy (freeze-end equipment)|pistol round"
PLANT, PLANT_TWO = "pre-plant minus post-plant", "pre-plant minus post-plant with at least two players alive"


def reported(R):
    return {"test": R.T["selected"], "holdout": R.H["C1_C2_selected"]}


def data_checks(R, period):
    """The rows of Table B9 for one period: name, share of the states that is removed, and the gaps."""
    E = R.C["exclusions"][period]
    flag = R.X["exclusion"][period]
    return [("Every round weighted equally", None, E["round_weighted"]),
            ("Last 10 s of each round removed", E["exclusions"]["last_10s"]["removed_share"], E["exclusions"]["last_10s"]),
            ("Rounds that ended by explosion or defusal without a plant flag removed", flag["excluded_share_of_states"], flag),
            ("Rounds with any data-quality flag removed", E["exclusions"]["any_flag"]["removed_share"], E["exclusions"]["any_flag"])]


# ------------------------------------------------------------------ named values

def values(R):
    T, H = R.T, R.H
    x = {}

    # 5.6
    x["h_maps_excl"] = listing([NAMES[m] for m in HOLDOUT_MAPS if H["per_map_selected"][m]["s1"]["hi"] < 0] or ["no map"])
    left_out = [NAMES[m] for m in HOLDOUT_MAPS if not excludes_zero(R.C["contrasts"]["holdout"]["without_one_map"][m]["s1"])]
    x["h_maps_left_out_zero"] = " or ".join(filter(None, (", ".join(left_out[:-1]), left_out[-1]))) if left_out else "no map"

    # 5.7
    for p in PERIODS:
        refits = [R.C["second_system"]["selected_gap"][p]["s1"][k] for k in REFITS]
        x[f"refit_low_{p}"], x[f"refit_high_{p}"] = magnitude(max(r["point"] for r in refits)), magnitude(min(r["point"] for r in refits))

    # 6
    pe, states = T["pooled_ensemble"], T["disagreement"]["0.10"]
    x["pct_of_loss"] = percent(abs(T["selected"]["s1"]["point"]) / 1e3 / pe["mean_individual_ll_aggregate"])
    x["ens_pct_of_loss"] = percent(abs(pe["ll_difference"]["point"]) / 1e3 / pe["ll_aggregate"])
    x["eight_pct_of_loss"] = percent(abs(T["ensemble_families"]["differences"][EIGHT]["point"]) / 1e3 / T["ensemble_families"]["losses"]["xgboost+mlp"])
    x["ens_gain_set"] = f"{(pe['mean_individual_ll_set'] - pe['ll_set']) * 1e3:.2f}"
    x["ens_gain_agg"] = f"{(pe['mean_individual_ll_aggregate'] - pe['ll_aggregate']) * 1e3:.2f}"
    x["auc_set"], x["auc_agg"] = f"{pe['auc_set']:.3f}", f"{pe['auc_aggregate']:.3f}"
    x["acc_set"], x["acc_agg"] = percent(pe["accuracy_set"]), percent(pe["accuracy_aggregate"])
    x["mean_abs_diff"] = f"{pe['mean_abs_difference'] * 100:.1f}"
    x["disagree10"] = percent(states["share"])
    difference = scaled(states["ll_difference"])
    x["dis10_diff"], x["dis10_interval"] = magnitude(difference["point"], 1), advantage_interval(difference, 1)
    x["closer10"] = percent(states["set_closer"]["point"])
    seeds = R.C["ensemble_seeds"]["differences"]["reported"]
    for p in PERIODS:                                                                   # the same differences with the variation between fits
        x[f"eight_seed_interval_{p}"] = advantage_interval(seeds[p][EIGHT]["by_map"])
    return x


# ------------------------------------------------------------------ tables

def tables(R):
    T, H = R.T, R.H
    return {
        "confirmation": confirmation(H), "holdout": holdout(T, H), "ensembles": ensembles(T),                              # Tables 6 to 8
        "ensemble_families": ensemble_families(T["ensemble_families"]),                                                    # Table 9
        "breakdown": breakdown(R.C["breakdowns"]), "disagreement": disagreement(T), "holdout_by_map": holdout_by_map(H),   # Tables B6 to B8
        "sensitivity": sensitivity(R), "holdout_ensemble_families": ensemble_families(H["ensemble_families"]),             # Tables B9 and B10
        "refits": refits(R),                                                                                               # Table B13
    }


def confirmation(H):
    selected, c3, c4 = H["C1_C2_selected"], H["C3_nuke_height"][C3], H["C4_tuning_at_20"][C4]
    outcome = lambda r: "Met" if r["hi"] < 0 else "Not met"
    return table(["Check", "Result", "Rule", "Outcome"], "lrll", [
        ["C1. Selected gap at 100%", estimate(selected["s1"]), "Interval below zero", outcome(selected["s1"])],
        ["C2a. Selected gap at 20%", estimate(selected["s0.2"]), "None, reported only", ""],
        ["C2b. Change in the selected gap, 20% → 100%", estimate(selected["change"]), "None, reported only", ""],
        ["C3. Nuke, XGBoost at version 1.0 settings, 100%: with minus without height features", estimate(c3), "Interval below zero", outcome(c3)],
        ["C4. XGBoost with height features, 20%: tuned minus version 1.0 settings", estimate(c4), "Interval below zero", outcome(c4)],
    ])


def holdout(T, H):
    pairs = [(f"{FAMILIES[s]} − {FAMILIES[a]}", H["fixed"][f"{s}-{a}"]) for s in SETS for a in AGGREGATES]
    rows = [("**Selected pair**", H["C1_C2_selected"]), ("Selected pair, test period", T["selected_six_holdout_maps"]), *pairs,
            ("*Selected pair, v1.0 aggregate models*", H["v10_refit_selected"])]
    scales = ("s0.2", "s0.5", "s1", "change")
    return table(["Pair", "Gap at 20%", "Gap at 50%", "Gap at 100%", "Change, 20% → 100%"], "lrrrr",
                 [[name, *(estimate(r[k]) for k in scales)] for name, r in rows])


def sensitivity(R):
    rows = []
    for p, period in PERIODS.items():
        checks = [("None (as reported)", None, reported(R)[p]), *data_checks(R, p)]
        for i, (name, share, r) in enumerate(checks):
            rows.append(["" if i else period, name, percent(share) if share else "", *(estimate(r[k]) for k in GAPS)])
    return table(["Period", "Check", "States removed", "Gap at 20%", "Gap at 100%", "Change, 20% → 100%"], "llrrrr", rows)


def refits(R):
    rows = []
    for p, period in PERIODS.items():
        second, order = R.C["second_system"]["selected_gap"][p], R.C["mlp_order"]
        fits = [("As reported", reported(R)[p]), *((name, {g: second[g][k] for g in GAPS}) for k, name in REFITS.items()),
                *((name, order[k][p]["selected"]) for k, name in REPEATS.items())]
        rows += [["" if i else period, name, *(estimate(r[g]) for g in GAPS)] for i, (name, r) in enumerate(fits)]
    return table(["Period", "Aggregate models", "Gap at 20%", "Gap at 100%", "Change, 20% → 100%"], "llrrr", rows)


def holdout_by_map(H):
    models, selected = models_by_cell(H), H["per_map_selected"]
    return table(["Map", *FAMILIES.values(), "Selected gap, 100%", "Change, 20% → 100%"], "lrrrrrr",
                 [[NAMES[m], *(f"{models[(m, 1.0)][f]:.4f}" for f in FAMILIES), estimate(selected[m]["s1"]), estimate(selected[m]["change"])]
                  for m in HOLDOUT_MAPS])


def first_of_each(names):
    """A column in which a repeated name is left blank."""
    return [name if i == 0 or name != names[i - 1] else "" for i, name in enumerate(names)]


def breakdown(B):
    """The rows and their names are those of Figure 3."""
    test, later = B["test"]["breakdown"], B["holdout"]["breakdown"]["selected"]
    pairs = (test["selected"], test["set-xgboost"], test["set-mlp"], later)
    rows = []
    for group, names in GROUPS.items():
        rows.append([f"**{group.replace('equipment)', 'equipment, $)')}**", *[""] * 5])
        for name in names:
            key = f"{group}|{name}"
            label = "equipment unknown" if name == "unknown" else re.sub(r"(?<=\d)-(?=\d)", "–", name)
            rows.append([label, percent(test["selected"][key]["share_of_states"]), *(estimate(r[key]) for r in pairs)])
    return table(["Situation", "Share", "Selected gap", "Against XGBoost", "Against the MLP", "Later matches"], "lrrrrr", rows)


def disagreement(T):
    rows = []
    for threshold, r in T["disagreement"].items():
        closer = r["set_closer"]
        rows.append([f"≥ {float(threshold) * 100:.0f} points", f"{count(r['states'])} ({percent(r['share'])})", f"{r['set_ll']:.4f}",
                     f"{r['aggregate_ll']:.4f}", estimate(scaled(r["ll_difference"])),
                     f"{percent(closer['point'])} [{closer['lo'] * 100:.1f}, {closer['hi'] * 100:.1f}]"])
    return table(["Difference in forecast", "States", "Loss, set model", "Loss, aggregate model", "Difference in loss", "Set model closer"], "lrrrrr", rows)


def ensembles(T):
    maps, pe = first_of_each([NAMES[r["map"]] for r in T["ensembles"]]), T["pooled_ensemble"]
    rows = [[m, FAMILIES[r["family"]], f"{r['ensemble_ll']:.4f}", f"{r['individual_ll']:.4f}", f"{r['brier']:.4f}", f"{r['ece']:.4f}", f"{r['auc']:.3f}"]
            for m, r in zip(maps, T["ensembles"])]
    for name, model, side in (("**Seven maps**", "Selected aggregate model", "aggregate"), ("", "Selected set model", "set")):
        rows.append([name, model, f"{pe[f'll_{side}']:.4f}", f"{pe[f'mean_individual_ll_{side}']:.4f}", "–", "–", f"{pe[f'auc_{side}']:.3f}"])
    return table(["Map", "Model", "Ensemble loss", "Single-fit loss", "Brier", "ECE", "AUC"], "llrrrrr", rows)


def ensemble_families(E):
    """Each ensemble's pooled loss and its difference from each aggregate ensemble, where that comparison was made."""
    differences, rows = E["differences"], []
    for key, name in ENSEMBLES.items():
        pairs = [f"{key} minus {other}" for other in ("xgboost", "mlp", "xgboost+mlp")]
        rows.append([name, "8" if "+" in key else "4", f"{E['losses'][key]:.4f}", *(estimate(differences[p]) if p in differences else "" for p in pairs)])
    return table(["Ensemble", "Fits averaged", "Log loss", "Minus XGBoost", "Minus MLP", "Minus XGBoost + MLP"], "lrrrrr", rows)


# ------------------------------------------------------------------ checks behind the wording

def checks(R):
    yield from checks_situations(R)
    yield from checks_later_matches(R)
    yield from checks_sensitivity(R)
    yield from checks_practical_size(R)


def checks_situations(R):
    B, order = R.C["breakdowns"], R.C["mlp_order"]
    gaps = {p: B[p]["breakdown"]["selected"] for p in PERIODS}
    contrast = {p: B[p]["contrasts"]["selected"] for p in PERIODS}
    repeats = {(k, p): order[k][p]["situations"] for k in REPEATS for p in PERIODS}
    yield set(SITUATIONS) == set(gaps["test"]), "Table B6 has every situation of the result file"
    yield all(r["lo"] is not None for r in gaps["test"].values()), "Table B6: every situation has an interval"
    first = {r["slice"]: r["states"] for r in R.read("results/breakdown/breakdown.json")["slices"]}                 # version 1.0
    now = {key.split("|")[1]: r["states"] for key, r in gaps["test"].items()}
    added, stored_zero = "post-plant, at least two players alive", R.C["quality_flags"]["flags"]["equipment_stored_as_zero"]["test"]["states"]
    yield set(now) - set(first) == {added} and set(first) <= set(now) and "Bomb phase|" + added in R.T["breakdown"], \
        "Table B6, caption: the situations of version 1.0 and one row, which version 1.1 added"
    yield {k for k in first if now[k] != first[k]} == {"within 3k", "unknown"} and first["within 3k"] - now["within 3k"] == now["unknown"] - first["unknown"] <= stored_zero, \
        "Table B6, caption: only the treatment of stored zeros moved states between the situations of version 1.0"
    shown = [(pair, key, end) for pair, rows in (*((q, B["test"]["breakdown"][q]) for q in ("selected", "set-xgboost", "set-mlp")), ("later", gaps["holdout"]))
             for key in SITUATIONS for end in ("lo", "hi") if signed(rows[key][end]) == "0.00"]
    yield shown == [("set-mlp", "Time since freeze end|15-30 s", "hi")] and B["test"]["breakdown"]["set-mlp"]["Time since freeze end|15-30 s"]["hi"] > 0, "Table B6, caption: one end is shown as 0.00 and is above zero"

    for p in PERIODS:
        order_of = lambda group: sorted((k for k in gaps[p] if k.startswith(group + "|")), key=lambda k: gaps[p][k]["point"])
        yield set(order_of("Time since freeze end")[:2]) == {"Time since freeze end|45-60 s", "Time since freeze end|60-90 s"}, f"5.5: {p}: the largest advantages by time are in the middle of the round"
    for key in CLEAREST:
        for p in PERIODS:
            for pair in ("selected", "set-xgboost", "set-mlp"):
                yield B[p]["breakdown"][pair][key]["hi"] < 0, f"5.5: {key}, {p}, {pair}: interval below zero"
        yield all(r["gaps"][key]["hi"] < 0 for r in repeats.values()), f"5.5: {key}, interval below zero with the reshuffled MLP fits"
    yield min(gaps["test"], key=lambda k: gaps["test"][k]["point"]) == T_RICHER, "5.5: the largest selected gap is where T is much the richer side"
    yield gaps["test"][T_RICHER]["hi"] < 0 < gaps["holdout"][T_RICHER]["hi"], "5.5: T richer, below zero on the test period and not on the later matches"
    yield [repeats[k, "holdout"]["gaps"][T_RICHER]["hi"] < 0 for k in REPEATS] == [False, True], "5.5: T richer, detected on the later matches with only one of the two sets of reshuffled MLP fits"

    early = [gaps[p][FIRST_15] for p in PERIODS] + [r["gaps"][FIRST_15] for r in repeats.values()]
    yield all(r["hi"] > 0 for r in early), "5.5: no advantage in the first 15 s on either period, with any set of MLP fits"
    yield gaps["holdout"][FIRST_15]["lo"] > 0, "5.5: the reported aggregate models are ahead in the first 15 s on the later matches"
    yield not excludes_zero(gaps["test"][PISTOL]) and gaps["holdout"][PISTOL]["lo"] > 0, "5.5: the same in pistol rounds, no advantage on the test period and the aggregate models ahead on the later matches"
    yield {k for k, r in gaps["holdout"].items() if r["lo"] > 0} == {FIRST_15, PISTOL, ONE_ALIVE}, "5.5: the text names every situation in which the aggregate models are ahead on the later matches"
    for s in SETS:
        for p in PERIODS:
            space = B[p]["breakdown"][f"{s}-{s}_nospace"]
            yield not excludes_zero(space[FIRST_15]), f"5.5: no gain from player positions in the first 15 s ({s}, {p})"
            yield space["Time since freeze end|60-90 s"]["hi"] < 0, f"5.5: player positions lower the loss between 60 and 90 s ({s}, {p})"
    neural = {p: B[p]["breakdown"]["mlp-xgboost"] for p in PERIODS}
    yield all(neural[p][FIRST_15]["lo"] > 0 for p in PERIODS), "Table B6, caption: the reported MLP fits are behind XGBoost in the first 15 s on both periods"
    against_mlp = [B[p]["breakdown"]["set-mlp"][FIRST_15] for p in PERIODS]
    yield against_mlp[0]["hi"] < 0 and not excludes_zero(against_mlp[1]), "5.5: in the first 15 s ahead of the reported MLP fits on the test period, but not detectably on the later matches"

    yield [excludes_zero(contrast[p][PLANT]) for p in PERIODS] == [True, False], "5.5: before and after the plant differ on the test period only"
    yield [key for key, r in repeats.items() if excludes_zero(r["contrasts"][PLANT])] == [("second_draw", "holdout")], "5.5: with the reshuffled MLP fits a difference in only one of four cases, on the later matches"
    yield not any(excludes_zero(c[PLANT_TWO]) for c in (*contrast.values(), *(r["contrasts"] for r in repeats.values()))), "5.5: without the states with one player alive no difference in the reported fits or in either MLP repeat, on both periods"
    one = B["test"]["one_player_alive"]
    yield one["states"] == one["ct_player_alive"] == one["after_a_plant"], "5.5: with one player alive it is always a CT player after a plant"
    against = [k for k in B["test"]["breakdown"] if k.startswith("set-")]
    yield sorted(against) == ["set-mlp", "set-xgboost"] and B["note"].startswith("Post hoc") and "set-mlp" not in R.T["breakdown"], "Table B6, caption: the columns against XGBoost and the MLP are post hoc"
    yield all(gaps[p][ONE_ALIVE]["lo"] > 0 for p in PERIODS), "5.5: the set model is worse with one player alive on both periods"
    yield all(neural[p][ONE_ALIVE]["lo"] > 10 for p in PERIODS), "5.5: with one player alive the MLP is far behind XGBoost, on both periods"
    alone = [r["gaps"][ONE_ALIVE] for r in repeats.values()]
    yield all(r["point"] > 0 for r in alone) and sum(not excludes_zero(r) for r in alone) == 1, "5.5: one player alive, worse in every repeat, and one of four intervals includes zero"
    yield -0.05 < min(r["lo"] for r in alone) < 0, "5.5: one player alive, that interval just includes zero"
    yield gaps["test"][TWO_THREE]["lo"] > 0 and not excludes_zero(gaps["holdout"][TWO_THREE]), "5.5: two or three alive, worse on the test period only"
    yield not any(excludes_zero(r["gaps"][TWO_THREE]) for r in repeats.values()), "5.5: two or three alive, no difference detected with the reshuffled MLP fits"
    yield [k for k, r in gaps["test"].items() if r["lo"] > 0] == [TWO_THREE, ONE_ALIVE], "Figure 3, alternative text: two situations above zero"


def checks_later_matches(R):
    T, H = R.T, R.H
    selected, fixed = H["C1_C2_selected"], H["fixed"]
    yield selected["s1"]["hi"] < 0 and H["C3_nuke_height"][C3]["hi"] < 0 and H["C4_tuning_at_20"][C4]["hi"] < 0, "5.6: C1, C3 and C4 met"
    yield selected["s1"]["point"] > T["selected_six_holdout_maps"]["s1"]["point"], "5.6: smaller than on the same maps of the test period"
    yield excludes_zero(T["selected_six_holdout_maps"]["s1"]) is False, "5.6: the interval of the same six maps on the test period includes zero"
    yield not excludes_zero(selected["change"]), "5.6: no change of the selected gap is detected"
    yield all(abs(R.C["mlp_order"][k]["holdout"]["selected"]["change"]["point"]) < 0.25 * selected["change"]["point"] for k in REPEATS), "5.6: the change is much smaller with the reshuffled MLP fits"
    for s in SETS:
        yield fixed[f"{s}-xgboost"]["change"]["lo"] > 0, f"5.6: narrowing against XGBoost ({s})"
        yield not excludes_zero(fixed[f"{s}-mlp"]["change"]), f"5.6: no narrowing detected against the MLP ({s})"
    repeats = [R.C["mlp_order"][k]["holdout"]["fixed"] for k in REPEATS]
    yield all(not excludes_zero(r["settransformer-mlp"]["s0.2"]) for r in repeats), "Table 7, caption: Set Transformer against the MLP at 20%, both sets"
    yield [excludes_zero(r["deepsets-mlp"]["s0.2"]) for r in repeats] == [False, True], "Table 7, caption: Deep Sets against the MLP at 20%, one set"
    yield sum(r["s1"]["hi"] < 0 for r in H["per_map_selected"].values()) == 1, "5.6: a single map has an interval below zero"
    by_map = [H["per_map_selected"], *(R.C["mlp_order"][k]["holdout"]["per_map_selected"] for k in REPEATS)]
    yield [{m for m in HOLDOUT_MAPS if maps[m]["s1"]["hi"] < 0} for maps in by_map] == [{"de_ancient"}, {"de_ancient", "de_anubis"}, {"de_ancient", "de_anubis", "de_nuke"}], \
        "Table B8, caption: with the reshuffled MLP fits also Anubis in both sets and Nuke in the second"
    yield not any(excludes_zero(maps[m]["change"]) for maps in by_map for m in HOLDOUT_MAPS), "Table B8, caption: no change on any map in the reported fits or in either repeat"
    mean = lambda m, k, f, loss: sum(float(r[loss]) for r in R.fits if (r["map"], float(r["scale"]), r["family"], r["settings"]) == (m, k, f, "tuned")) / 4
    on_test = {(r["map"], r["scale"]): r for r in T["models"]}
    yield all(abs(mean(r["map"], r["scale"], f, "holdout_log_loss") - r[f]) + abs(mean(r["map"], r["scale"], f, "test_log_loss") - on_test[r["map"], r["scale"]][f]["test"]) < 1e-9
              for r in H["models"] for f in AGGREGATES), "Tables 6 and 7, captions: the two periods score the same aggregate fits, each with one loss per period"
    archived = {(r["map"], r["scale"], r["model"]): r["mean_log_loss"] for r in R.read("results/holdout/holdout_results.json")["holdout_model_table"]}
    yield all(abs(archived[r["map"], r["scale"], s] - r[s]) < 1e-9 for r in H["models"] for s in SETS), "Table 6, caption: the losses of the set models on the later matches are those of version 1.0"
    first_computed = (R.C.path.parent / "v1_1" / "pre_holdout_state.txt").read_text(encoding="utf-8")
    results_then = hashlib.sha256((R.C.path.parent / "v1_1" / "results_test.json").read_bytes()).hexdigest()
    yield "first computed (29 November 2026" in first_computed and f"{results_then}  results_test.json" in first_computed, \
        "Table 6, caption: the date of the first holdout comparisons, and the file of test-period results has the hash that it had then"
    copies = R.C["exclusions"]["holdout"]["exclusions"]["duplicate_copy"]
    yield copies["removed_recordings"] == 3 and copies["s1"]["hi"] < 0, "5.6: three copies, and the interval without them is below zero"
    first = sorted(r["first_partition"] for r in R.C["quality_flags"]["duplicates"]["pairs"] if r["second_partition"] == "holdout")
    yield first == ["holdout", "test", "test"], "5.6: two copies of test-period recordings and one within the holdout"
    test, later = T["selected_six_holdout_maps"], selected
    yield all(test[k]["lo"] < later[k]["hi"] and later[k]["lo"] < test[k]["hi"] for k in ("s0.2", "s0.5", "s1")), "Figure 4, alternative text: intervals overlap"
    yield all(r["s0.2"]["point"] < r["s1"]["point"] < 0 for r in (test, later)), "Figure 4, alternative text: closer to zero at 100% than at 20%"


def checks_sensitivity(R):
    second, order, pairing = R.C["second_system"]["selected_gap"], R.C["mlp_order"], R.C["contrasts"]["seed_pairing"]
    crossing = {p: sum(not excludes_zero(second[p]["s1"][k]) for k in REFITS) for p in PERIODS}
    yield crossing == {"test": 1, "holdout": 2}, "5.7: one refit includes zero on the test period and two on the later matches"
    ends = {p: [second[p]["s1"][k] for k in REFITS] for p in PERIODS}
    near = lambda rows: sum(abs(r["hi"]) < 3 * r["end_monte_carlo_se"] for r in rows)               # the limit given in second_system.json
    yield [near(ends[p]) for p in PERIODS] == [2, 0], "Notes to Table B13: upper ends that can change side when the bootstrap is drawn again, seeds paired"
    yield [near(r["order_free"] for r in ends[p]) for p in PERIODS] == [0, 1], "Notes to Table B13: the same without pairing, so three over both kinds of interval"
    yield sum(signed(r["hi"]) == "0.00" for p in PERIODS for r in ends[p]) == 1 and signed(second["test"]["s1"]["b"]["hi"]) == "0.00" and second["test"]["s1"]["b"]["hi"] < 0, "Table B13, caption: one upper end is shown as 0.00 and is below zero"
    free = {p: [excludes_zero(second[p]["s1"][k]["order_free"]) for k in ("reported", *REFITS)] for p in PERIODS}
    yield all(free["test"]) and free["holdout"][0] and sum(free["holdout"]) == 3, "5.7: without pairing the interval includes zero in one refit only, on the later matches"
    for p in PERIODS:
        for k in REPEATS:
            yield order[k][p]["selected"]["s1"]["hi"] < 0, f"5.7: {k}, {p}: full-scale interval below zero"
    yield not any(excludes_zero(order["mlp_loss_change"][p]["s1"]["same order refitted here minus reported"]) for p in PERIODS), "Notes to Table B13: the second system alone does not detectably change the loss of the MLP, on either period"
    alone = [order["mlp_loss_change"][p]["s1"]["new order minus same order, reported settings"] for p in PERIODS]
    yield not any(excludes_zero(r) for r in alone), "Notes to Table B13: no effect of the new order alone is detected, on either period"
    steps = {(k, p): order["selected_gap_steps"][k][p]["s1"] for k in REPEATS for p in PERIODS}
    changed = {key: [r for r in s["by_map"] if r["new_choice"] != r["reported_choice"]] for key, s in steps.items()}
    yield all(r["new_choice"] == "mlp" for rows in changed.values() for r in rows), "5.7 and the notes to Table B13: every changed selection is from XGBoost to the MLP"
    yield {len(rows) for rows in changed.values()} == {2, 3}, "Notes to Table B13: the MLP is selected on two or three further maps"
    above = [(k, p) for k, p in steps if abs(order[k][p]["selected"]["s1"]["point"]) > abs(reported(R)[p]["s1"]["point"])]
    yield above == [("repeated", "holdout"), ("second_draw", "test"), ("second_draw", "holdout")], "5.7: three of the four values are above the reported ones"
    for k, p in above:
        yield sum(r["loss"]["mlp_new"] > r["loss"]["xgboost"] for r in changed[k, p]) > len(changed[k, p]) / 2, f"Notes to Table B13: {k}, {p}: XGBoost has the lower loss on most of the maps on which the MLP is newly chosen"
    kept = {key: s["pooled"]["new fits, reported choice"] for key, s in steps.items()}
    yield all(abs(kept[k, "test"]["point"]) <= abs(reported(R)["test"]["s1"]["point"]) and kept[k, "test"]["hi"] < 0 for k in REPEATS), "5.7: larger only because of the selection, as with the families selected as reported the advantage on the test period is no larger"
    yield all(abs(kept[k, "holdout"][e] - reported(R)["holdout"]["s1"][e]) < 1e-9 for k in REPEATS for e in ("point", "lo", "hi")), "5.7: and unchanged on the later matches with the families selected as reported"
    for (k, p), s in steps.items():
        chosen = [r["map"] for r in s["by_map"] if r["reported_choice"] == "mlp"]
        yield chosen == (["de_overpass"] if p == "test" else []), f"5.7: {k}, {p}: the reported choice is XGBoost on every map but Overpass"

    change = lambda p: [reported(R)[p]["change"], *(second[p]["change"][k] for k in REFITS), *(order[k][p]["selected"]["change"] for k in REPEATS)]
    yield not any(excludes_zero(r) for r in change("test")), "5.7: no set of fits gives a detectable change on the test period"
    yield [excludes_zero(r) for r in change("holdout")] == [False, False, True, True, False, False], "5.7: the change on the later matches, two refits exclude zero"
    weighted = R.C["contrasts"]["weighted_rows"]
    yield not any(excludes_zero(r["order_free"]) for r in (*(second["holdout"]["change"][k] for k in REFITS), *(r["change"] for r in weighted["holdout"].values()))), "5.7: without pairing the change on the later matches includes zero in every refit, with rounds weighted equally and without any group of rounds"
    yield max(r["point"] for r in change("holdout")[4:]) < min(r["point"] for r in change("holdout")[:4]), "5.7: smaller changes with the reshuffled MLP fits"
    left_out = {p: {m: r["change"] for m, r in R.C["contrasts"][p]["without_one_map"].items()} for p in PERIODS}
    detected = lambda p, form: [m for m, r in left_out[p].items() if form(r)["lo"] > 0]
    yield sorted(detected("holdout", lambda r: r)) == ["de_mirage", "de_nuke"], "5.7: with one map left out the change on the later matches lies above zero for Mirage and Nuke only"
    yield detected("holdout", lambda r: r["order_free"]) == ["de_nuke"], "5.7: without pairing only when Nuke is left out"
    yield not excludes_zero(second["holdout"]["change"]["reported"]["order_free"]), "5.7: the reported change includes zero without pairing as well"
    yield not any(excludes_zero(form) for r in left_out["test"].values() for form in (r, r["order_free"])), "5.7: on the test period no change is detected with any map left out"
    points = {p: [second[p]["s1"][k]["point"] - reported(R)[p]["s1"]["point"] for k in REFITS] for p in PERIODS}
    yield max(abs(d) for p in PERIODS for d in points[p]) < 0.1, "5.7: the refits stay close to the reported advantages, none moves them by 0.1"

    rows = {p: data_checks(R, p) for p in PERIODS}
    yield all(len(rows[p]) == 4 for p in PERIODS), "5.7: Table B9 has four checks on each period"
    yield all(r["s1"]["hi"] < 0 for p in PERIODS for _, _, r in rows[p]), "5.7: the full-scale interval is below zero in every row of Table B9"
    for p in PERIODS:
        for (name, _, r), key in zip(rows[p], ("round_weighted", "last_10s", "plant_flag_missing", "any_flag")):
            free = weighted[p][key]["s1"]
            yield all(abs(free[e] - r["s1"][e]) < 1e-6 for e in ("point", "lo", "hi")) and free["order_free"]["hi"] < 0, f"5.7: {p}, {name}: below zero without pairing as well"
    points = [r["point"] for p in PERIODS for r in (*ends[p], *(order[k][p]["selected"]["s1"] for k in REPEATS), *(r["s1"] for _, _, r in rows[p]))]
    yield len(points) == 18 and max(points) < 0, "5.7: no refit, repeat or data check reverses the full-scale advantage (Tables B9 and B13)"
    clear = [(p, name) for p in PERIODS for name, _, r in rows[p] if excludes_zero(r["change"])]
    yield clear == [("holdout", "Every round weighted equally")], "5.7: the only change in Table B9 whose interval excludes zero"
    above = {p: [k for k, r in (*R.C["exclusions"][p]["exclusions"].items(), *weighted[p].items()) if excludes_zero(r["change"])] for p in PERIODS}
    yield above["test"] == [] and sorted(set(above["holdout"])) == ["duplicate_copy", "round_weighted"], "5.7: of all groups of rounds left out, only the copies move the change on the later matches above zero"
    copies = R.C["exclusions"]["holdout"]["exclusions"]["duplicate_copy"]["change"]
    yield 0 < copies["lo"] < 3 * second["holdout"]["change"]["reported"]["end_monte_carlo_se"], "5.7 and the notes to Table B9: without the three copies the change just excludes zero, and another resampling could move its lower end across"
    yield not any(excludes_zero(order[k]["holdout"]["round_weighted"]["change"]) for k in REPEATS), "5.7: it includes zero with the reshuffled MLP fits"
    decided = R.C["exclusions"]["last_10s_after_the_decision"]["after_a_defusal"]
    yield decided["removed_states"] > 0.9 * decided["states"], "Table B9, caption: nearly all states after a defusal are removed"
    yield pairing["test"]["share_including_zero"] < 0.05 and pairing["holdout"]["share_including_zero"] > 0.2, "5.7: the pairing matters more on the later matches"


def checks_practical_size(R):
    T, H = R.T, R.H
    pe, states, order = T["pooled_ensemble"], T["disagreement"]["0.10"], R.C["mlp_order"]
    E = {p: r["ensemble_families"]["differences"] for p, r in (("test", T), ("holdout", H))}
    seeds = R.C["ensemble_seeds"]
    yield pe["ll_difference"]["hi"] < 0 and abs(pe["ll_difference"]["point"]) > abs(T["selected"]["s1"]["point"]), "6: the advantage is larger between ensembles than between single fits"
    yield max(abs(pe[f"{k}_set"] - pe[f"{k}_aggregate"]) for k in ("auc", "accuracy")) < 0.005, "6: the two selected ensembles are close on average"
    yield E["test"]["mlp minus xgboost"]["hi"] < 0 and E["holdout"]["mlp minus xgboost"]["hi"] < 0, "6: the MLP ensemble has a lower loss than the XGBoost ensemble"
    gain = {side: pe[f"mean_individual_ll_{side}"] - pe[f"ll_{side}"] for side in ("set", "aggregate")}
    yield gain["set"] > 3 * gain["aggregate"], "6: averaging lowers the loss of the set models far more"
    gaps = R.C["contrasts"]["test"]["ensembles"]["gaps"]
    yield not any("selected" in k for k in T["ensemble_families"]["differences"]) and list(T["disagreement"]) == ["0.05", "0.10", "0.20"], "4.5: version 1.1 compares neither selected ensemble with the MLP ensemble"
    yield gaps["selected set minus mlp"]["hi"] < 0, "6: ahead of the MLP ensemble"
    yield all(E[p][EIGHT]["hi"] < 0 for p in PERIODS), "6: ahead between ensembles of eight fits, match resampling, both periods"
    with_seeds = {p: seeds["differences"]["reported"][p][EIGHT]["by_map"] for p in PERIODS}
    yield with_seeds["test"]["hi"] < 0 < with_seeds["holdout"]["hi"], "6: with seed variation it excludes zero on the test period only"
    yield not any(seeds["forms_disagree"]["reported"].values()), "6: the forms of that interval agree about zero for the reported fits"
    for k in REPEATS:
        for p in PERIODS:
            now, best = seeds["differences"][k][p][EIGHT], seeds["selected_ensembles"]["differences"][k][p][SELECTED]
            yield abs(now["point"]) < abs(E[p][EIGHT]["point"]), f"6: {k}, {p}: smaller with the reshuffled MLP fits"
            yield abs(now["point"]) < 0.5 * abs(best["point"]), f"6: {k}, {p}: with the reshuffled MLP fits too, much smaller than between the selected ensembles"
    ends = [seeds["differences"][k]["test"][EIGHT]["by_map"]["hi"] for k in REPEATS]
    yield -0.1 < ends[0] < 0 < ends[1], "6: with the reshuffled MLP fits and seed variation, the interval of the advantage on the test period stays only just above zero in one set and includes zero in the other"
    for p in PERIODS:
        with_seeds, now_zero = seeds["differences"]["reported"][p], {"test": "settransformer minus xgboost+mlp", "holdout": EIGHT}[p]
        yield all(abs(with_seeds[k][e] - E[p][k][e]) < 1e-6 for k in E[p] for e in ("point", "lo", "hi")), f"Table 9, caption: {p}: the same differences"
        yield [k for k, r in E[p].items() if excludes_zero(r) and not excludes_zero(with_seeds[k]["by_map"])] == [now_zero], f"Table 9, caption: {p}: one interval includes zero with seed variation"
    both = seeds["selected_ensembles"]["differences"]["reported"]["test"]
    yield all(both[k]["by_map"]["hi"] < 0 for k in (SELECTED, "selected set minus mlp")), "Table 9, caption: the two advantages of the selected set ensemble exclude zero with seed variation"
    for name, r in seeds["selected_ensembles"]["differences"].items():
        for p in PERIODS:
            yield abs(r[p]["selected set minus xgboost+mlp"]["point"]) < 0.5 * abs(r[p][SELECTED]["point"]), f"6: {name}, {p}: also much smaller with the selected set ensemble on its side"

    ece = {(r["map"], r["role"]): r["ece"] for r in T["ensembles"]}
    lower = {m: min(("aggregate", "set"), key=lambda role: ece[m, role]) for m, _ in ece}
    yield set(lower.values()) == {"aggregate", "set"}, "Table 8, caption: which of the two ensembles has the lower calibration error differs between maps"
    yield not any(k.startswith(("brier", "ece")) for k in pe), "Table 8, caption: no Brier score and no calibration error for the seven maps pooled"

    apart = R.C["contrasts"]["test"]["disagreement"]
    share = {k: apart[k]["share_of_states"] for k in ("selected set against selected aggregate", "mlp against xgboost", "selected set against mlp")}
    yield share["mlp against xgboost"] > 3 * share["selected set against mlp"], "6: most of the disagreement lies between trees and neural networks"
    yield share["selected set against mlp"] < 0.5 * share["selected set against selected aggregate"], "6: the set model and the MLP differ far less often"
    yield states["ll_difference"]["hi"] < 0, "6: lower loss where the two disagree by ten points"
    for k in REPEATS:
        r = order[k]["test"]["selected_ensembles"]["disagreement"]["0.10"]
        yield r["ll_difference"]["hi"] < 0 and abs(r["set_closer"]["point"] - 0.5) < 0.02, f"6: {k}: the same with the reshuffled MLP fits"
        yield r["share"] < states["share"], f"6 and Table B7, caption: {k}: fewer disagreements with the reshuffled MLP fits"
    yield states["set_closer"]["lo"] < 0.5 < states["set_closer"]["hi"] and abs(states["set_closer"]["point"] - 0.5) < 0.02, "6: the set model is closer in about half of these states"
    away = {p: R.C["reference_models"][p]["minus_selected_aggregate"] for p in PERIODS}
    for name, part in (("logistic_regression", 10), ("win_rate_table", 50)):
        yield all(abs(reported(R)[p]["s1"]["point"]) < away[p][name]["s1"]["point"] / part for p in PERIODS), f"6: the lead of the selected aggregate model over {name} is more than {part} times the advantage"

    planted, unplanted = R.C["figure5_timelines"]["rounds"]
    yield (planted["winner"], planted["win_reason"], unplanted["winner"], unplanted["win_reason"]) == ("T", "bomb_exploded", "CT", "t_killed"), "Figure 5, caption: how the two rounds ended"
    at = planted["planted"].index(True)
    alive = list(zip(planted["ct_alive"], planted["t_alive"]))
    first = next(i for i, (ct, _) in enumerate(alive) if ct < 5)
    yield not any(unplanted["planted"]) and alive[first - 1:first + 1] == [(5, 5), (4, 5)] and alive[at - 1:at + 1] == [(4, 5), (1, 4)], "6 and Figure 5: a CT player dies, and three more by the first state after the plant"
    for model in ("p_aggregate", "p_set"):
        p = planted[model]
        yield p[at] < 0.01 and max(p) < 0.2, f"Figure 5, alternative text: {model} stays low and falls almost to zero at the first state after the plant"
        yield unplanted[model][0] > 0.8 and unplanted[model][-1] > 0.99, f"Figure 5, alternative text: {model} begins high and ends close to one"
    yield max(abs(a - s) for r in (planted, unplanted) for a, s in zip(r["p_aggregate"], r["p_set"])) < 0.07, "6 and Figure 5: the two models move together"
