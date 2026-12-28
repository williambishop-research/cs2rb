"""Section 4 and Appendices C and D: the experimental design, the model settings and the version history.

The values that start with "v10_" are the numbers that version 1.0 printed, read from its own result files.
"""
import functools
import importlib.util
import re
from pathlib import Path

from paper_format import MAPS, NAMES, advantage, estimate, excludes_zero, listing, magnitude, percent, plain, scaled, signed, word

SETS = ("deepsets", "settransformer")
SCALES = ("s0.2", "s0.5", "s1")
REPEATS = ("repeated", "second_draw")                    # the two sets of reshuffled MLP fits in mlp_order.json
FIRST_15, T_RICHER = "Time since freeze end|0-15 s", "Economy (freeze-end equipment)|T richer by 10k+"
PISTOL = "Economy (freeze-end equipment)|pistol round"


# ------------------------------------------------------------------ version 1.0 and the review, from their result files

def published(rows, **wanted):
    """The one row of a version 1.0 result list with these entries, in 10⁻³ log loss. Those files give the interval as lo95 and hi95."""
    found = [r for r in rows if all(r.get(k) == v for k, v in wanted.items())]
    assert len(found) == 1, f"{len(found)} rows of version 1.0 fit {wanted}"
    return scaled({"point": found[0].get("point", found[0].get("gap")), "lo": found[0]["lo95"], "hi": found[0]["hi95"]})


def version_1_0(R):
    test, holdout = R.V["contrasts"], R.read("results/holdout/holdout_results.json")["holdout_contrasts"]
    robustness = R.read("results/robustness/robustness_results.json")
    slices = R.read("results/breakdown/breakdown.json")["slices"]
    pair = dict(comparison="validation_selected_tracks")
    pooled, six = dict(pair, map="pooled_seven_maps"), dict(pair, map="pooled_six_maps")
    full, change = dict(estimand="gap", scale=1.0), dict(estimand="endpoint_change")
    return {
        "full": published(test, **pooled, **full),
        "change": published(test, **pooled, **change),
        "nuke": published(test, **pair, map="de_nuke", **full),
        "nuke_change": published(test, **pair, map="de_nuke", **change),
        "holdout_full": published(holdout, **six, **full),
        "holdout_change": published(holdout, **six, **change),
        "tuned": published(robustness["tuned_baselines"]["pooled"], contrast="selected_set_minus_better_tuned"),
        "one_alive": published(slices, dimension="alive_total", slice="1"),
        "t_richer": published(slices, dimension="economy", slice="T richer by 10k+"),
        "eight_nine": published(slices, dimension="alive_total", slice="8-9"),
        "pistol": published(slices, dimension="economy", slice="pistol round"),
        "round_weighted": published(R.V["round_weighted_pooled_sensitivity"], comparison="validation_selected_tracks", **full),
        "round_weighted_change": published(R.V["round_weighted_pooled_sensitivity"], comparison="validation_selected_tracks", **change),
    }


def v10_maps_ahead(rows):
    """The maps on which the interval of the full-scale selected gap was below zero in version 1.0."""
    gaps = {r["map"]: r["hi95"] for r in rows if (r["comparison"], r["estimand"], r.get("scale")) == ("validation_selected_tracks", "gap", 1.0)}
    return listing([NAMES[m] for m in MAPS if m in gaps and gaps[m] < 0])


def v10_selected(R, scale, family):
    """The number of maps on which version 1.0 selected this aggregate family."""
    return sum(r["aggregate"] == family for r in R.V["contrasts"] if r["map"] in MAPS
               and (r["comparison"], r["estimand"], r.get("scale")) == ("validation_selected_tracks", "gap", scale))


def v10_xgboost_minus_mlp(R):
    """XGBoost minus the MLP at full scale in version 1.0, by map."""
    loss = {(r["map"], r["model"]): r["test_mean_individual_log_loss"] * 1e3 for r in R.V["model_table"] if r["scale"] == 1.0}
    return [loss[m, "xgboost"] - loss[m, "mlp"] for m in MAPS]


def v10_disagreement(R):
    return next(r for r in R.read("results/breakdown/breakdown.json")["disagreement"] if r["threshold"] == 0.1)


def v10_without_interval(R):
    """The changes of both set models against XGBoost, and their leads over the MLP without player positions, in version 1.0."""
    ablation = R.read("results/robustness/robustness_results.json")["spatial_ablation"]["pooled"]
    return ([published(R.V["contrasts"], comparison=f"{s}_minus_xgboost", map="pooled_seven_maps", estimand="endpoint_change")["point"] for s in SETS],
            [published(ablation, contrast=f"{s}_nospace_minus_mlp_s1")["point"] for s in SETS])


def review_gap(R):
    """The full-scale gap that the review of November 2026 had obtained with height features and XGBoost tuned at each scale."""
    rows = [r for t in R.read("benchmark/v1_1/review_controls/results.json")["tables"] if t["n_states"] == R.T["counts"]["test_states"]
            for r in t["rows"] if r["contrast"] == "Selected set - validation-selected of {XGB tuned +height, MLP +height}"]
    points = {round(r["point"], 6) for r in rows}
    assert len(points) == 1, f"the review gives {len(points)} values for this comparison"
    return rows[0]["point"]


def nuke_share(R, nuke_gap, pooled_gap):
    """The share of Nuke in a pooled full-scale gap."""
    states = next(r["n_test_states"] for r in R.T["models"] if r["map"] == "de_nuke" and r["scale"] == 1.0)
    return nuke_gap * states / (pooled_gap * R.T["counts"]["test_states"])


def refit_gaps(R, period, key="s1"):
    """The selected gap with each set of aggregate models fitted again on the second system."""
    gaps = R.C["second_system"]["selected_gap"][period][key]
    return [gaps[k] for k in ("a", "b", "c")]


def between(gaps, form=magnitude):
    points = [g["point"] for g in gaps]
    ends = sorted((min(points, key=abs), max(points, key=abs)), key=abs)
    return " to ".join(form(p) for p in ends)


def with_zero(gaps):
    return sum(not excludes_zero(g) for g in gaps)


# ------------------------------------------------------------------ the check that does not depend on the pairing of the seeds

def printed_intervals(R):
    """The different intervals of Tables 3, 4, 5 and 7, read from the tables themselves, so that the count follows any change in them."""
    text = ""
    for module, names in (("results_a", ("steps", "scaling", "ablation")), ("results_b", ("holdout",))):
        spec = importlib.util.spec_from_file_location(f"tables_of_{module}", Path(__file__).with_name(f"{module}.py"))
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        made = source.tables(R)
        text += "\n".join(made[name] for name in names)
    return list(dict.fromkeys(re.findall(r"[+−]?\d+\.\d\d \[[^\]]+\]", text)))


def order_free_forms(R):
    """The same estimates in the form that does not depend on the pairing of the seeds, by the interval as the tables print it."""
    forms = {estimate(r["v1_1"]): r for r in R.C["contrasts"]["seed_order_free"]["intervals"].values()}

    def collect(node):
        if isinstance(node.get("order_free"), dict):
            forms.setdefault(estimate(node), node["order_free"])
        else:
            for part in node.values():
                if isinstance(part, dict):
                    collect(part)

    collect(R.C["no_space"]["change"])
    collect(R.C["no_space"]["change_against_fixed_aggregate"])
    return forms


@functools.lru_cache
def order_free_count(R):
    """How many intervals the four tables print, how many of them the check covers, and those that include zero in one form only."""
    printed, forms = printed_intervals(R), order_free_forms(R)
    covered = [text for text in printed if text in forms]
    return {"printed": len(printed), "covered": len(covered), "moved": {text for text in covered if forms[text]["changes_side"]},
            "not_covered": [text for text in printed if text not in forms]}


# ------------------------------------------------------------------ named values

def values(R):
    old, x = version_1_0(R), {}
    contrasts, mlp, flags = R.C["contrasts"], R.C["mlp_order"], R.C["quality_flags"]

    # 4.3
    validation = [r["partitions"]["validation"]["matches_after"] for r in R.D["build_report"]["maps"].values()]
    x["validation_min"], x["validation_max"] = str(min(validation)), str(max(validation))

    # 4.4
    form = order_free_count(R)
    x["order_free_covered"], x["order_free_printed"], x["order_free_moved"] = str(form["covered"]), str(form["printed"]), word(len(form["moved"]))

    # 4.5
    x["v10_full_point"], x["v10_tuned"] = magnitude(old["full"]["point"]), advantage(old["tuned"])
    x["review_gap"] = signed(review_gap(R))

    # Appendix C
    grid = contrasts["tuning_grid"]
    x["cells"], x["aggregate_fits"] = str(grid["cells"]), str(len(R.fits))
    for name in ("3", "4", "5"):
        x[f"depth_{name}_cells"] = word(grid["xgboost max_depth"]["chosen"][name])
    x["low_rate_cells"] = word(grid["xgboost learning_rate"]["at_lowest_value"])
    x["high_weight_cells"] = word(grid["xgboost min_child_weight"]["at_highest_value"])
    x["widest_cells"] = word(grid["mlp hidden"]["at_highest_value"])
    x["high_penalty_cells"] = word(grid["mlp alpha"]["at_highest_value"])
    x["widest_cells_repeated"] = word(mlp["settings"]["width_counts"]["repeated"]["256"])
    refits = R.C["data_facts"]["refit_agreement"]
    x["refit_gaps"] = listing([signed(refits["test"]["selected pair"][s]["refit_v1.1"]) for s in SCALES])
    x["published_gaps"] = listing([signed(refits["test"]["selected pair"][s]["published_v1.0"]) for s in SCALES])

    # Appendix D
    for name in ("full", "holdout_full", "one_alive"):
        turned = old[name] if name == "one_alive" else {"point": -old[name]["point"], "lo": -old[name]["hi"], "hi": -old[name]["lo"]}
        digits = 1 if name == "one_alive" else 2
        x[f"v10_{name}"] = f"{turned['point']:.{digits}f} ({turned['lo']:.{digits}f} to {turned['hi']:.{digits}f})"
    x["v10_nuke"], x["v10_t_richer"] = advantage(old["nuke"]), advantage(old["t_richer"])
    x["v10_eight_nine"], x["v10_pistol"] = advantage(old["eight_nine"]), signed(old["pistol"]["point"])
    narrowing, lead = v10_without_interval(R)
    x["v10_xgboost_narrowing"] = magnitude(narrowing[0], 1)
    x["v10_nospace_lead"] = listing([magnitude(g) for g in lead])
    apart = v10_disagreement(R)
    x["v10_disagreement"], x["v10_disagreement_closer"] = percent(apart["state_share"]), percent(apart["set_closer_share"])
    x["v10_disagreement_loss"] = magnitude(apart["ensemble_ll_difference"] * 1e3, 1)
    states = [r for r in R.V["model_table"] if (r["scale"], r["model"]) == (1.0, "xgboost")]
    loss = sum(r["test_mean_individual_log_loss"] * r["n_test_states"] for r in states) / sum(r["n_test_states"] for r in states)
    x["v10_pct_of_loss"] = percent(-old["full"]["point"] / 1e3 / loss)
    x["v10_maps_ahead"] = v10_maps_ahead(R.V["contrasts"])
    x["v10_holdout_maps_ahead"] = v10_maps_ahead(R.read("results/holdout/holdout_results.json")["holdout_contrasts"])
    x["v10_xgboost_selected_100"] = word(v10_selected(R, 1.0, "xgboost"))
    margins = v10_xgboost_minus_mlp(R)
    x["v10_xgboost_mlp_largest"], x["v10_xgboost_mlp_maps"] = magnitude(max(margins, key=abs), 1), word(sum(m < 0 for m in margins))
    for name in ("change", "holdout_change", "nuke_change", "round_weighted", "round_weighted_change"):
        x[f"v10_{name}"] = estimate(old[name])
    published_nuke, refitted_nuke = nuke_share(R, old["nuke"]["point"], old["full"]["point"]), nuke_share(
        R, R.T["per_map_v10_refit"]["de_nuke"]["s1"]["point"], R.T["v10_refit_selected"]["s1"]["point"])
    x["v10_nuke_share"], x["refit_nuke_share"] = percent(published_nuke, 0), percent(refitted_nuke, 0)
    one, start, pistol = R.T["breakdown"]["Total players alive|1"], *(R.C["breakdowns"]["holdout"]["breakdown"]["selected"][k] for k in (FIRST_15, PISTOL))
    x["one_alive_worse"] = f"{plain(one['point'])} ({plain(one['lo'])} to {plain(one['hi'])})"
    x["first_15_behind"] = f"{plain(start['point'])} ({plain(start['lo'])} to {plain(start['hi'])})"
    x["pistol_behind"] = f"{plain(pistol['point'])} ({plain(pistol['lo'])} to {plain(pistol['hi'])})"
    for period in ("test", "holdout"):
        x[f"refits_{period}"] = between(refit_gaps(R, period))
        x[f"refits_{period}_with_zero"] = word(with_zero(refit_gaps(R, period)))
    x["refits_holdout_change"] = between(refit_gaps(R, "holdout", "change"), signed)
    x["wrong_site_share"] = percent(flags["plant_site"]["corpus"]["wrong_share_of_checked_rounds"])
    single = [r for r in R.C["second_system"]["loss_differences"]["all_sources"] if r["family"] == "xgboost"]
    typical = [r["test"]["median_absolute"] for r in single]
    x["refit_typical"] = f"{magnitude(min(typical), 1)} to {magnitude(max(typical), 1)}"
    x["refit_largest"], x["refit_largest_holdout"] = (magnitude(max(r[p]["largest_absolute"] for r in single), 1) for p in ("test", "holdout"))
    return x


def tables(R):
    return {}


# ------------------------------------------------------------------ what the wording claims

def checks(R):
    T, H = R.T, R.H
    contrasts, mlp, no_space = R.C["contrasts"], R.C["mlp_order"], R.C["no_space"]
    old = version_1_0(R)
    order_free = contrasts["seed_order_free"]
    free = order_free["intervals"]
    pairing, widths = contrasts["seed_pairing"], {p: contrasts[p]["interval_widths"] for p in ("test", "holdout")}

    # 4.1 and 4.3
    roles = R.C["data_facts"]["partition_roles"]
    yield roles["train_and_test"] <= roles["matches_with_different_roles_on_different_maps"] < roles["matches"], "4.1: matches with several roles"
    yield {int(r["seed"]) for r in R.fits} == {7, 123, 2024, 31337} and {float(r["scale"]) for r in R.fits} == {0.2, 0.5, 1.0}, "4.3: seeds and scales"

    # 4.4
    for p, lowest, highest in (("test", "1.3", "1.6"), ("holdout", "1.1", "1.5")):
        ratio = widths[p]["width_ratio"]
        yield (f"{ratio['min']:.1f}", f"{ratio['max']:.1f}") == (lowest, highest), f"Appendix D: the widening of the intervals, {p}"
        yield 0 < pairing[p]["share_including_zero"] < 0.5, f"4.4: some pairings of the seeds move the interval across zero, {p}"
        yield free[f"{p}|selected|s1"]["hi"] < 0, f"4.4: the interval without a pairing of the seeds excludes zero, {p}"
    yield pairing["holdout"]["share_including_zero"] > 10 * pairing["test"]["share_including_zero"], "4.4: the holdout interval is the closer one"
    mix = R.C["composition"]
    yield min(mix["entries_by_partition"]["test"]["both_top_30_matches"], mix["matches_by_period"]["holdout"]["both_top_30"]["n"]) * 2 > 3 * 30, \
        "4.4: many teams play several matches, as those between two top-30 teams alone have more than three places for each of these teams on both periods"
    form = order_free_count(R)
    yield form["not_covered"] == [estimate(T["nuke_steps"]["same family plus height"])], "4.4: the check covers every interval of the four tables but one"
    yield {estimate(T["selected"]["s0.5"]), estimate(H["fixed"]["settransformer-xgboost"]["s1"])} < form["moved"], "4.4: the two named intervals move across zero"
    yield not excludes_zero(T["selected"]["s0.5"]) and free["test|selected|s0.5"]["hi"] < 0, "4.4: the test-period gap at 50%"
    yield H["fixed"]["settransformer-xgboost"]["s1"]["hi"] < 0 < free["holdout|settransformer-xgboost|s1"]["hi"], "4.4: Set Transformer and XGBoost on the holdout"
    related = {(p, s) for p, scales in contrasts["seed_effects_across_maps"].items() for s, families in scales.items()
               for r in families.values() if r["p"] < 0.05}
    yield related == {("holdout", "s0.2")}, "Appendix C: seeds act alike on different maps only at 20% on the holdout"
    gain = {s: no_space["change"][s]["full_minus_no_space"]["groups"] for s in SETS}
    differs = [(s, g, c) for s in SETS for g in ("seven_maps", "six_maps_without_nuke") for c in ("s0.2", "s1", "change")
               if excludes_zero(gain[s][g][c]["order_free"]) != excludes_zero(gain[s][g][c]["order_free"]["all_fits_independent"])]
    yield differs == [("deepsets", "six_maps_without_nuke", "s1")], "Appendix C: the one interval of Table 5 that depends on the comparison seed by seed"

    # 4.5
    left_out = [k for r in (T, H) for k in r if "_no_" in k and "ablation" not in k]
    yield left_out == ["selected_no_nuke"] and set(contrasts["test"]["without_one_map"]) == set(MAPS), \
        "4.5 and D: version 1.1 has the selected gap without Nuke on the test period, and all other results with a map left out are in results/v1_2"
    summary = R.C["review_health"]["summary"]
    yield all(summary[s][w]["raised"] == summary[s][w]["settings"] for s in ("s0.2", "s1") for w in ("validation", "test")), \
        "4.5: the health summaries raised the validation and the test loss at both scales"
    steps = T["aggregate_changes"]
    yield steps["s1"]["xgboost: height"]["hi"] < 0 and steps["s0.2"]["xgboost: tuning"]["hi"] < 0, "4.5: height and tuning lowered the test loss"
    refits = R.C["data_facts"]["refit_agreement"]
    yield all(abs(r["v10_refit_selected"][s]["point"] - refits[p]["selected pair"][s]["refit_v1.1"]) < 1e-9
              for p, r in (("test", T), ("holdout", H)) for s in SCALES), "4.5: the version 1.0 aggregate models in the tables and figures are the refits"
    largest = refits["test_largest_absolute_difference"]
    yield max(largest["selected_pair"].values()) < 0.05, "4.5: the refits of version 1.0 are within 0.05 for the selected pair"
    yield 0.1 < largest["pairs_against_xgboost"]["single_scale"] < 0.2, "Appendix C: against XGBoost the refits differ more"

    # Appendix C
    grid = contrasts["tuning_grid"]
    depth = grid["xgboost max_depth"]
    yield depth["at_lowest_value"] == depth["at_highest_value"] == 0, "Appendix C: the chosen depth is inside the grid on every map and scale"
    shown = mlp["demonstration"]
    yield (shown["integer_random_state"]["distinct_orders"], shown["random_state_instance"]["distinct_orders"]) == (2, shown["random_state_instance"]["epochs"]), \
        "4.3 and Appendix C: every reported MLP epoch after the first repeats one order, and a reshuffled fit draws a new order in every epoch"
    parts = {m: r["partitions"] for m, r in R.D["build_report"]["maps"].items()}
    subsets = {m: R.C["reference_models"]["fits"][m]["s0.2"]["training_matches"] for m in MAPS}
    yield all(parts[m]["validation"]["matches_after"] > subsets[m] for m in MAPS), "4.3: at 20% the validation matches outnumber the training matches on every map"
    fits = [(r["features"], r["settings"]) for r in R.fits]
    yield len(fits) == 504 and {k: fits.count(k) for k in set(fits)} == {("base", "published"): 168, ("height", "published"): 168, ("height", "tuned"): 168}, \
        "Appendix C: the aggregate fits"
    missing, late = R.C["quality_flags"]["flags"]["equipment_missing"]["corpus"], R.C["quality_flags"]["late_start_and_equipment_record"]["corpus"]
    neither = (missing["rounds"] - missing["first_rounds"]) + (missing["rounds"] - late["of_which_equipment_missing"]["rounds"])
    yield neither < 0.05 * missing["rounds"], "Appendix C: nearly all rounds without an equipment record are first rounds whose recording starts late"

    # Appendix D: what each version said
    narrowing, lead = v10_without_interval(R)
    yield len({magnitude(g, 1) for g in narrowing}) == 1, "D: one figure for the narrowing against XGBoost in version 1.0"
    yield min(narrowing) > 0 > max(lead), "D: the signs of the version 1.0 figures"
    yield v10_selected(R, 0.2, "mlp") == len(MAPS), "D: version 1.0 selected the MLP on every map at 20%"
    yield all(r["hi95"] < 0 for r in R.V["contrasts"] if (r["map"], r["estimand"]) == ("pooled_seven_maps", "gap")), "D: ahead at every scale in version 1.0"
    yield not excludes_zero(T["fixed"]["deepsets-xgboost"]["s1"]), "D: Deep Sets and the tuned XGBoost at full scale"
    yield not excludes_zero(old["change"]) and not excludes_zero(old["holdout_change"]) and old["nuke_change"]["hi"] < 0, "D: the changes in version 1.0"
    change, full = T["selected"]["change"], T["selected"]["s1"]
    yield change["lo"] > full["point"] and change["hi"] > -T["selected"]["s0.2"]["point"], \
        "D: the interval of the change excludes a widening as large as the full-scale advantage and includes a narrowing as large as the advantage estimated at 20%"
    yield not excludes_zero(H["C1_C2_selected"]["change"]), "D: the change on the holdout includes zero"
    yield all(not excludes_zero(mlp[w]["holdout"]["selected"]["change"]) for w in REPEATS), "D: also with the reshuffled MLP fits"
    yield sum(g["lo"] > 0 for g in refit_gaps(R, "holdout", "change")) == 2, "D: two of three refits have an interval above zero for the change on the holdout"
    without = {p: {m for m, g in contrasts[p]["without_one_map"].items() if not excludes_zero(g["s1"])} for p in ("test", "holdout")}
    yield without["test"] == {"de_ancient", "de_nuke", "de_anubis", "de_overpass"}, "D: the maps without which the interval includes zero"
    yield not any(excludes_zero(T["per_map_selected"][m]["change"]) for m in MAPS), "D: no map shows a change with the amount of data"
    for p, r in (("test", T), ("holdout", H)):
        ahead = [{m for m, g in maps.items() if g["s1"]["hi"] < 0} for maps in (r["per_map_selected"], *(mlp[w][p]["per_map_selected"] for w in REPEATS))]
        yield all(ahead[0] <= a for a in ahead) and max(len(a - ahead[0]) for a in ahead) == 2, f"D: up to two more maps with the reshuffled MLP fits, {p}"
    direct = {p: contrasts[p]["xgboost_minus_mlp"]["change"] for p in ("test", "holdout")}
    yield not excludes_zero(direct["test"]) and direct["holdout"]["hi"] < 0, "D: the direct test of the two aggregate families"
    yield all(mlp[w][p]["xgboost_minus_mlp"]["change"]["hi"] < 0 for w in REPEATS for p in ("test", "holdout")), \
        "D: the same test with the reshuffled MLP fits"
    margin = {p: [contrasts[p]["xgboost_minus_mlp"]["s1"], *(mlp[w][p]["xgboost_minus_mlp"]["s1"] for w in REPEATS)] for p in ("test", "holdout")}
    yield [excludes_zero(r) for r in margin["test"]] == [True, False, False], "D: XGBoost ahead of the MLP on the test period in the reported fits only"
    yield magnitude(margin["test"][1]["point"]) == magnitude(margin["test"][2]["point"]), "D: one figure for both sets of reshuffled MLP fits"
    yield all(r["hi"] < 0 for r in margin["holdout"]), "D: XGBoost ahead of the MLP on the holdout in every set of fits"
    yield all(R_[f"{s}-mlp"][k]["hi"] < 0 for R_ in (T["fixed"], H["fixed"]) for s in SETS for k in SCALES), "D: ahead of the MLP at every scale"
    unclear = {(w, p, s, k) for w in REPEATS for p in ("test", "holdout") for s in SETS for k in SCALES
               if k in mlp[w][p]["fixed"][f"{s}-mlp"] and not mlp[w][p]["fixed"][f"{s}-mlp"][k]["hi"] < 0}                 # the second set has no fits at 50%
    yield unclear == {("repeated", "holdout", "deepsets", "s0.2"), *((w, "holdout", "settransformer", "s0.2") for w in REPEATS)}, \
        "D: at 20% on the holdout not ahead for the Set Transformer in both sets and for Deep Sets in one, and no other exception"

    level = no_space["full_scale"]["test"]
    yield all(level[s]["no_space_minus_aggregate"]["groups"]["nuke"]["lo"] > 0 for s in SETS), "D: behind on Nuke without player positions"
    alone = {(w, s): mlp[w]["test"]["player_space"][s]["groups"] for w in REPEATS for s in SETS}
    yield [s for (w, s), g in alone.items() if not g["nuke"]["s1"]["lo"] > 0] == ["settransformer"], "D: not detected with one of the two sets, for the Set Transformer"
    yield all(not excludes_zero(g) for g in [*(level[s]["no_space_minus_aggregate"]["groups"]["six_maps_without_nuke"] for s in SETS),
                                             *(g["six_maps_without_nuke"]["s1"] for g in alone.values())]), "D: no difference on the other maps in any set of fits"
    yield all(not excludes_zero(level[s]["no_space_height_minus_aggregate"]["groups"]["nuke"]) for s in SETS), "D: no deficit on Nuke with height"
    yield all(g["seven_maps"]["change"]["hi"] < 0 for g in gain.values()), "D: the value of player positions grows on the test period"
    without_nuke = [gain[s]["six_maps_without_nuke"]["change"] for s in SETS]
    yield without_nuke[0]["hi"] < 0 and not excludes_zero(without_nuke[1]), "D: without Nuke the growth is detected for Deep Sets only"

    phase = T["breakdown_contrasts"]["pre-plant minus post-plant with at least two players alive"]
    yield not excludes_zero(phase), "D: before and after the plant without the states with one player alive"
    slices = {p: R.C["breakdowns"][p]["breakdown"] for p in ("test", "holdout")}
    yield all(s["mlp-xgboost"]["Total players alive|1"]["lo"] > 0 for s in slices.values()), "D: with one player alive the MLP is behind XGBoost"
    repeated = {(w, p): mlp[w][p]["situations"]["gaps"] for w in REPEATS for p in ("test", "holdout")}
    yield not excludes_zero(slices["test"]["selected"][FIRST_15]) and slices["test"]["set-mlp"][FIRST_15]["hi"] < 0, "D: the first 15 s on the test period"
    yield slices["holdout"]["selected"][FIRST_15]["lo"] > 0 and [excludes_zero(repeated[w, "holdout"][FIRST_15]) for w in REPEATS] == [True, False], \
        "D: the aggregate model ahead in the first 15 s on the holdout, not detected with the second set of reshuffled MLP fits"
    yield not any(excludes_zero(repeated[w, "test"][FIRST_15]) for w in REPEATS), "D: the first 15 s on the test period with the reshuffled MLP fits"
    situations = {k: r["point"] for k, r in T["breakdown"].items() if r["states"] > 1000}                    # not the 116 states without an economy record
    published_slices = [r for r in R.read("results/breakdown/breakdown.json")["slices"] if r["states"] > 1000]
    yield min(situations, key=situations.get) == T_RICHER and min(published_slices, key=lambda r: r["gap"])["slice"] == "T richer by 10k+", \
        "D: the largest advantage in versions 1.0 and 1.1"
    yield estimate(slices["test"]["selected"][T_RICHER]) == estimate(T["breakdown"][T_RICHER]), "D: the same estimate in version 1.2"
    yield not excludes_zero(slices["holdout"]["selected"][T_RICHER]) and sum(repeated[w, "holdout"][T_RICHER]["hi"] < 0 for w in REPEATS) == 1, \
        "D: T much richer on the holdout, detected with one of the two sets only"

    alive = lambda rows: min((k for k in rows if k.startswith("Total players alive|")), key=lambda k: rows[k]["point"])
    first = min((r for r in published_slices if r["dimension"] == "alive_total"), key=lambda r: r["gap"])["slice"]
    yield (first, alive(T["breakdown"]), alive(slices["test"]["selected"])) == ("8-9", "Total players alive|6-7", "Total players alive|6-7"), \
        "D: by players alive, the advantage is largest with eight or nine in version 1.0 and with six or seven since version 1.1"
    yield all(estimate(slices["test"]["selected"][k]) == estimate(T["breakdown"][k]) for k in ("Total players alive|6-7", "Total players alive|8-9", PISTOL)), \
        "D: the same estimates by players alive and in pistol rounds in versions 1.1 and 1.2"
    yield not any(excludes_zero(r) for r in (old["pistol"], T["breakdown"][PISTOL])), "D: pistol rounds on the test period, no difference in version 1.0 or since"
    yield slices["holdout"]["selected"][PISTOL]["lo"] > 0 and not any(excludes_zero(repeated[w, "holdout"][PISTOL]) for w in REPEATS), \
        "D: in pistol rounds on the holdout the reported aggregate models are ahead, and neither set of reshuffled MLP fits detects this"

    families = [contrasts["test"]["v10_aggregate_rule"][v]["aggregate_family"] for v in ("version_1_0", "version_1_1")]
    yield set(families[0].values()) == {"mlp"} and sum(f == "xgboost" for f in families[1].values()) == 6, "D: the family of the aggregate ensemble"
    losses = {p: R_["ensemble_families"]["losses"] for p, R_ in (("test", T), ("holdout", H))}
    yield all(min(v, key=v.get) == "deepsets+settransformer" for v in losses.values()), "D: the best ensemble"
    best, seeds = "deepsets+settransformer minus xgboost+mlp", R.C["ensemble_seeds"]
    eight = {p: seeds["differences"]["reported"][p][best]["by_map"] for p in ("test", "holdout")}
    yield eight["test"]["hi"] < 0 < eight["holdout"]["hi"], "D: with seed variation the lead of the best ensemble holds on the test period only"
    widened = {p: [seeds["differences"][w][p][best]["by_map"] for w in REPEATS] for p in ("test", "holdout")}               # the form of Section 6
    yield sum(r["hi"] < 0 for r in widened["test"]) == 1 and all(abs(r["hi"]) < 0.1 for r in widened["test"]), \
        "D: with the reshuffled MLP fits that interval ends close to zero on the test period, below it in one of the two sets"
    yield not any(excludes_zero(r) for r in widened["holdout"]), "D: and it includes zero on the holdout in both sets"
    planted = R.C["figure5_timelines"]["rounds"][0]
    after = planted["planted"].index(True)
    yield planted["ct_alive"][after - 1] - planted["ct_alive"][after] == 3, "D: three CT players die between the two states around the plant in Figure 5"
    share = {k: v["share_of_states"] for k, v in contrasts["test"]["disagreement"].items()}
    yield share["selected set against mlp"] < 0.5 * share["mlp against xgboost"], "D: disagreement mostly reflects the model family"
    audit = R.E["canary_reference"]
    yield audit["plant_flag_on_raw_round_without_plant"] == audit["v1_kept_after_resolution_by_raw_win_reason"]["time_ran_out"] == 1, \
        "D: the kept state with a plant flag in a round without a plant is the one after time ran out"
    weighted = [contrast["holdout"]["round_weighted"]["change"] for contrast in (R.C["exclusions"], *(mlp[w] for w in REPEATS))]
    yield [excludes_zero(r) for r in weighted] == [True, False, False], "D: the change with equal weights for the rounds on the holdout"
    yield percent(R.C["exclusions"]["test"]["exclusions"]["last_10s"]["removed_share"]) == "5.4%", "D: the restored rule removes the share that version 1.0 printed, so the row takes it from the result file"
    single = [r for r in R.C["second_system"]["loss_differences"]["all_sources"] if r["family"] == "xgboost"]
    yield all(0.1 < r["test"]["median_absolute"] < 1 for r in single) and all(max(r[p]["largest_absolute"] for r in single) > 1 for p in ("test", "holdout")), \
        "D: a refit differs in the fourth decimal place typically and in the third at most"
    rule = contrasts["weighted_rows"]["test"]["last_10s_rule_of_version_1_1"]
    yield abs(rule["s1"]["point"] - T["sensitivity"]["last_10s_removed"]["s1"]["point"]) < 1e-9, "D: the last 10 s in version 1.1"
    yield all(r["s1"]["hi"] < 0 and not excludes_zero(r["change"]) for r in (rule, R.C["exclusions"]["test"]["exclusions"]["last_10s"])), "D: the last 10 s under both rules"
