"""Sections 5.1 to 5.4 and Tables 2 to 5, B1 to B5, B11 and B12: the gap, its change with data, the maps and the player positions."""
import math

from paper_format import (FAMILIES, MAPS, NAMES, count, estimate, excludes_zero, listing, magnitude, models_by_cell, percent, plain,
                          table, word)

SETS, AGGREGATES = ("deepsets", "settransformer"), ("xgboost", "mlp")
SCALES = {0.2: "s0.2", 0.5: "s0.5", 1.0: "s1"}
TRAJECTORY = ("s0.2", "s0.5", "s1", "change")
REPEATS = ("repeated", "second_draw")                    # the two sets of reshuffled MLP fits in mlp_order.json


# ------------------------------------------------------------------ named values

def published_v10_advantage(V):
    """The full-scale advantage of the selected set model that version 1.0 published, seven maps pooled (x 10^-3)."""
    row, = [r for r in V["contrasts"] if (r["map"], r["comparison"], r["estimand"]) == ("pooled_seven_maps", "validation_selected_tracks", "gap")
            and r["scale"] == 1.0]
    return -1000 * row["point"]


def without_one_map(R):
    """The full-scale gap of the selected models with one map left out."""
    return {m: r["s1"] for m, r in R.C["contrasts"]["test"]["without_one_map"].items()}


def left_out_with_zero(R):
    """The maps without which the interval of the pooled full-scale gap includes zero."""
    return [m for m in MAPS if not excludes_zero(without_one_map(R)[m])]


def maps_ahead(per_map):
    """The maps on which the set model is ahead at full scale with an interval that excludes zero."""
    return [m for m in MAPS if per_map[m]["s1"]["hi"] < 0]


def map_names(maps):
    return listing([NAMES[m] for m in maps] or ["no map"])


def values(R):
    T = R.T
    selected, by_map = T["selected"], T["per_map_selected"]
    models = models_by_cell(T)
    n_all = T["counts"]["test_states"]
    n = {m: models[(m, 1.0)]["n_test_states"] for m in MAPS}
    nuke_share = lambda nuke, pooled: percent(nuke["point"] * n["de_nuke"] / (pooled["point"] * n_all), 0)
    x = {}

    # 5.1
    advantage, published = -selected["s1"]["point"], published_v10_advantage(R.V)
    x["v10_advantage"], x["share_of_v10"] = plain(published), percent(advantage / published, 0)
    left_out = [-r["point"] for r in without_one_map(R).values()]
    x["left_out_min"], x["left_out_max"] = plain(min(left_out)), plain(max(left_out))
    x["n_left_out_zero"], x["maps_left_out_zero"] = word(len(left_out_with_zero(R))), map_names(left_out_with_zero(R))
    x["left_out_reach"] = magnitude(max(without_one_map(R)[m]["hi"] for m in left_out_with_zero(R)))
    x["nuke_share_height"] = nuke_share(T["height_effect_by_map"]["de_nuke"]["xgboost"], T["aggregate_changes"]["s1"]["xgboost: height"])

    # 5.2
    x["n_mlp_selected_20"] = word(sum(models[(m, 0.2)]["selected_aggregate"] == "mlp" for m in MAPS))
    x["n_xgb_selected_100"] = word(sum(models[(m, 1.0)]["selected_aggregate"] == "xgboost" for m in MAPS))

    # 5.3
    x["nuke_share_states"] = percent(n["de_nuke"] / n_all, 0)
    x["nuke_share_gap"] = nuke_share(T["per_map_v10_refit"]["de_nuke"]["s1"], T["v10_refit_selected"]["s1"])
    clear, second = maps_ahead(by_map), maps_ahead(R.C["mlp_order"]["second_draw"]["test"]["per_map_selected"])
    x["maps_gap_excl_zero"], x["maps_only_in_second_draw"] = map_names(clear), map_names([m for m in second if m not in clear])
    half_widths = [(by_map[m]["s1"]["hi"] - by_map[m]["s1"]["lo"]) / 2 for m in MAPS]
    x["map_hw_min"], x["map_hw_max"] = f"{min(half_widths):.1f}", f"{max(half_widths):.1f}"

    # 3.2
    x["n_position_summaries"] = word(len(R.C["no_space"]["position_summaries_kept"]))

    # 5.4
    for s, short in (("deepsets", "ds"), ("settransformer", "st")):
        gain = R.C["no_space"]["full_scale"]["test"][s]["full_minus_no_space"]["groups"]
        x[f"nuke_share_positions_{short}"] = nuke_share(gain["nuke"], gain["seven_maps"])
    health = R.C["review_health"]["summary"]
    for scale, short in (("s0.2", "20"), ("s1", "100")):
        x[f"health_min_{short}"], x[f"health_max_{short}"] = (magnitude(health[scale]["test"][k]) for k in ("smallest", "largest"))
    x["n_health_settings"] = word(health["s0.2"]["test"]["settings"])
    return x


# ------------------------------------------------------------------ tables

def tables(R):
    T = R.T
    return {
        "full_scale": full_scale(T), "steps": steps(T), "scaling": scaling(T), "ablation": ablation(R.C["no_space"]),      # Tables 2 to 5
        "all_models": all_models(T), "settings": settings(T), "aggregate_changes": aggregate_changes(T),                             # Tables B1 to B3
        "height_by_map": height_by_map(T, R.D["geometry"]["maps"]), "per_map": per_map(T),                                           # Tables B4 and B5
        "reference_models": reference_models(R.C["reference_models"]), "without_positions": without_positions(R),                    # Tables B11 and B12
    }


def loss_cells(r):
    """Mean test loss and seed SD of every family in one cell of the design, with an asterisk on the two selected families."""
    star = lambda f: "*" if f in (r["selected_aggregate"], r["selected_set"]) else ""
    return [f"{r[f]['test']:.4f} ± {r[f]['seed_sd']:.4f}{star(f)}" for f in FAMILIES]


def full_scale(T):
    models = models_by_cell(T)
    return table(["Map", *FAMILIES.values()], "lrrrr", [[NAMES[m], *loss_cells(models[(m, 1.0)])] for m in MAPS])


def all_models(T):
    models = models_by_cell(T)
    return table(["Map", "Scale", *FAMILIES.values()], "lrrrrr",
                 [[NAMES[m], f"{scale:.0%}", *loss_cells(models[(m, scale)])] for m in MAPS for scale in SCALES])


def steps(T):
    nuke = T["nuke_steps"]
    return table(["Selected aggregate model in the comparison", "Seven maps", "Nuke"], "lrr", [
        ["Version 1.0 aggregate models (28 features)", estimate(T["v10_refit_selected"]["s1"]), estimate(nuke["v1.0 selected aggregate"])],
        ["Height features added (34 features, version 1.0 settings)", estimate(T["v10_height_selected"]["s1"]), estimate(nuke["same family plus height"])],
        ["Height features added and tuned (34 features)", estimate(T["selected"]["s1"]), estimate(nuke["v1.1 selected aggregate"])],
    ])


def trajectory_table(first, rows):
    return table([first, "Gap at 20%", "Gap at 50%", "Gap at 100%", "Change, 20% → 100%"], "lrrrr",
                 [[name, *(estimate(r[k]) for k in TRAJECTORY)] for name, r in rows])


def scaling(T):
    pairs = [(f"{FAMILIES[s]} − {FAMILIES[a]}", T["fixed"][f"{s}-{a}"]) for s in SETS for a in AGGREGATES]
    return trajectory_table("Pair", [("**Selected pair**", T["selected"]), *pairs,
                                     ("*Selected pair, v1.0 aggregate models*", T["v10_refit_selected"])])


def per_map(T):
    return trajectory_table("Map", [*((NAMES[m], T["per_map_selected"][m]) for m in MAPS), ("**Pooled**", T["selected"])])


def ablation(N):
    rows = []
    for part, key, name in (("change", "full_minus_no_space", ", with − without player positions"),
                            ("change", "no_space_minus_aggregate", " without player positions − selected aggregate model"),
                            ("change_against_fixed_aggregate", "no_space_minus_xgboost", " without player positions − XGBoost")):
        for s in SETS:
            first = FAMILIES[s] + name
            for maps, group in (("Seven maps", "seven_maps"), ("Without Nuke", "six_maps_without_nuke")):
                r = N[part][s][key]["groups"][group]
                rows.append([first, maps, *(estimate(r[k]) for k in ("s0.2", "s1", "change"))])
                first = ""
    return table(["Comparison", "Maps", "20%", "100%", "Change, 20% → 100%"], "llrrr", rows)


def settings(T):
    models = models_by_cell(T)

    def xgboost(c):
        return f"depth {c['max_depth']}, lr {c['learning_rate']:g}, mcw {c['min_child_weight']}"

    def mlp(c):
        return f"{c['hidden'][0]}×{c['hidden'][1]}, α {c['alpha']:g}"

    rows = []
    for m in MAPS:
        for scale in SCALES:
            r = models[(m, scale)]
            change = lambda f: f"{r[f'{f}_published_base']['test']:.4f} → {r[f]['test']:.4f}"
            rows.append([NAMES[m], f"{scale:.0%}", xgboost(r["xgboost"]["cfg"]), change("xgboost"), mlp(r["mlp"]["cfg"]), change("mlp")])
    loss = "Test loss, v1.0 refit → corrected"
    return table(["Map", "Scale", "XGBoost chosen", loss, "MLP chosen", loss], "lrlrlr", rows)


def aggregate_changes(T):
    names = {"xgboost: height": "XGBoost: height features added", "xgboost: tuning": "XGBoost: tuned, height features kept",
             "xgboost: both": "XGBoost: both", "mlp: height": "MLP: height features added", "mlp: tuning": "MLP: tuned, height features kept",
             "mlp: both": "MLP: both", "selected aggregate: v1.1 minus v1.0": "Selected aggregate model: both",
             "xgboost tuned minus mlp tuned": "Tuned XGBoost − tuned MLP"}
    return table(["Change to the aggregate model", "20%", "50%", "100%"], "lrrr",
                 [[name, *(estimate(T["aggregate_changes"][k][key]) for k in SCALES.values())] for key, name in names.items()])


def height_by_map(T, geometry):
    rows = []
    for m in MAPS:
        a, b = geometry[m]["centers"]["A"], geometry[m]["centers"]["B"]
        effect = T["height_effect_by_map"][m]
        rows.append([NAMES[m], estimate(effect["xgboost"]), estimate(effect["mlp"]), count(math.hypot(a[0] - b[0], a[1] - b[1]))])
    return table(["Map", "XGBoost", "MLP", "Bombsite centres apart in x and y"], "lrrr", rows)


def reference_models(C):
    names = {"constant": "Constant", "win_rate_table": "Win-rate table", "logistic_regression": "Logistic regression",
             "logistic_regression_man_count": "Logistic regression with player counts", **FAMILIES,
             "selected_aggregate": "Selected aggregate model", "selected_set": "Selected set model"}
    rows = []
    for key, name in names.items():
        test, later = (C[p]["measures"][key]["s1"] for p in ("test", "holdout"))
        minus = [estimate(C[p]["minus_selected_aggregate"][key]["s1"]) if key != "selected_aggregate" else "" for p in ("test", "holdout")]
        rows.append([name, f"{test['log_loss']:.4f}", f"{test['brier']:.4f}", f"{test['auc']:.4f}", minus[0], f"{later['log_loss']:.4f}", minus[1]])
    return table(["Model", "Test log loss", "Test Brier score", "Test AUC", "Test difference", "Holdout log loss", "Holdout difference"], "lrrrrrr", rows)


def without_positions(R):
    """Full-scale differences by period and map group. The Set Transformer was refitted with the height features on Nuke only, so its other
    cells are empty in the rows with these features."""
    full, repeats = R.C["no_space"]["full_scale"], R.C["mlp_order"]
    groups = {"All maps": ("seven_maps", "six_holdout_maps"), "Without Nuke": ("six_maps_without_nuke", "five_holdout_maps_without_nuke"),
              "Nuke": ("nuke", "nuke"), "Nuke − others": ("nuke_minus_six_other_maps", "nuke_minus_five_other_holdout_maps")}
    rows = []

    def add(name, estimates, maps=tuple(groups)):
        """estimates(period, family) gives the estimates of the map groups by name."""
        for k, label in enumerate(maps):
            cells = [estimates(period, s).get(group) for s in SETS for period, group in zip(("test", "holdout"), groups[label])]
            rows.append(["" if k else name, label, *(estimate(r) if r else "" for r in cells)])

    reported = lambda key: lambda period, s: {**full[period][s][key]["groups"], **full[period][s][key]["contrasts"]}

    def reshuffled(draw):
        by_group = lambda q: {**q["groups"], **q["contrasts"]}
        return lambda period, s: {g: r["s1"] for g, r in by_group(repeats[draw][period]["player_space"][s]).items()}

    add("With − without positions", reported("full_minus_no_space"))
    add("Without positions − aggregate model", reported("no_space_minus_aggregate"))
    add("Without positions − aggregate model, first reshuffled set", reshuffled("repeated"))
    add("Without positions − aggregate model, second reshuffled set", reshuffled("second_draw"))
    refitted = ["All maps", "Without Nuke", "Nuke"]
    add("With positions − height added", reported("full_minus_no_space_height"), refitted)
    add("Height added − without positions", reported("no_space_height_minus_no_space"), refitted)
    add("Height added − aggregate model", reported("no_space_height_minus_aggregate"), refitted)
    return table(["Comparison", "Maps", "Deep Sets, test", "Deep Sets, holdout", "Set Transformer, test", "Set Transformer, holdout"], "llrrrr", rows)


# ------------------------------------------------------------------ checks behind the wording

def checks(R):
    for part in (checks_full_scale, checks_scaling, checks_maps, checks_positions):
        yield from part(R)


def checks_full_scale(R):
    T = R.T
    s1, changes = T["selected"]["s1"], T["aggregate_changes"]["s1"]
    yield -0.2 < s1["hi"] < 0, "5.1: the interval excludes zero by a small margin"
    refits = R.C["second_system"]["selected_gap"]["test"]["s1"]
    ends = [refits[k]["hi"] for k in ("reported", "a", "b", "c")]
    yield min(ends) < 0 < max(ends), "5.1: whether the interval excludes zero depends on the particular fits"
    left_out, reach = without_one_map(R), left_out_with_zero(R)
    yield all(r["point"] < 0 for r in left_out.values()), "5.1: ahead whichever map is left out"
    yield 0 < len(reach) < len(MAPS) and all(0 < left_out[m]["hi"] < 0.2 for m in reach), "5.1: without some of the maps the interval reaches past zero, by less than 0.2"
    free = {m: r["order_free"]["hi"] for m, r in left_out.items()}
    yield all(hi < 0 for hi in free.values()), "5.1: the form without seed pairing excludes zero whichever map is left out"
    yield sorted(free, key=free.get)[-len(reach):] == sorted(reach, key=free.get) and all(free[m] > -0.1 for m in reach), \
        "5.1: only narrowly without the maps for which the paired interval includes zero"
    simple = R.C["reference_models"]["test"]["minus_selected_aggregate"]
    yield all(simple[k]["s1"]["lo"] > -10 * s1["point"] for k in ("logistic_regression", "win_rate_table")), \
        "6: the selected aggregate model is ahead of both reference models by far more than the set model is ahead of it"
    v10, height = T["v10_refit_selected"]["s1"], T["v10_height_selected"]["s1"]
    yield v10["point"] < height["point"] < s1["point"] < 0, "5.1: each correction reduces the advantage"
    moved = [(m, scale, r["v10_selected_aggregate"], r["selected_aggregate"]) for (m, scale), r in models_by_cell(T).items()
             if r["v10_selected_aggregate"] != r["selected_aggregate"]]
    yield [r for r in moved if r[1] == 1.0] == [("de_anubis", 1.0, "mlp", "xgboost")], "Table 3, caption: at full scale the selected family changes on Anubis only"
    yield all(r[2:] == ("mlp", "xgboost") for r in moved), "Table B3: every change of the selected family is from the MLP to XGBoost"
    yield changes["xgboost: height"]["hi"] < 0 and changes["xgboost: tuning"]["hi"] < 0, "5.1: height features and tuning lower the loss of XGBoost"
    yield not any(excludes_zero(changes[k]) for k in ("mlp: height", "mlp: tuning")), "5.1: no pooled effect of either correction detected for the MLP"
    yield all(f == "xgboost" for m, f in R.C["no_space"]["selected_aggregate_family"]["s1"].items() if m != "de_overpass"), "Table B11: XGBoost selected on every holdout map"
    yield all(0.5 < R.C["reference_models"][p]["measures"]["constant"]["s1"]["auc"] < 0.55 for p in ("test", "holdout")), "Table B11: the constant has an AUC slightly above 0.5"
    nuke = [T["nuke_steps"][k] for k in ("v1.0 selected aggregate", "same family plus height", "v1.1 selected aggregate")]
    yield nuke[0]["point"] < nuke[1]["point"] < nuke[2]["point"] < 0, "Table 3 and Figure 1: the gap on Nuke narrows with each correction"
    yield nuke[0]["hi"] < 0 and not excludes_zero(nuke[2]), "5.3 and Figure 1: the interval on Nuke is below zero against the version 1.0 models, but no longer against the corrected ones"


def checks_scaling(R):
    T, contrasts = R.T, R.C["contrasts"]
    repeats = [R.C["mlp_order"][d] for d in REPEATS]
    selected, fixed, changes = T["selected"], T["fixed"], T["aggregate_changes"]
    change = selected["change"]
    yield not excludes_zero(change) and not any(excludes_zero(r["test"]["selected"]["change"]) for r in repeats), "5.2: no change of the selected advantage detected"
    yield change["lo"] > selected["s1"]["point"], "5.2: the interval excludes a widening as large as the full-scale advantage"
    yield selected["s0.2"]["hi"] < 0 and change["hi"] > -selected["s0.2"]["point"], "5.2: the interval includes a narrowing as large as the advantage estimated at 20%"
    for s in SETS:
        narrowing = fixed[f"{s}-xgboost"]["change"]
        yield narrowing["lo"] > 0, f"5.2: the advantage over tuned XGBoost narrows ({s})"
        without = T["fixed_v10_refit"][f"{s}-xgboost"]["change"]["point"]
        yield without > 2 * narrowing["point"] > 0, f"5.2: more than twice as large without the corrections ({s})"
        tuning = changes["s1"]["xgboost: tuning"]["point"] - changes["s0.2"]["xgboost: tuning"]["point"]
        yield tuning > 0.9 * (without - narrowing["point"]), f"5.2: tuning, not the height features, accounts for the smaller narrowing ({s})"
        for versus_mlp in (fixed[f"{s}-mlp"], *(r["test"]["fixed"][f"{s}-mlp"] for r in repeats)):
            yield not excludes_zero(versus_mlp["change"]), f"5.2: no narrowing against the tuned MLP detected, in any set of fits ({s})"
            yield all(versus_mlp[k]["hi"] < 0 for k in SCALES.values() if k in versus_mlp), \
                f"5.2: ahead of the tuned MLP at every scale, in every set of fits ({s}). The second reshuffled set has no fits at 50%"
        difference = narrowing["point"] - fixed[f"{s}-mlp"]["change"]["point"]
        yield abs(difference + contrasts["test"]["xgboost_minus_mlp"]["change"]["point"]) < 1e-6, f"5.2: the set model cancels from the direct test ({s})"
    yield not excludes_zero(fixed["deepsets-xgboost"]["s1"]), "5.2: Deep Sets against tuned XGBoost includes zero at full scale"
    yield not excludes_zero(contrasts["test"]["xgboost_minus_mlp"]["change"]), "5.2: the direct test includes zero on the test period"
    yield contrasts["holdout"]["xgboost_minus_mlp"]["change"]["hi"] < 0, "5.2: the direct test excludes zero on the holdout"
    yield all(r[p]["xgboost_minus_mlp"]["change"]["hi"] < 0 for r in repeats for p in ("test", "holdout")), \
        "5.2: the direct test excludes zero on both periods with both sets of reshuffled MLP fits"
    yield not any("change" in k for k in changes), "4.5: version 1.1 has no direct test of XGBoost against the MLP"
    yield changes["s0.2"]["xgboost: tuning"]["hi"] < changes["s1"]["xgboost: tuning"]["lo"], "5.2: tuning lowers the loss of XGBoost by more at 20%"
    models = models_by_cell(T)
    yield max(models[(m, 0.2)]["xgboost"]["cfg"]["max_depth"] for m in MAPS) <= 4, "5.2: much shallower trees at 20% than the fixed depth of 7"
    margin = {k: [changes[k]["xgboost tuned minus mlp tuned"], *(r["test"]["xgboost_minus_mlp"][k] for r in repeats)] for k in ("s0.2", "s1")}
    yield margin["s1"][0]["hi"] < 0 and not any(excludes_zero(r) for r in margin["s1"][1:]), "5.2: XGBoost ahead of the MLP at full scale in the reported fits only"
    yield abs(margin["s1"][1]["point"] - margin["s1"][2]["point"]) < 0.01, "5.2: the same margin in both sets of reshuffled MLP fits"
    yield not any(excludes_zero(r) for r in margin["s0.2"]), "5.2: neither XGBoost nor the MLP detectably ahead of the other at 20%, in any set of fits"
    for s in SETS:
        gap = {k: fixed[f"{s}-xgboost"][k]["point"] for k in SCALES.values()}
        yield gap["s0.2"] < min(gap["s0.5"], gap["s1"]) and max(gap.values()) < 0, f"Figure 2: furthest below zero at 20% against XGBoost ({s})"
    yield all(T["v10_refit_selected"][k]["point"] < selected[k]["point"] < 0 for k in SCALES.values()), "Figure 2: a smaller gap against the corrected models at every scale"


def checks_maps(R):
    T = R.T
    height, per_map = T["height_effect_by_map"], T["per_map_selected"]
    first, second = (R.C["mlp_order"][d]["test"]["per_map_selected"] for d in REPEATS)
    yield all(height["de_nuke"][f]["hi"] < 0 for f in AGGREGATES), "5.3: the height features lower the loss of both aggregate models on Nuke"
    yield not any(excludes_zero(height[m][f]) for m in MAPS if m != "de_nuke" for f in AGGREGATES), "5.3: no effect of the height features detected on another map"
    clear = maps_ahead(per_map)
    yield len(clear) == 2 and maps_ahead(first) == clear and set(clear) < set(maps_ahead(second)), \
        "5.3 and Table B5, caption: the same two maps exclude zero in the reported fits and in both reshuffled sets, and the second set adds others"
    yield all(fits[m]["s1"]["lo"] < 0 for fits in (per_map, first, second) for m in MAPS), "5.3: every interval that excludes zero favours the set model"
    yield not any(excludes_zero(fits[m]["change"]) for fits in (per_map, first, second) for m in MAPS), "5.3 and Table B5, caption: no change detected on any map in the reported fits or in either repeat"


def checks_positions(R):
    N, repeats = R.C["no_space"], [R.C["mlp_order"][d] for d in REPEATS]
    # What version 1.1 had computed before the holdout: the levels on the seven maps, and without Nuke only the gain at 100%.
    levels = {f"{s}{what}" for s in SETS for what in (": full minus no-space", " no-space minus selected aggregate", " no-space minus xgboost")}
    yield set(R.T["ablation"]) == {"s0.2", "s1"} and all(levels <= set(r) for r in R.T["ablation"].values()), "4.5 and Table 5, caption: the levels on the seven maps are in version 1.1, and the changes are not"
    yield set(R.T["ablation_no_nuke"]) == {f"{s}: full minus no-space" for s in SETS} and all("point" in r for r in R.T["ablation_no_nuke"].values()), \
        "4.5 and Table 5, caption: without Nuke version 1.1 has the gain at one scale only"
    yield all(abs(R.T["ablation_no_nuke"][f"{s}: full minus no-space"]["point"] - N["change"][s]["full_minus_no_space"]["groups"]["six_maps_without_nuke"]["s1"]["point"]) < 1e-6
              for s in SETS), "Table 5, caption: that scale is 100%"
    clear_without_nuke = []
    for s in SETS:
        gain, lead = (N["change"][s][k]["groups"] for k in ("full_minus_no_space", "no_space_minus_aggregate"))
        yield gain["seven_maps"]["s1"]["hi"] < 0, f"5.4: a gain from player positions at full scale ({s})"
        yield not excludes_zero(gain["seven_maps"]["s0.2"]), f"5.4: no gain from player positions detected at 20% ({s})"
        yield gain["seven_maps"]["change"]["hi"] < 0, f"5.4: the gain from player positions grows with data ({s})"
        alone = N["change_against_fixed_aggregate"][s]["no_space_minus_xgboost"]["groups"]
        yield all(alone[g]["change"]["lo"] > 0 for g in ("seven_maps", "six_maps_without_nuke")), \
            f"5.4: ground lost to XGBoost alone without player positions, with and without Nuke ({s})"
        again = [m["test"]["player_space"][s]["groups"]["six_maps_without_nuke"]["change"] for m in repeats]
        yield all(r["lo"] > 0 if s == "deepsets" else not excludes_zero(r) for r in again), \
            f"Table 5: ground lost to the selected aggregate model without Nuke, detected with both sets of reshuffled MLP fits for Deep Sets only ({s})"
        yield all(r["change"]["lo"] > 0 for r in (lead["seven_maps"], *(m["test"]["player_space"][s]["groups"]["seven_maps"] for m in repeats))), \
            f"5.4: ground lost to the selected aggregate model with more data, in every set of fits ({s})"
        for r in (gain, lead, alone):
            yield 0 < r["six_maps_without_nuke"]["change"]["point"] / r["seven_maps"]["change"]["point"] < 1, f"5.4: smaller changes in the same direction without Nuke ({s})"
        for r in (gain, lead):
            clear_without_nuke.append(excludes_zero(r["six_maps_without_nuke"]["change"]))
        for period, others, contrast in (("test", "six_maps_without_nuke", "nuke_minus_six_other_maps"),
                                         ("holdout", "five_holdout_maps_without_nuke", "nuke_minus_five_other_holdout_maps")):
            full = N["full_scale"][period][s]
            gap = full["no_space_minus_aggregate"]
            yield gap["groups"]["nuke"]["lo"] > 0, f"5.4: behind on Nuke without player positions ({s}, {period})"
            gains = full["full_minus_no_space"]
            yield gains["groups"]["seven_maps" if period == "test" else "six_holdout_maps"]["hi"] < 0, f"5.4: a full-scale gain from player positions ({s}, {period})"
            yield gains["contrasts"][contrast]["hi"] < 0 and gains["groups"]["nuke"]["hi"] < 0 and gains["nuke_share"]["difference"]["point"] > 0.5, \
                f"5.4: much of the gain comes from Nuke, where it is larger ({s}, {period})"
            yield gains["groups"][others]["lo"] < 0 and (gains["groups"][others]["hi"] < 0) == ((s, period) == ("deepsets", "test")), \
                f"5.4: away from Nuke a gain only for Deep Sets on the test period ({s}, {period})"
            yield not excludes_zero(gap["groups"][others]), f"5.4: no difference detected over the other maps together in the reported fits ({s}, {period})"
            yield not excludes_zero(gap["groups"]["seven_maps" if period == "test" else "six_holdout_maps"]), f"5.4: nor over all maps ({s}, {period})"
            yield all(r["lo"] > 0 for r in (gap["contrasts"][contrast], *(m[period]["player_space"][s]["contrasts"][contrast]["s1"] for m in repeats))), \
                f"5.4: Nuke differs from the other maps, in every set of fits ({s}, {period})"
            yield not excludes_zero(full["no_space_height_minus_aggregate"]["groups"]["nuke"]), f"5.4: no deficit on Nuke detected with the height features ({s}, {period})"
            left = full["full_minus_no_space_height"]["groups"]
            yield left["nuke"]["point"] > 0.5 * gains["groups"]["nuke"]["point"] and full["no_space_height_minus_no_space"]["groups"]["nuke"]["hi"] < 0, \
                f"5.4: on Nuke the height features give a detectable gain, and more than half of that from player positions ({s}, {period})"
            yield set(left) >= ({"nuke", others} if s == "deepsets" else {"nuke"}) and not any(excludes_zero(r) for r in left.values()), \
                f"5.4 and D: no gain from player positions detected with the height features, on Nuke or for any other map group with refits ({s}, {period})"
        nuke = [m[p]["player_space"][s]["groups"]["nuke"]["s1"] for p in ("test", "holdout") for m in repeats]
        yield all(r["lo"] > 0 if (s, k) != ("settransformer", 1) else not excludes_zero(r) for k, r in enumerate(nuke)), \
            f"5.4: behind on Nuke with the reshuffled MLP fits too, except for the Set Transformer in one of the two on the test period ({s})"
        yield not any(excludes_zero(m["test"]["player_space"][s]["groups"][g]["s1"]) for m in repeats for g in ("seven_maps", "six_maps_without_nuke")), \
            f"5.4: nor with the reshuffled MLP fits on the test period, with and without Nuke ({s})"
    changed = [{r["map"] for r in R.C["mlp_order"]["settings"]["selected_family_changes"][d] if r["scale"] == 1.0} for d in REPEATS]
    same = [all(abs(m[p]["player_space"][s]["groups"]["nuke"]["s1"][e] - N["full_scale"][p][s]["no_space_minus_aggregate"]["groups"]["nuke"][e]) < 1e-9
                for p in ("test", "holdout") for s in SETS for e in ("point", "lo", "hi")) for m in repeats]
    yield same == ["de_nuke" not in maps for maps in changed] == [True, False] and next(r["selected_aggregate"] for r in R.T["models"]
        if (r["map"], r["scale"]) == ("de_nuke", 1.0)) == "xgboost", "Table B12, caption: XGBoost is still selected on Nuke in the first reshuffled set only, whose row for that map is the reported one"
    yield clear_without_nuke == [True, False, False, False], "5.4: without Nuke, of the growth and the ground lost to the selected aggregate model, only the growth for Deep Sets is still detected"
    later = [m["holdout"]["player_space"][s]["groups"]["five_holdout_maps_without_nuke"]["s1"] for m in repeats for s in SETS]
    yield len(later) == 4 and sum(r["hi"] < 0 for r in later) == 3, "5.4 and D: three of the four holdout intervals without Nuke lie below zero with the reshuffled MLP fits"
    single = {(p, s, m): r for p in ("test", "holdout") for s in SETS
              for m, r in N["full_scale"][p][s]["no_space_minus_aggregate"]["by_map"].items() if m != "de_nuke"}
    clear = {k: r for k, r in single.items() if excludes_zero(r)}
    yield set(clear) == {(p, "settransformer", "de_ancient") for p in ("test", "holdout")} and all(r["hi"] < 0 for r in clear.values()), \
        "Table B12: of the single maps other than Nuke only Ancient excludes zero, for the Set Transformer without player positions on both periods"
    yield N["maps_with_height_refits"]["settransformer"] == ["de_nuke"] and set(N["maps_with_height_refits"]["deepsets"]) == set(MAPS), \
        "5.4 and Table B12: Deep Sets was refitted with the height features on every map, the Set Transformer on Nuke only"
    alone = {(p, s): N["full_scale"][p][s]["no_space_minus_mlp"]["groups"]["seven_maps" if p == "test" else "six_holdout_maps"] for p in ("test", "holdout") for s in SETS}
    yield [k for k, r in alone.items() if not r["hi"] < 0] == [("holdout", "deepsets")] and alone["holdout", "deepsets"]["point"] < 0, \
        "Notes to Table B12 and D: without player positions ahead of the reported tuned MLP, detected in all cases but Deep Sets on the holdout"
    kept = N["position_summaries_kept"]
    yield len(kept) == 28 - 9 - 5, "3.2: nine features of the round, five of the economy and the position summaries make 28"
    yield {"ct_z_spread", "t_z_spread"} == {f for f in kept if "_z" in f}, "5.4: of a side's height the released features, which include the position summaries, give only the spread"
    yield N["refit_agreement"]["max_probability_difference"] < 1e-6, "Table B12: the refits reproduce the archived predictions to within rounding"
    ahead = [N["change"][s]["no_space_minus_aggregate"]["groups"]["seven_maps"]["s0.2"] for s in SETS]
    yield 0 < ahead[0]["hi"] < 0.1 and ahead[1]["hi"] < 0, "5.4: ahead at 20% without player positions, the interval of Deep Sets ends just above zero with the reported fits (Table 5)"
    again = {s: [m["test"]["player_space"][s]["groups"]["seven_maps"]["s0.2"]["hi"] for m in repeats] for s in SETS}
    yield all(-0.1 < hi < 0 for hi in again["deepsets"]) and max(again["settransformer"]) < 0, "5.4 and Table 5, caption: the interval of Deep Sets at 20% ends just below zero with the reshuffled MLP fits"
    health = [R.C["review_health"]["summary"][k]["test"] for k in ("s0.2", "s1")]
    yield all(h["raised"] == h["settings"] == health[0]["settings"] and h["smallest"] > 0 for h in health), "5.4 and D: the health values raised the test loss in every setting, at 20% and at 100%"
