"""The front matter, Sections 1, 2, 7 and 8 and the back matter: the figures that only these sections use, and the checks behind their wording."""
from datetime import date

from paper_format import HOLDOUT_MAPS, MAPS, advantage_interval, count, excludes_zero, percent, plain

SETS, SCALES, PERIODS = ("deepsets", "settransformer"), ("s0.2", "s0.5", "s1"), ("test", "holdout")
REPEATS, REFITS = ("repeated", "second_draw"), ("a", "b", "c")          # the sets of fits in mlp_order.json and second_system.json
EIGHT = "deepsets+settransformer minus xgboost+mlp"                       # all fits of one kind of model against all of the other

# From the paper and the repository of ESTA. Its benchmark drew one state from every round and trained on 70% of these states.
ESTA = {"recordings": 1558, "rounds": 41782, "smallest map": 132, "largest map": 289, "training share": 0.7}


# ------------------------------------------------------------------ named values

def selected(R):
    """The reported gaps of the selected pair, on both periods."""
    return {"test": R.T["selected"], "holdout": R.H["C1_C2_selected"]}


def v10_holdout_advantage(R):
    """The full-scale advantage that version 1.0 published for the later matches (x 10^-3)."""
    row, = [r for r in R.read("results/holdout/holdout_results.json")["holdout_contrasts"] if r.get("scale") == 1.0
            and (r["map"], r["comparison"], r["estimand"]) == ("pooled_six_maps", "validation_selected_tracks", "gap")]
    return -1000 * row["point"]


def narrowing(change):
    """0.45 (−0.82 to 1.72), the change of the gap as a narrowing of the advantage."""
    return f"{plain(change['point'])} ({plain(change['lo'])} to {plain(change['hi'])})"


def smallest_scale(R, what):
    """The training matches or training states of every map at 20%."""
    return [R.C["reference_models"]["fits"][m]["s0.2"][f"training_{what}"] for m in MAPS]


def esta_states():
    """The training states of the ESTA benchmark on its smallest and its largest map, to the nearest 500."""
    per_recording = ESTA["rounds"] / ESTA["recordings"] * ESTA["training share"]
    return [round(ESTA[k] * per_recording / 500) * 500 for k in ("smallest map", "largest map")]


def values(R):
    totals, gaps = R.D["dataset_manifest"]["totals"], selected(R)
    matches, states, esta = smallest_scale(R, "matches"), smallest_scale(R, "states"), esta_states()
    return {
        # abstract, 7 and 8
        "advantage_interval": advantage_interval(gaps["test"]["s1"]),
        "narrowing_test": narrowing(gaps["test"]["change"]), "narrowing_holdout": narrowing(gaps["holdout"]["change"]),
        # 2
        "esta_times_recordings": f"{totals['recordings'] / ESTA['recordings']:.1f}", "esta_times_rounds": f"{totals['rounds'] / ESTA['rounds']:.1f}",
        # Appendix D
        "share_of_v10_holdout": percent(-gaps["holdout"]["s1"]["point"] / v10_holdout_advantage(R), 0),
        # 4.3 and 7
        "matches20_min": count(min(matches)), "matches20_max": count(max(matches)),
        "states20_min": count(round(min(states), -3)), "states20_max": count(round(max(states), -3)),
        "esta_states_min": count(esta[0]), "esta_states_max": count(esta[1]),
    }


def tables(R):
    return {}


# ------------------------------------------------------------------ what the wording claims

def checks(R):
    T, H, gaps = R.T, R.H, selected(R)
    refits = {p: R.C["second_system"]["selected_gap"][p] for p in PERIODS}
    repeats = {(w, p): R.C["mlp_order"][w][p] for w in REPEATS for p in PERIODS}
    ensembles = {p: r["ensemble_families"] for p, r in (("test", T), ("holdout", H))}

    # abstract, 1, 7 and 8: the main result
    yield len(HOLDOUT_MAPS) == 6 and set(MAPS) - set(HOLDOUT_MAPS) == {"de_overpass"}, "abstract, 8: the later matches cover six of the seven maps"
    yield all(excludes_zero(g["s1"]) and g["s1"]["point"] < 0 for g in gaps.values()), "abstract, 1, 7, 8: ahead at full scale on both periods"
    yield all(not excludes_zero(g["change"]) and g["change"]["point"] > 0 for g in gaps.values()), "abstract, 1, 7, 8: no change is detected, and the estimate is a narrowing"
    moved = [abs(refits[p]["s1"][k]["point"] - gaps[p]["s1"]["point"]) for p in PERIODS for k in REFITS]
    yield max(moved) < 0.1, "abstract, 7: refits on a second system hardly move the estimates"
    yield sum(not excludes_zero(refits[p]["s1"][k]) for p in PERIODS for k in REFITS) == 3, "abstract, 7: three of the six intervals include zero"

    # 7: the change with training data
    sets_of_fits = [gaps[p] for p in PERIODS] + [r["selected"] for r in repeats.values()] + [
        {s: refits[p][s][k] for s in ("s0.2", "s1", "change")} for p in PERIODS for k in REFITS]
    yield all(g["change"]["point"] > 0 and g["change"]["lo"] > g["s1"]["point"] for g in sets_of_fits), \
        "7: in every set of fits the estimate is a narrowing and a widening as large as the full-scale advantage is excluded"
    yield all(g["change"]["hi"] > -g["s0.2"]["point"] for g in gaps.values()), "7: the intervals of the reported fits include a narrowing as large as the advantage estimated at 20%, on both periods"
    yield [sum(refits[p]["change"][k]["lo"] > 0 for k in REFITS) for p in PERIODS] == [0, 2], "7: two of the three refits detect a narrowing on the later matches, and none on the test period"
    yield all(r["fixed"][f"{s}-xgboost"]["change"]["lo"] > 0 for r in (T, H) for s in SETS), "7: the advantage over XGBoost narrows, on both periods and for both set models"
    against_mlp = [r["fixed"][f"{s}-mlp"]["change"] for r in (T, H, *repeats.values()) for s in SETS]
    yield not any(excludes_zero(r) for r in against_mlp), "7: no narrowing is detected against the MLP, in any set of fits"

    # abstract, 7: player positions
    for p, pooled, others in (("test", "seven_maps", "six_maps_without_nuke"), ("holdout", "six_holdout_maps", "five_holdout_maps_without_nuke")):
        full = {s: R.C["no_space"]["full_scale"][p][s] for s in SETS}
        gain = {s: r["full_minus_no_space"] for s, r in full.items()}
        yield all(g["groups"][pooled]["hi"] < 0 and g["nuke_share"]["difference"]["point"] > 0.5 for g in gain.values()), f"abstract, 7: much of the gain from player positions comes from Nuke ({p})"
        states = R.C["no_space"]["full_scale"][p]["deepsets"]["full_minus_no_space"]["nuke_share"]["states"]
        yield all(states * r["no_space_height_minus_no_space"]["groups"]["nuke"]["point"] < 0.45 * gain[s]["groups"][pooled]["point"] for s, r in full.items()), \
            f"abstract: on Nuke alone the height features give about half of the pooled gain from player positions or more ({p})"
        yield not any(excludes_zero(r["full_minus_no_space_height"]["groups"]["nuke"]) for r in full.values()), f"7: no gain from positions detected on Nuke with the height features ({p})"
        yield not excludes_zero(gain["settransformer"]["groups"][others]), f"abstract, 7: away from Nuke the gain is not established for both set models ({p})"
        yield all(r["no_space_minus_aggregate"]["groups"]["nuke"]["lo"] > 0 and not excludes_zero(r["no_space_height_minus_aggregate"]["groups"]["nuke"])
                  for r in full.values()), f"7: behind on Nuke without player positions, but not detectably with the height features ({p})"
    change = {s: R.C["no_space"]["change"][s] for s in SETS}
    yield all(r["full_minus_no_space"]["groups"]["seven_maps"]["change"]["hi"] < 0 < r["no_space_minus_aggregate"]["groups"]["seven_maps"]["change"]["lo"]
              for r in change.values()), "7: positions add more with more data, and the set models without them lose ground"
    yield not any(excludes_zero(r["full_minus_no_space"]["groups"]["seven_maps"]["s0.2"]) for r in change.values()), "7: no gain from player positions is detected at 20%"
    without = [change["settransformer"]["no_space_minus_aggregate"], *(repeats[w, "test"]["player_space"]["settransformer"] for w in REPEATS)]
    yield all(r["groups"]["seven_maps"]["s0.2"]["hi"] < 0 for r in without), \
        "7: at 20% the Set Transformer without player positions is ahead of the selected aggregate model, also with the reshuffled MLP fits"

    # abstract, 7 and 8: practical size
    yield all(min(e["losses"], key=e["losses"].get) == "deepsets+settransformer" and e["differences"][EIGHT]["point"] < 0 for e in ensembles.values()), \
        "abstract: both set models together are the best ensemble, on both periods"
    both = [r["ensemble_families"]["differences"][EIGHT] for r in (T, H, *repeats.values())]
    yield all(-1 < r["point"] < 0 for r in both), "8: the average of both aggregate models forecasts almost as well as that of both set models, also with the reshuffled MLP fits"

    # 7: version 1.0, ESTA, the search grids and the data
    height = {m: T["height_effect_by_map"][m]["xgboost"] for m in MAPS}
    yield [m for m in MAPS if excludes_zero(height[m])] == ["de_nuke"] and height["de_nuke"]["point"] < 0, "7: height mattered for XGBoost on Nuke, and no effect is detected on another map"
    xgboost = [T["aggregate_changes"]["s1"][f"xgboost: {k}"] for k in ("height", "tuning")]
    gap = [T[k]["s1"]["point"] for k in ("v10_refit_selected", "v10_height_selected", "selected")]
    yield all(r["hi"] < 0 for r in xgboost) and gap[0] < gap[1] < gap[2] < 0, "7: both choices of version 1.0 raised the loss of XGBoost and enlarged the advantage"
    depth = {(r["map"], float(r["scale"])): float(r["max_depth"]) for r in R.fits if (r["family"], r["settings"]) == ("xgboost", "tuned")}
    yield sum(depth[m, 0.2] < depth[m, 1.0] for m in MAPS) > len(MAPS) / 2, "7: the best XGBoost setting depends on the amount of data, as the trees are deeper at full scale on most maps"
    mlp = [r["fixed"][f"{s}-mlp"] for r in (T, *(repeats[w, "test"] for w in REPEATS)) for s in SETS]
    yield all(r[k]["hi"] < 0 for r in mlp for k in SCALES if k in r), "7: ahead of the tuned MLP at every scale on the test period, also with the reshuffled MLP fits"
    grid = R.C["contrasts"]["tuning_grid"]
    yield min(grid["xgboost learning_rate"]["at_lowest_value"], grid["mlp hidden"]["at_highest_value"]) > grid["cells"] / 2, "7: both searches often ended at the edge of the grid"
    fits = [r["n_train_matches"] for r in R.fits if float(r["scale"]) == 0.2]
    matches, states = smallest_scale(R, "matches"), smallest_scale(R, "states")
    yield {int(n) for n in fits} == set(matches), "7: training matches at 20%"
    yield min(matches) < ESTA["largest map"] and ESTA["smallest map"] < max(matches) and min(states) > 5 * max(esta_states()), \
        "7: the smallest scale resembles ESTA in recordings, but not in training states"
    first, last = (date.fromisoformat(R.C["composition"]["released_files"]["holdout"][k][:10]) for k in ("first_start_utc", "last_start_utc"))
    yield round((last - first).days / 7) == 5, "7: the later matches cover about five weeks"
    yield all(abs(r["selected"]["s1"]["point"]) > 0.5 and r["selected"]["s1"]["hi"] < 0 for r in repeats.values()), "7: with new MLP orders the advantage remains on both periods"
    margin = [T["aggregate_changes"]["s1"]["xgboost tuned minus mlp tuned"], *(repeats[w, "test"]["xgboost_minus_mlp"]["s1"] for w in REPEATS)]
    later = [r["fixed"]["settransformer-mlp"]["s0.2"] for r in (H, *(repeats[w, "holdout"] for w in REPEATS))]
    apart = [T["disagreement"]["0.10"]["share"], *(repeats[w, "test"]["selected_ensembles"]["disagreement"]["0.10"]["share"] for w in REPEATS)]
    yield all([excludes_zero(r) for r in rows] == [True, False, False] for rows in (margin, later)) and max(apart[1:]) < 0.8 * apart[0], \
        "7: with new MLP orders secondary results change in Sections 5.2, 5.6 and 6"
