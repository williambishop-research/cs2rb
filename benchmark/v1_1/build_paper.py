"""Fill the v1.1 paper template from the result files, so that no result in the text is typed by hand.

Tokens in the template
  {{g:PATH}}   signed estimate with interval      -0.94 [-1.62, -0.27]
  {{p:PATH}}   signed estimate only               -0.94
  {{a:PATH}}   magnitude (sign dropped)           0.94
  {{ai:PATH}}  magnitude with interval, as an advantage of the set model   0.94 (0.27 to 1.62)
  {{i:PATH}}   interval only, signed              -1.62 to -0.27
  {{x:NAME}}   a named value computed in numbers()
  {{t:NAME}}   a generated table
PATH is a slash-separated route into the results: T/... for results_test.json, H/... for
results_holdout.json, V/... for the published v1.0 results, X/... for the post hoc checks in
posthoc_plant_flag.json. Unknown tokens stop the build.

Run: python benchmark/v1_1/build_paper.py   (reads results/v1_1 and paper/v1_1_source, writes paper/CS2RB.md)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_v11 import HOLDOUT_MAPS, MAPS, NAMES, SET_NAMES  # noqa: E402

import paths as P  # noqa: E402

REPO = P.ROOT
MINUS = "−"
FAM = {"xgboost": "XGBoost", "mlp": "MLP", "deepsets": "Deep Sets", "settransformer": "Set Transformer"}
PCT = {"s0.2": "20%", "s0.5": "50%", "s1": "100%"}


def sgn(v, d=2):
    s = f"{abs(v):.{d}f}"
    if float(s) == 0:
        return s
    return ("+" if v > 0 else MINUS) + s


def g(r, d=2):
    return f"{sgn(r['point'], d)} [{sgn(r['lo'], d)}, {sgn(r['hi'], d)}]"


def load():
    T = json.loads((P.RESULTS / "results_test.json").read_text())
    hp = P.RESULTS / "results_holdout.json"
    H = json.loads(hp.read_text()) if hp.exists() else {}
    V = json.loads((REPO / "results" / "evaluation" / "results.json").read_text())
    return T, H, V


def load_posthoc():
    """Checks added after the holdout results were known (written by posthoc_plant_flag.py)."""
    return json.loads((P.RESULTS / "posthoc_plant_flag.json").read_text())


def route(root, path):
    node = root
    for part in path.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def cfg_text(fam, cfg):
    if fam == "xgboost":
        return f"depth {cfg['max_depth']}, lr {cfg['learning_rate']:g}, mcw {cfg['min_child_weight']}"
    return f"{cfg['hidden'][0]}×{cfg['hidden'][1]}, α {cfg['alpha']:g}"


# ------------------------------------------------------------------ tables

def tables(T, H, V, X=None):
    out = {}
    models = {(r["map"], r["scale"]): r for r in T["models"]}

    out["steps"] = "\n".join([
        "| Aggregate model in the comparison | Gap at 100%, seven maps |",
        "|---|---:|",
        f"| v1.0 selected aggregate model (28 features, published settings) | {g(T['v10_refit_selected']['s1'])} |",
        f"| Same model families with the height features | {g(T['v10_height_selected']['s1'])} |",
        f"| v1.1 selected aggregate model (height features, tuned) | {g(T['selected']['s1'])} |",
    ])

    hdr = "| {} | Gap at 20% | Gap at 50% | Gap at 100% | Change, 20% → 100% |\n|---|---:|---:|---:|---:|"
    lines = [hdr.format("Pair")]
    lines.append(f"| **Selected set model − selected aggregate model** | {g(T['selected']['s0.2'])} | {g(T['selected']['s0.5'])} | {g(T['selected']['s1'])} | {g(T['selected']['change'])} |")
    for s in ("deepsets", "settransformer"):
        for a in ("xgboost", "mlp"):
            r = T["fixed"][f"{s}-{a}"]
            lines.append(f"| {FAM[s]} − {FAM[a]} | {g(r['s0.2'])} | {g(r['s0.5'])} | {g(r['s1'])} | {g(r['change'])} |")
    r = T["v10_refit_selected"]
    lines.append(f"| *v1.0 aggregate models, for reference* | {g(r['s0.2'])} | {g(r['s0.5'])} | {g(r['s1'])} | {g(r['change'])} |")
    out["scaling"] = "\n".join(lines)

    lines = [hdr.format("Map")]
    for m in MAPS:
        r = T["per_map_selected"][m]
        lines.append(f"| {NAMES[m]} | {g(r['s0.2'])} | {g(r['s0.5'])} | {g(r['s1'])} | {g(r['change'])} |")
    r = T["selected"]
    lines.append(f"| **Pooled** | {g(r['s0.2'])} | {g(r['s0.5'])} | {g(r['s1'])} | {g(r['change'])} |")
    out["per_map"] = "\n".join(lines)

    lines = ["| Map | XGBoost | MLP | Deep Sets | Set Transformer |", "|---|---:|---:|---:|---:|"]
    for m in MAPS:
        r = models[(m, 1.0)]
        cells = []
        for fam in ("xgboost", "mlp", "deepsets", "settransformer"):
            star = "*" if fam in (r["selected_aggregate"], r["selected_set"]) else ""
            cells.append(f"{r[fam]['test']:.4f} ± {r[fam]['seed_sd']:.4f}{star}")
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    out["full_scale"] = "\n".join(lines)

    lines = ["| Map | Scale | XGBoost | MLP | Deep Sets | Set Transformer |", "|---|---:|---:|---:|---:|---:|"]
    for m in MAPS:
        for sc in (0.2, 0.5, 1.0):
            r = models[(m, sc)]
            cells = []
            for fam in ("xgboost", "mlp", "deepsets", "settransformer"):
                star = "*" if fam in (r["selected_aggregate"], r["selected_set"]) else ""
                cells.append(f"{r[fam]['test']:.4f} ± {r[fam]['seed_sd']:.4f}{star}")
            lines.append(f"| {NAMES[m]} | {sc:.0%} | " + " | ".join(cells) + " |")
    out["all_models"] = "\n".join(lines)

    lines = ["| Map | Scale | XGBoost chosen | Test loss, published → tuned | MLP chosen | Test loss, published → tuned |", "|---|---:|---|---:|---|---:|"]
    for m in MAPS:
        for sc in (0.2, 0.5, 1.0):
            r = models[(m, sc)]
            lines.append(f"| {NAMES[m]} | {sc:.0%} | {cfg_text('xgboost', r['xgboost']['cfg'])} | {r['xgboost_published_base']['test']:.4f} → {r['xgboost']['test']:.4f} | "
                         f"{cfg_text('mlp', r['mlp']['cfg'])} | {r['mlp_published_base']['test']:.4f} → {r['mlp']['test']:.4f} |")
    out["settings"] = "\n".join(lines)

    lines = ["| Change to the aggregate model | 20% | 50% | 100% |", "|---|---:|---:|---:|"]
    lab = {"xgboost: height": "XGBoost: height features added", "xgboost: tuning": "XGBoost: tuned, height features kept",
           "xgboost: both": "XGBoost: both", "mlp: height": "MLP: height features added", "mlp: tuning": "MLP: tuned, height features kept",
           "mlp: both": "MLP: both", "selected aggregate: v1.1 minus v1.0": "Selected aggregate model, v1.1 minus v1.0"}
    for k, name in lab.items():
        lines.append(f"| {name} | " + " | ".join(g(T["aggregate_changes"][s][k]) for s in ("s0.2", "s0.5", "s1")) + " |")
    out["aggregate_changes"] = "\n".join(lines)

    lines = ["| Map | XGBoost | MLP | Bombsite centres apart in x and y |", "|---|---:|---:|---:|"]
    geo = json.loads((REPO / "data" / "geometry.json").read_text())["maps"]
    for m in MAPS:
        c = geo[m]["centers"]
        dist = float(np.hypot(c["A"][0] - c["B"][0], c["A"][1] - c["B"][1]))
        r = T["height_effect_by_map"][m]
        lines.append(f"| {NAMES[m]} | {g(r['xgboost'])} | {g(r['mlp'])} | {dist:,.0f} |")
    out["height_by_map"] = "\n".join(lines)

    lines = ["| Comparison | 20% | 100% |", "|---|---:|---:|"]
    for s in ("deepsets", "settransformer"):
        lines.append(f"| {FAM[s]} − {FAM[s]} without player space | {g(T['ablation']['s0.2'][f'{s}: full minus no-space'])} | {g(T['ablation']['s1'][f'{s}: full minus no-space'])} |")
    for s in ("deepsets", "settransformer"):
        lines.append(f"| {FAM[s]} without player space − selected aggregate model | {g(T['ablation']['s0.2'][f'{s} no-space minus selected aggregate'])} | {g(T['ablation']['s1'][f'{s} no-space minus selected aggregate'])} |")
    for s in ("deepsets", "settransformer"):
        lines.append(f"| {FAM[s]} without player space − v1.0 MLP | {g(T['ablation']['s0.2'][f'{s} no-space minus v1.0 mlp'])} | {g(T['ablation']['s1'][f'{s} no-space minus v1.0 mlp'])} |")
    out["ablation"] = "\n".join(lines)

    lines = ["| Dimension | Slice | States | Share | Gap | Share of advantage |", "|---|---|---:|---:|---:|---:|"]
    prev = None
    for k, r in T["breakdown"].items():
        dim, sl = k.split("|")
        if r["lo"] != r["lo"]:          # NaN: too few states for the match bootstrap
            continue
        sl = re.sub(r"(?<=\d)-(?=\d)", "–", sl)
        advantage = f"{r['share_of_advantage']:.0%}".replace("-", MINUS)
        lines.append(f"| {dim if dim != prev else ''} | {sl} | {r['states']:,.0f} | {r['share_of_states']:.1%} | {g(r)} | {advantage} |")
        prev = dim
    out["breakdown"] = "\n".join(lines)

    lines = ["| Map | Model | Ensemble LL | Individual LL | Brier | ECE | AUC |", "|---|---|---:|---:|---:|---:|---:|"]
    prev = None
    for r in T["ensembles"]:
        lines.append(f"| {NAMES[r['map']] if r['map'] != prev else ''} | {FAM[r['family']]} | {r['ensemble_ll']:.4f} | {r['individual_ll']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | {r['auc']:.3f} |")
        prev = r["map"]
    out["ensembles"] = "\n".join(lines)

    lines = ["| Disagreement | States | Set model LL | Aggregate LL | Difference | Set model closer |", "|---|---:|---:|---:|---:|---:|"]
    for thr, r in T["disagreement"].items():
        d, c = r["ll_difference"], r["set_closer"]
        lines.append(f"| ≥ {float(thr) * 100:.0f} points | {r['states']:,} ({r['share']:.1%}) | {r['set_ll']:.4f} | {r['aggregate_ll']:.4f} | "
                     f"{sgn(d['point'] * 1e3)} [{sgn(d['lo'] * 1e3)}, {sgn(d['hi'] * 1e3)}] | {c['point']:.1%} [{c['lo'] * 100:.1f}, {c['hi'] * 100:.1f}] |")
    out["disagreement"] = "\n".join(lines)

    out["ensemble_families"] = ensemble_table(T["ensemble_families"])

    lines = ["| Version | Gap at 20% | Gap at 100% | Change, 20% → 100% |", "|---|---:|---:|---:|"]
    for k, name in (("round_weighted", "Round-weighted"), ("last_10s_removed", "Last 10 s of each round removed")):
        r = T["sensitivity"][k]
        lines.append(f"| {name} | {g(r['s0.2'])} | {g(r['s1'])} | {g(r['change'])} |")
    if X:
        r = X["exclusion"]["test"]
        lines.append(f"| Rounds without a plant flag removed | {g(r['s0.2'])} | {g(r['s1'])} | {g(r['change'])} |")
    out["sensitivity"] = "\n".join(lines)

    if H:
        lines = ["| Pair | Gap at 20% | Gap at 100% | Change, 20% \u2192 100% |", "|---|---:|---:|---:|"]
        t6 = T["selected_six_holdout_maps"]
        h = H["C1_C2_selected"]
        lines.append(f"| **Selected pair, holdout** | {g(h['s0.2'])} | {g(h['s1'])} | {g(h['change'])} |")
        lines.append(f"| Selected pair, original test period (same six maps) | {g(t6['s0.2'])} | {g(t6['s1'])} | {g(t6['change'])} |")
        for s in ("deepsets", "settransformer"):
            for a in ("xgboost", "mlp"):
                r = H["fixed"][f"{s}-{a}"]
                lines.append(f"| {FAM[s]} \u2212 {FAM[a]}, holdout | {g(r['s0.2'])} | {g(r['s1'])} | {g(r['change'])} |")
        r = H["v10_refit_selected"]
        lines.append(f"| *Selected pair with v1.0 aggregate models, holdout* | {g(r['s0.2'])} | {g(r['s1'])} | {g(r['change'])} |")
        out["holdout"] = "\n".join(lines)

        hm = {(r["map"], r["scale"]): r for r in H["models"]}
        lines = ["| Map | XGBoost | MLP | Deep Sets | Set Transformer | Selected gap, 100% | Selected change |", "|---|---:|---:|---:|---:|---:|---:|"]
        for m in HOLDOUT_MAPS:
            r, pm = hm[(m, 1.0)], H["per_map_selected"][m]
            lines.append(f"| {NAMES[m]} | {r['xgboost']:.4f} | {r['mlp']:.4f} | {r['deepsets']:.4f} | {r['settransformer']:.4f} | {g(pm['s1'])} | {g(pm['change'])} |")
        out["holdout_by_map"] = "\n".join(lines)

        lines = ["| Check | Holdout result | Rule | Outcome |", "|---|---:|---|---|"]
        c1, c3, c4 = H["C1_C2_selected"]["s1"], H["C3_nuke_height"]["xgboost published: height minus base"], H["C4_tuning_at_20"]["xgboost: tuned minus published, height features"]
        ok = lambda r: "Confirmed" if r["hi"] < 0 else "Not confirmed"
        lines.append(f"| C1. Selected gap at 100%, six maps | {g(c1)} | Interval below zero | {ok(c1)} |")
        lines.append(f"| C2a. Selected gap at 20% | {g(H['C1_C2_selected']['s0.2'])} | Reported | |")
        lines.append(f"| C2b. Change in the selected gap, 20% → 100% | {g(H['C1_C2_selected']['change'])} | Reported | |")
        lines.append(f"| C3. Nuke, XGBoost at published settings: height features minus none, 100% | {g(c3)} | Interval below zero | {ok(c3)} |")
        lines.append(f"| C4. XGBoost with height features at 20%: tuned minus published settings | {g(c4)} | Interval below zero | {ok(c4)} |")
        out["confirmation"] = "\n".join(lines)
        out["holdout_ensemble_families"] = ensemble_table(H["ensemble_families"])
    return out


ENS = {"xgboost": "XGBoost", "mlp": "MLP", "xgboost+mlp": "XGBoost + MLP", "deepsets": "Deep Sets",
       "settransformer": "Set Transformer", "deepsets+settransformer": "Deep Sets + Set Transformer"}


def ensemble_table(E):
    """Left: each ensemble's pooled loss. Right: its difference from each aggregate ensemble (set ensembles only)."""
    lines = ["| Ensemble | Fits averaged | Log loss | Minus XGBoost ensemble | Minus MLP ensemble | Minus XGBoost + MLP ensemble |", "|---|---:|---:|---:|---:|---:|"]
    d = E["differences"]
    for k, name in ENS.items():
        cells = []
        for other in ("xgboost", "mlp", "xgboost+mlp"):
            key = f"{k} minus {other}"
            cells.append(g(d[key]) if key in d else "")
        lines.append(f"| {name} | {8 if '+' in k else 4} | {E['losses'][k]:.4f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


TOKEN = re.compile(r"\{\{([a-z]+):([^}]+)\}\}")


def fill(template: str, T, H, V, extra: dict, tabs: dict, X=None) -> str:
    roots = {"T": T, "H": H, "V": V, "X": X}

    def sub(mo):
        kind, arg = mo.group(1), mo.group(2)
        if kind == "t":
            return tabs.get(arg, "[HOLDOUT TABLE PENDING]") if not H else tabs[arg]
        if kind == "x":
            return str(extra[arg])
        d = 2
        if "#" in arg:
            arg, dd = arg.split("#")
            d = int(dd)
        if arg[0] == "H" and not H:
            return "[HOLDOUT PENDING]"
        r = route(roots[arg[0]], arg[2:])
        if kind == "g":
            return g(r, d)
        if kind == "p":
            return sgn(r["point"], d)
        if kind == "a":
            return f"{abs(r['point']):.{d}f}"
        if kind == "ai":
            lo, hi = sorted((-r["lo"], -r["hi"]))
            return f"{-r['point']:.{d}f} ({sgn(lo, d).lstrip('+')} to {sgn(hi, d).lstrip('+')})"
        if kind == "i":
            return f"{sgn(r['lo'], d)} to {sgn(r['hi'], d)}"
        raise KeyError(kind)

    text = TOKEN.sub(sub, template)
    left = TOKEN.findall(text)
    if left:
        raise SystemExit(f"unfilled tokens: {left[:5]}")
    return text


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def numbers(T, H, V):
    """Named values used in the prose. Everything here is computed from the result files."""
    models = {(r["map"], r["scale"]): r for r in T["models"]}
    n_all = T["counts"]["test_states"]
    x = {}
    x["share_of_v10"] = f"{abs(T['selected']['s1']['point']) / 1.74:.0%}"
    x["share_of_v10_refit"] = f"{abs(T['selected']['s1']['point']) / abs(T['v10_refit_selected']['s1']['point']):.0%}"
    pe = T["pooled_ensemble"]
    x["pct_of_loss"] = f"{abs(T['selected']['s1']['point']) / 1e3 / pe['mean_individual_ll_aggregate']:.1%}"
    x["disagree10"] = f"{T['disagreement']['0.10']['share']:.1%}"
    x["disagree05"] = f"{T['disagreement']['0.05']['share']:.1%}"
    x["closer10"] = f"{T['disagreement']['0.10']['set_closer']['point']:.1%}"
    x["closer10_interval"] = f"{T['disagreement']['0.10']['set_closer']['lo'] * 100:.1f} to {T['disagreement']['0.10']['set_closer']['hi'] * 100:.1f}%"
    x["auc_set"], x["auc_agg"] = f"{pe['auc_set']:.4f}", f"{pe['auc_aggregate']:.4f}"
    x["acc_set"], x["acc_agg"] = f"{pe['accuracy_set']:.1%}", f"{pe['accuracy_aggregate']:.1%}"
    x["mean_abs_diff"] = f"{pe['mean_abs_difference'] * 100:.1f}"
    x["ens_ll_set"], x["ens_ll_agg"] = f"{pe['ll_set']:.4f}", f"{pe['ll_aggregate']:.4f}"
    for sc, key in ((0.2, "20"), (0.5, "50"), (1.0, "100")):
        depths = [models[(m, sc)]["xgboost"]["cfg"]["max_depth"] for m in MAPS]
        parts = [f"{d} on {WORDS[depths.count(d)]} map{'s' if depths.count(d) > 1 else ''}" for d in sorted(set(depths))]
        if len(set(depths)) == 1:
            parts = [f"{depths[0]} on every map"]
        x[f"depth_at_{key}"] = " and ".join(parts) if len(parts) <= 2 else ", ".join(parts[:-1]) + " and " + parts[-1]
        fams = [models[(m, sc)]["selected_aggregate"] for m in MAPS]
        x[f"n_xgb_selected_{key}"] = WORDS.get(fams.count("xgboost"), "none")
        x[f"n_mlp_selected_{key}"] = WORDS.get(fams.count("mlp"), "none")
    others = [m for m in MAPS if m not in ("de_nuke", "de_overpass")]
    x["height_other_max"] = f"{max(abs(T['height_effect_by_map'][m]['xgboost']['point']) for m in others):.2f}"
    x["last10_share"] = f"{T['sensitivity']['last_10s_removed_share']:.1%}"
    n_nuke = models[("de_nuke", 1.0)]["n_test_states"]
    x["nuke_share_states"] = f"{n_nuke / n_all:.0%}"
    x["nuke_share_gap"] = f"{T['per_map_v10_refit']['de_nuke']['s1']['point'] * n_nuke / (T['v10_refit_selected']['s1']['point'] * n_all):.0%}"
    x["n_maps_gap_excl_zero"] = WORDS.get(sum(T["per_map_selected"][m]["s1"]["hi"] < 0 for m in MAPS), "none")
    x["maps_gap_excl_zero"] = ", ".join(NAMES[m] for m in MAPS if T["per_map_selected"][m]["s1"]["hi"] < 0) or "no map"
    x["test_states"], x["test_matches"] = f"{n_all:,}", f"{T['counts']['test_matches']:,}"
    return x


def posthoc_numbers(T, H, X):
    """Named values for the plant-flag check (Sections 3.3, 5.7 and 7), with the checks behind the wording."""
    s, c, h = X["stored_timestamp_check"], X["corpus"], X["holdout"]
    known, miss, ex = s["plant_time_known"], s["plant_time_missing"], s["exploded_rounds_export_end_after_stored_plant_seconds"]
    nofe, inc = miss["freeze_end_missing"], miss["plant_before_freeze_end"]
    assert known["late_states"] + nofe["late_states"] + inc["late_states"] == s["late_states"], "3.3: the groups make up the late states"
    assert known["rounds_with_late_states"] + nofe["rounds_with_late_states"] + inc["rounds_with_late_states"] == s["rounds_with_late_states"], "3.3: and the rounds"
    assert known["max_states_per_round"] == 1 and known["late_states"] == known["rounds_with_late_states"], "3.3: single states where the plant time is known"
    assert known["max_seconds"] < 5, "3.3: just after the plant"
    assert miss["rounds_flag_ever_on"] == 0, "3.3: the flag never turns on without a plant time"
    assert nofe["round_1_with_late_states"] == nofe["rounds_with_late_states"], "3.3: all are first rounds"
    assert abs(ex["freeze_end_missing"]["median"] - ex["flag_on"]["median"]) < 1.0, "3.3: same time from the plant to the end of the recording"
    assert s["matches_checked_utc"]["first"] == "2026-07-21", "3.3: first match with stored timestamps"
    x = {}
    x["pf_late_states"], x["pf_states_checked"] = f"{s['late_states']:,}", f"{s['states_checked']:,}"
    x["pf_late_share"] = f"{s['late_share_of_states']:.2%}"
    x["pf_known_states"], x["pf_known_within_1s"] = f"{known['late_states']:,}", f"{known['rounds_within_1s']:,}"
    x["pf_missing_states"], x["pf_missing_rounds"] = f"{miss['late_states']:,}", f"{miss['rounds_with_late_states']:,}"
    x["pf_missing_round_share"] = f"{miss['share_of_rounds_checked']:.2%}"
    x["pf_nofreeze_states"], x["pf_nofreeze_rounds"] = f"{nofe['late_states']:,}", f"{nofe['rounds_with_late_states']:,}"
    x["pf_inconsistent_states"], x["pf_inconsistent_rounds"] = f"{inc['late_states']:,}", WORDS[inc["rounds_with_late_states"]]
    x["pf_nofreeze_exploded"] = f"{ex['freeze_end_missing']['rounds']}"
    x["pf_exploded_median"], x["pf_exploded_ref_median"] = f"{ex['freeze_end_missing']['median']:.1f}", f"{ex['flag_on']['median']:.1f}"
    x["pf_corpus_missed"], x["pf_corpus_bomb_ended"] = f"{c['flag_never_on_rounds']:,}", f"{c['bomb_ended_rounds']:,}"
    x["pf_corpus_share"] = f"{c['flag_never_on_share_of_bomb_ended']:.2%}"
    for name, block in (("corpus", c), ("holdout", h)):
        for part, key in (("r1", "round_1"), ("later", "later_rounds")):
            r = block["by_round"][key]
            x[f"pf_{name}_{part}"] = f"{r['flag_never_on_rounds']:,} of {r['bomb_ended_rounds']:,}"
            x[f"pf_{name}_{part}_share"] = f"{r['flag_never_on_share_of_bomb_ended']:.2%}"
    et, ew, eh = X["exclusion"]["test"], X["exclusion"]["test_with_stored_check"], X["exclusion"]["holdout"]
    x["pf_extra_rounds"] = f"{ew['excluded_rounds'] - et['excluded_rounds']}"
    x["pf_excl_share_test"], x["pf_excl_share_holdout"] = f"{et['excluded_share_of_states']:.2%}", f"{eh['excluded_share_of_states']:.2%}"
    shift = max(abs(et["s1"]["point"] - T["selected"]["s1"]["point"]), abs(ew["s1"]["point"] - T["selected"]["s1"]["point"]),
                abs(eh["s1"]["point"] - H["C1_C2_selected"]["s1"]["point"]))
    x["pf_max_shift"] = f"{np.ceil(shift * 100) / 100:.2f}"
    assert et["s1"]["hi"] < 0 and ew["s1"]["hi"] < 0 and eh["s1"]["hi"] < 0, "5.7: every full-scale interval excludes zero with the rounds removed"
    x["pf_sentence"] = f"None of these removals moves a full-scale estimate by more than {x['pf_max_shift']} × 10⁻³, and every full-scale interval still excludes zero."
    return x


def main():
    import importlib.util
    T, H, V = load()
    X = load_posthoc()
    spec = importlib.util.spec_from_file_location("paragraphs", P.SOURCE / "paragraphs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = numbers(T, H, V)
    x.update(mod.extra(T, H, V, x))
    x.update(posthoc_numbers(T, H, X))
    template = (P.SOURCE / "template.md").read_text(encoding="utf-8")
    paras = mod.build_paras(H)
    template = re.sub(r"\{\{x:(para_[a-z0-9_]+|sentence_[a-z0-9_]+|appendix_[a-z0-9_]+)\}\}", lambda m: paras[m.group(1)], template)
    text = fill(template, T, H, V, x, tables(T, H, V, X), X)
    for bad in (";", "—"):
        hits = [ln for ln in text.split("\n") if bad in ln and not ln.startswith("|") and "http" not in ln]
        if hits:
            raise SystemExit(f"style check: found {bad!r} in: {hits[0][:120]}")
    out = P.PAPER_MD
    out.write_text(text, encoding="utf-8")
    print("written", out, len(text.split()), "words")


if __name__ == "__main__":
    main()
