"""Result-dependent prose for CS2RB v1.1.

The sentences here describe the result files, and every number in them is a token that the build
script fills. Each qualitative statement ("excludes zero", "level with", "largest in") is backed by
an assertion in checks(), so the build stops if a rerun of the analysis no longer supports the wording.

The test-period paragraphs were written before the holdout was scored. The holdout sentences at the
bottom of this file were written afterwards and describe the outcome of the four protocol checks.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

MAPS = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_nuke", "de_anubis", "de_overpass"]
NAMES = {"de_dust2": "Dust2", "de_mirage": "Mirage", "de_inferno": "Inferno", "de_ancient": "Ancient",
         "de_nuke": "Nuke", "de_anubis": "Anubis", "de_overpass": "Overpass"}
WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "10", 11: "11", 12: "12", 13: "13", 14: "14", 15: "15", 16: "16", 17: "17", 18: "18", 19: "19", 20: "20", 21: "21"}
MINUS = "−"

AB = "T/ablation"
BD = "T/breakdown"
FX = "T/fixed"
EF = "T/ensemble_families/differences"

PARAS = {}

# ------------------------------------------------------------------ 5.1
PARAS["para_headline_interval"] = (
    "The interval for the corrected advantage excludes zero, although not by a wide margin. An interval computed as in version 1.0, "
    "from test-match resampling alone, would have been {{x:boot_interval_s1}}, and the wider interval reported here adds the variation "
    "between training runs. It should be noted that the advantage is not spread evenly over maps, as without Nuke the selected gap on "
    "the remaining six maps is {{g:T/selected_no_nuke/s1}}, whose interval includes zero. As such, the corrected test-period result "
    "supports a small full-scale advantage for the set models when the seven maps are pooled, and it does not establish that advantage "
    "on the six maps other than Nuke."
)

# ------------------------------------------------------------------ 5.2
PARAS["para_scaling_selected"] = (
    "The selected gap is {{g:T/selected/s0.2}} at 20%, {{g:T/selected/s0.5}} at 50% and {{g:T/selected/s1}} at 100%, giving a change of "
    "{{g:T/selected/change}} between the smallest and the largest scale. Thus the selected advantage does not change detectably with the "
    "amount of training data, which is the conclusion version 1.0 reached at a higher level of advantage, although an interval of this "
    "width could not exclude a change in either direction as large as the advantage itself. It should be noted that the selected "
    "aggregate model is not the same family at every scale, being the MLP on {{x:n_mlp_selected_20}} of the seven maps at 20% and "
    "XGBoost on {{x:n_xgb_selected_100}} at 100%, so the selected trajectory mixes two families that behave differently as data grow."
)

PARAS["para_scaling_mlp"] = (
    "Against the tuned MLP there is no such narrowing. The Deep Sets gap is {{p:T/fixed/deepsets-mlp/s0.2}}, {{p:T/fixed/deepsets-mlp/s0.5}} "
    "and {{p:T/fixed/deepsets-mlp/s1}} at the three scales and the Set Transformer gap {{p:T/fixed/settransformer-mlp/s0.2}}, "
    "{{p:T/fixed/settransformer-mlp/s0.5}} and {{p:T/fixed/settransformer-mlp/s1}}, with changes of {{g:T/fixed/deepsets-mlp/change}} and "
    "{{g:T/fixed/settransformer-mlp/change}}, and each of these six gaps has an interval that excludes zero (Table 4). The MLP gains "
    "little from tuning or from the height summaries at any scale (Table B3), so its comparison with the set models remains close to "
    "the one that version 1.0 reported. The two aggregate families therefore behave differently, XGBoost closing on the set models as "
    "data grow while the MLP stays at a roughly constant distance, and at full scale the tuned XGBoost has the lower test loss of the "
    "two by {{a:T/aggregate_changes/s1/xgboost tuned minus mlp tuned}} × 10⁻³ ({{i:T/aggregate_changes/s1/xgboost tuned minus mlp tuned}}), "
    "whereas at 20% the two cannot be separated ({{g:T/aggregate_changes/s0.2/xgboost tuned minus mlp tuned}})."
)

# ------------------------------------------------------------------ 5.3
PARAS["para_maps"] = (
    "Table B5 gives the selected gap on every map. At full scale its interval excludes zero on {{x:n_maps_gap_excl_zero}} of the seven "
    "maps ({{x:maps_gap_excl_zero}}), and on Dust2, Mirage and Inferno, which together hold {{x:three_maps_share}} of the test states, "
    "the estimates are within {{x:three_maps_max}} × 10⁻³ of zero. No map shows a change with scale whose interval excludes zero. "
    "However, the map-level intervals are wide, with half-widths between {{x:map_hw_min}} and {{x:map_hw_max}} × 10⁻³ at full scale, so "
    "these results cannot separate maps on which the individual-player description helps from maps on which it does not. The pooled "
    "figure is therefore best read as an average over maps that may differ."
)

# ------------------------------------------------------------------ 5.4
PARAS["para_ablation"] = (
    "At full scale the set models without player space are level with the selected aggregate model, the differences being "
    "{{g:T/ablation/s1/deepsets no-space minus selected aggregate}} for Deep Sets and "
    "{{g:T/ablation/s1/settransformer no-space minus selected aggregate}} for the Set Transformer. Thus the full-scale advantage of "
    "{{a:T/selected/s1}} × 10⁻³ is about the size of what the set models gain from player space, and a set model that cannot see where "
    "players are does no better than aggregate models that summarise where they are. Nuke supplies {{x:nuke_share_space_ds}} of that "
    "gain for Deep Sets and {{x:nuke_share_space_st}} for the Set Transformer, which is consistent with the set models reading each "
    "player's level from the player tokens, since their own aggregate inputs are the 28 released features without the height "
    "summaries. On the other six maps player space is worth {{a:T/ablation_no_nuke/deepsets: full minus no-space}} × 10⁻³ "
    "({{i:T/ablation_no_nuke/deepsets: full minus no-space}}) to Deep Sets and {{a:T/ablation_no_nuke/settransformer: full minus no-space}} "
    "({{i:T/ablation_no_nuke/settransformer: full minus no-space}}) to the Set Transformer.\n\n"
    "At 20% of the training matches the pattern differs. The set models gain nothing from player space, yet without it they remain "
    "ahead of the selected aggregate model, by {{ai:T/ablation/s0.2/deepsets no-space minus selected aggregate}} × 10⁻³ for Deep Sets, "
    "an interval that just reaches zero, and by {{ai:T/ablation/s0.2/settransformer no-space minus selected aggregate}} for the Set "
    "Transformer. The advantage at the smallest scale therefore does not come from player positions. Version 1.0 attributed the "
    "corresponding gap to the set architecture together with per-player health and alive status. Per-player health summaries did not "
    "lower the aggregate models' loss when the review added them at full scale, and they were not tried at the smallest scale, so the "
    "present results do not identify the source of the small-scale advantage. It may reflect how the two kinds of model fit when data "
    "are scarce rather than information that only one of them receives."
)

# ------------------------------------------------------------------ 5.5
PARAS["para_breakdown"] = (
    "Version 1.0 concluded that the advantage concentrates before the bomb plant. In this version the pre-plant gap is "
    "{{g:T/breakdown/Bomb phase|pre-plant}} and the post-plant gap {{g:T/breakdown/Bomb phase|post-plant}}, a difference of "
    "{{g:T/breakdown_contrasts/pre-plant minus post-plant}}. However, that difference rests on a small group of states. In the "
    "{{x:n_one_alive}} states with a single player alive, which are {{x:one_alive_share}} of the test states and all of which follow a "
    "plant, the set model is worse by {{a:T/breakdown/Total players alive|1}} × 10⁻³ ({{i:T/breakdown/Total players alive|1}}), a "
    "pattern consistent with the version 1.0 set architectures pooling and attending over all ten player slots without masking dead "
    "tokens (Appendix C), so nine of ten tokens are dead slots when one player remains, though these results do not establish that "
    "cause. With those states set aside the post-plant gap is "
    "{{g:T/breakdown/Bomb phase|post-plant, at least two players alive}}, and its difference from the pre-plant gap, "
    "{{g:T/breakdown_contrasts/pre-plant minus post-plant with at least two players alive}}, is not distinguishable from zero. As such, "
    "the corrected results do not support the conclusion that the advantage concentrates before the plant.\n\n"
    "The advantage is largest in the slices where the attacking side is ahead, being "
    "{{g:T/breakdown/Players alive (CT v T)|T +2 or more}} when T has at least two more players alive and "
    "{{g:T/breakdown/Economy (freeze-end equipment)|T richer by 10k+}} when T's freeze-end equipment is worth at least 10,000 more, and "
    "in the middle of the round, between 45 and 90 s after freeze end ({{g:T/breakdown/Time since freeze end|45-60 s}} and "
    "{{g:T/breakdown/Time since freeze end|60-90 s}}) or with six or seven players left alive ({{g:T/breakdown/Total players alive|6-7}}). In the first 15 s the gap is {{g:T/breakdown/Time since freeze end|0-15 s}}, "
    "which is what would be expected if the additional content of the player tokens is where players are, as positions at the start "
    "of a round differ little between rounds. These slices were defined for version 1.0 rather than for this comparison, and several "
    "of them overlap, so the pattern is better treated as a hypothesis for a later test than as a finding."
)

# ------------------------------------------------------------------ 5.7
PARAS["sentence_sensitivity"] = (
    "Both checks leave the full-scale advantage with an interval that excludes zero and the change with an interval that includes it."
)

# ------------------------------------------------------------------ 6
PARAS["para_practical"] = (
    "It lowers the set models' loss by more, {{x:ens_gain_set}} × 10⁻³ pooled against {{x:ens_gain_agg}} for the selected aggregate "
    "models, because the four fits of a neural network differ from one another more than the four fits of a boosted-tree model do. The "
    "pooled test loss of the selected set-model ensembles is {{x:ens_ll_set}} against {{x:ens_ll_agg}} for the selected aggregate "
    "ensembles, a difference of {{x:ens_gap}} × 10⁻³ ({{x:ens_gap_interval}}, from test-match resampling), which is larger than the "
    "difference between single fits.\n\n"
    "However, the selected aggregate family is XGBoost on {{x:n_xgb_selected_100}} of the seven maps, and XGBoost is the family that "
    "gains least from averaging. Table 9 therefore gives the seed ensembles of every family. The MLP ensemble has a lower test loss "
    "than the XGBoost ensemble, reversing their order as single fits, and an ensemble of the four XGBoost and the four MLP fits has a "
    "test loss of {{x:ens_mix}}, which is {{ai:T/ensemble_families/differences/settransformer minus xgboost+mlp}} × 10⁻³ behind the "
    "Set Transformer ensemble and level with the "
    "Deep Sets ensemble ({{g:T/ensemble_families/differences/deepsets minus xgboost+mlp}}). It should be noted that the mixed ensemble "
    "was not selected on validation data, as validation predictions were not kept for the refitted aggregate models, so it is reported "
    "as a description of the test period rather than as a benchmark result. It indicates that an analyst who is willing to average "
    "models can recover most of the set models' advantage without an individual-player representation.{{HOLDOUT_PRACTICAL}}\n\n"
    "In absolute terms the difference is small on every measure. The advantage of the selected set model as a single fit is about "
    "{{x:pct_of_loss}} of the log loss. The pooled AUC of the two selected ensembles is {{x:auc_set}} and {{x:auc_agg}}, and their "
    "accuracy at a threshold of one half is {{x:acc_set}} and {{x:acc_agg}}. Their forecasts differ by {{x:mean_abs_diff}} percentage "
    "points on average and by ten points or more in {{x:disagree10}} of states (Table B7). In those states the set-model ensemble has "
    "the lower log loss, by {{x:dis10_diff}} × 10⁻³ ({{x:dis10_interval}}), although it is the closer of the two to the outcome in "
    "only {{x:closer10}} of them ({{x:closer10_interval}}). An analyst reviewing rounds would therefore see the two models agree in "
    "almost every state, and where they disagree the set model is not the closer one more often than chance."
)

# ------------------------------------------------------------------ Appendix D
PARAS["appendix_d_ablation"] = (
    "At full scale the set models without player space are level with the selected aggregate model, and the source of the advantage "
    "at 20% is not identified"
)
PARAS["appendix_d_breakdown"] = (
    "Pre-plant minus post-plant difference of {{g:T/breakdown_contrasts/pre-plant minus post-plant with at least two players alive}} "
    "once the states with one player alive are set aside"
)

# ------------------------------------------------------------------ holdout-dependent text (see holdout_text below)
PENDING = "[HOLDOUT SENTENCE PENDING]"


def discussion(holdout_clause):
    return (
        "Against aggregate models that see player height and are tuned at each training scale, the individual-player models of CS2RB "
        "hold a full-scale advantage of about {{a:T/selected/s1#1}} × 10⁻³ in test log loss, which is {{x:share_of_v10}} of the advantage "
        "that version 1.0 reported and about {{x:pct_of_loss}} of the loss. " + holdout_clause + " The advantage does not change "
        "detectably with the amount of training data when each track's selected model is compared, although the later matches give "
        "some indication of a narrowing, and against XGBoost alone it narrows on both periods. At full scale it is about the size of what the set models gain from player positions, and much of that "
        "gain arises on the one map where position includes a level that the version 1.0 aggregate features could not see. At the "
        "smallest scale the advantage is present without player positions and its source is not identified. Thus the answer to the "
        "central question is more modest than the one version 1.0 gave. On this corpus an individual-player representation adds a small "
        "amount to a well-built aggregate model, that amount does not grow detectably over a fivefold range of training data, and its "
        "practical consequence for an analyst reviewing rounds is slight."
    )


def conclusion(holdout_clause):
    return (
        "CS2RB tests how the advantage of individual-player models over aggregate models changes as training data grow. Version 1.0 "
        "reported a persistent advantage of 1.74 × 10⁻³ in test log loss. With aggregate models that see player height and are tuned at "
        "each training scale, and with intervals that include the variation between training runs, the full-scale advantage on the test "
        "period is {{ai:T/selected/s1}} × 10⁻³. " + holdout_clause + " The advantage does not change detectably between 20% and 100% of "
        "the training matches, at full scale it is about the size of what the set models gain from player positions, and in practical "
        "terms it is small. The corpus, the splits, the scripts of both versions, the predictions of every version 1.0 fit and the per-fit "
        "results of this version are public, so that the comparison can be checked and extended, most usefully by tuning the set models, "
        "masking dead player tokens and training across maps."
    )


def holdout_text(H):
    """Returns the holdout-dependent sentences. Filled in after the holdout was scored."""
    if not H:
        return {"para_holdout": PENDING, "sentence_abstract_holdout": PENDING, "discussion_clause": PENDING, "conclusion_clause": PENDING,
                "practical_clause": PENDING}
    holdout_checks(H)
    para = (
        "All three checks that carried a rule were met (Table 6). The selected gap at full scale on the six holdout maps is "
        "{{g:H/C1_C2_selected/s1}}, so the corrected advantage is confirmed on later matches, although its interval comes within "
        "{{x:h_c1_margin}} × 10⁻³ of zero and the estimate is smaller than the {{p:T/selected_six_holdout_maps/s1}} that the same six "
        "maps gave on the original test period. The height summaries lower the loss of XGBoost at its published settings on Nuke by "
        "{{a:H/C3_nuke_height/xgboost published: height minus base}} × 10⁻³ ({{i:H/C3_nuke_height/xgboost published: height minus base}}), "
        "and tuning lowers the loss of XGBoost at 20% by {{a:H/C4_tuning_at_20/xgboost: tuned minus published, height features}} "
        "({{i:H/C4_tuning_at_20/xgboost: tuned minus published, height features}}), so both corrections to the aggregate models carry "
        "over to matches that played no part in choosing them. With the version 1.0 aggregate models the same holdout gives a "
        "full-scale gap of {{g:H/v10_refit_selected/s1}}, close to the −1.73 that version 1.0 published for it, so the reduction of "
        "the advantage is reproduced as well, the selected aggregate model of this version having a holdout loss "
        "{{a:H/aggregate_changes/s1/selected aggregate: v1.1 minus v1.0}} × 10⁻³ lower than its predecessor "
        "({{i:H/aggregate_changes/s1/selected aggregate: v1.1 minus v1.0}}).\n\n"
        "The scaling results on the holdout resemble those of the test period (Table 7, Figure 4). The selected gap is "
        "{{g:H/C1_C2_selected/s0.2}} at 20% and its change to full scale is {{g:H/C1_C2_selected/change}}, an interval whose lower end "
        "sits at zero, so the holdout gives a somewhat stronger indication than the test period that the selected advantage narrows "
        "with data, without establishing it. Against the tuned XGBoost the narrowing is again present for both set models ({{g:H/fixed/deepsets-xgboost/change}} and "
        "{{g:H/fixed/settransformer-xgboost/change}}), and against the tuned MLP it is again absent ({{g:H/fixed/deepsets-mlp/change}} and "
        "{{g:H/fixed/settransformer-mlp/change}}). At full scale the Deep Sets gap against the tuned XGBoost is "
        "{{g:H/fixed/deepsets-xgboost/s1}} and the Set Transformer gap {{g:H/fixed/settransformer-xgboost/s1}}. By map, the full-scale "
        "interval excludes zero on {{x:h_maps_excl}} only (Table B8), and on Nuke the selected gap is "
        "{{g:H/C3_nuke_height/selected set minus v1.1 aggregate}}, against {{g:H/C3_nuke_height/selected set minus v1.0 aggregate}} with "
        "the version 1.0 aggregate models. Thus the holdout supports the corrected result in each respect that was fixed in advance, "
        "while placing the full-scale advantage nearer to zero than the test period did."
    )
    return {
        "para_holdout": para,
        "sentence_abstract_holdout": (
            "On 1,536 later matches, under checks fixed in advance, the corrected full-scale advantage is {{ai:H/C1_C2_selected/s1}} × 10⁻³ "
            "and both corrections to the aggregate models are confirmed."),
        "discussion_clause": (
            "On later matches the advantage is {{ai:H/C1_C2_selected/s1}} × 10⁻³, so on both periods its interval excludes zero by a "
            "small margin only."),
        "conclusion_clause": (
            "On 1,536 later matches it is {{ai:H/C1_C2_selected/s1}} × 10⁻³, and both corrections to the aggregate models are confirmed there."),
        "practical_clause": (
            " On the holdout the same mixed ensemble is level with the Set Transformer ensemble "
            "({{g:H/ensemble_families/differences/settransformer minus xgboost+mlp}}, Table B10)."),
    }


def holdout_checks(H):
    c1 = H["C1_C2_selected"]
    assert -0.2 < c1["s1"]["hi"] < 0, "C1 met, by a small margin"
    assert H["C3_nuke_height"]["xgboost published: height minus base"]["hi"] < 0, "C3 met"
    assert H["C4_tuning_at_20"]["xgboost: tuned minus published, height features"]["hi"] < 0, "C4 met"
    assert abs(c1["change"]["lo"]) < 0.05 and c1["change"]["point"] > 0, "selected change: lower end at zero"
    fx = H["fixed"]
    for s_ in ("deepsets", "settransformer"):
        assert fx[f"{s_}-xgboost"]["change"]["lo"] > 0, "narrowing against XGBoost on the holdout"
        assert not excludes_zero(fx[f"{s_}-mlp"]["change"]), "no narrowing against the MLP on the holdout"
    assert H["v10_refit_selected"]["s1"]["hi"] < 0 and abs(H["v10_refit_selected"]["s1"]["point"] + 1.73) < 0.1, "v1.0 holdout reproduced"
    assert H["aggregate_changes"]["s1"]["selected aggregate: v1.1 minus v1.0"]["hi"] < 0
    assert not excludes_zero(H["ensemble_families"]["differences"]["settransformer minus xgboost+mlp"]), "mixed ensemble level on the holdout"


def build_paras(H):
    h = holdout_text(H)
    P = dict(PARAS)
    P["para_holdout"] = h["para_holdout"]
    P["para_practical"] = P["para_practical"].replace("{{HOLDOUT_PRACTICAL}}", h["practical_clause"])
    P["sentence_abstract_holdout"] = h["sentence_abstract_holdout"]
    P["para_discussion_1"] = discussion(h["discussion_clause"])
    P["para_conclusion"] = conclusion(h["conclusion_clause"])
    return P


# ------------------------------------------------------------------ named values and the checks behind the wording

def adv_interval(r, lo="lo", hi="hi", d=2):
    a, b = sorted((-r[lo], -r[hi]))
    f = lambda v: (MINUS if v < 0 else "") + f"{abs(v):.{d}f}"
    return f"{f(a)} to {f(b)}"


def excludes_zero(r):
    return r["hi"] < 0 or r["lo"] > 0


def checks(T):
    sel = T["selected"]
    assert sel["s1"]["hi"] < 0 and sel["s1"]["hi"] > -0.5, "5.1: excludes zero, not by a wide margin"
    assert not excludes_zero(T["selected_no_nuke"]["s1"]), "5.1: without Nuke includes zero"
    assert not excludes_zero(sel["change"]), "5.2: selected change includes zero"
    assert abs(sel["change"]["hi"]) > abs(sel["s1"]["point"]) and abs(sel["change"]["lo"]) > 0.5 * abs(sel["s1"]["point"]), "5.2: interval width remark"
    fx = T["fixed"]
    for s in ("deepsets", "settransformer"):
        assert fx[f"{s}-xgboost"]["change"]["lo"] > 0, "5.2: narrowing against XGBoost remains"
        assert abs(fx[f"{s}-xgboost"]["change"]["point"]) < 0.5 * 3.27, "5.2: well under half of the published narrowing"
        assert not excludes_zero(fx[f"{s}-mlp"]["change"]), "5.2: no narrowing against the MLP"
        for k in ("s0.2", "s0.5", "s1"):
            assert fx[f"{s}-mlp"][k]["hi"] < 0, "5.2 and 7: set models ahead of the tuned MLP at every scale"
    assert not excludes_zero(fx["deepsets-xgboost"]["s1"]), "5.2: Deep Sets against tuned XGBoost includes zero at full scale"
    ch = T["aggregate_changes"]
    assert ch["s1"]["xgboost tuned minus mlp tuned"]["hi"] < 0 and not excludes_zero(ch["s0.2"]["xgboost tuned minus mlp tuned"]), "5.2: XGBoost against MLP"
    for sc in ("s0.2", "s0.5", "s1"):
        assert not excludes_zero(ch[sc]["mlp: tuning"]) and not excludes_zero(ch[sc]["mlp: height"]), "5.2: the MLP gains little"
    he = T["height_effect_by_map"]
    assert he["de_nuke"]["xgboost"]["hi"] < 0 and he["de_nuke"]["mlp"]["hi"] < 0, "5.3: Nuke height effect"
    others = [m for m in MAPS if m != "de_nuke"]
    assert all(not excludes_zero(he[m][f]) for m in others for f in ("xgboost", "mlp")), "5.3: no other map distinguishable"
    assert max(others, key=lambda m: abs(he[m]["xgboost"]["point"])) == "de_overpass", "5.3: Overpass is the largest of the others"
    assert not any(excludes_zero(T["per_map_selected"][m]["change"]) for m in MAPS), "5.3: no map-level change"
    ab = T["ablation"]
    for s in ("deepsets", "settransformer"):
        assert not excludes_zero(ab["s1"][f"{s} no-space minus selected aggregate"]), "5.4: level at full scale"
        assert ab["s1"][f"{s}: full minus no-space"]["hi"] < 0, "5.4: player space helps at full scale"
        assert not excludes_zero(ab["s0.2"][f"{s}: full minus no-space"]), "5.4: no gain from player space at 20%"
        assert ab["s0.2"][f"{s} no-space minus selected aggregate"]["point"] < -0.8, "5.4: still ahead at 20%"
    assert 0 < ab["s0.2"]["deepsets no-space minus selected aggregate"]["hi"] < 0.2, "5.4: Deep Sets interval just reaches zero"
    assert ab["s0.2"]["settransformer no-space minus selected aggregate"]["hi"] < 0
    bd, bc = T["breakdown"], T["breakdown_contrasts"]
    assert excludes_zero(bc["pre-plant minus post-plant"]) and not excludes_zero(bc["pre-plant minus post-plant with at least two players alive"]), "5.5: plant contrast"
    assert bd["Total players alive|1"]["lo"] > 0, "5.5: one-player states"
    big = ["Players alive (CT v T)|T +2 or more", "Economy (freeze-end equipment)|T richer by 10k+", "Time since freeze end|45-60 s", "Time since freeze end|60-90 s"]
    assert all(bd[k]["hi"] < 0 for k in big), "5.5: named slices exclude zero"
    ranked = sorted((k for k in bd if bd[k]["share_of_states"] >= 0.05 and "Total players" not in k and "Bomb phase" not in k), key=lambda k: bd[k]["point"])
    assert set(ranked[:4]) == set(big), f"5.5: the four largest slices are the ones named: {ranked[:4]}"
    assert not excludes_zero(bd["Time since freeze end|0-15 s"])
    for k in ("round_weighted", "last_10s_removed"):
        assert T["sensitivity"][k]["s1"]["hi"] < 0 and not excludes_zero(T["sensitivity"][k]["change"]), "5.7"
    ed = T["ensemble_families"]["differences"]
    assert ed["mlp minus xgboost"]["hi"] < 0 and ch["s1"]["xgboost tuned minus mlp tuned"]["point"] < 0, "6: MLP ensemble ahead, order reversed"
    assert ed["settransformer minus xgboost+mlp"]["hi"] < 0 and not excludes_zero(ed["deepsets minus xgboost+mlp"]), "6: mixed ensemble"
    assert abs(ed["settransformer minus xgboost+mlp"]["point"]) < 0.5 * abs(T["pooled_ensemble"]["ll_difference"]["point"]), "6: most of the advantage recovered"
    d10 = T["disagreement"]["0.10"]
    assert d10["ll_difference"]["hi"] < 0 and d10["set_closer"]["lo"] < 0.5 < d10["set_closer"]["hi"], "6: disagreement states"
    pe = T["pooled_ensemble"]
    assert abs(pe["ll_difference"]["point"]) > abs(sel["s1"]["point"]), "6: ensemble difference larger than single-fit difference"
    models = {(r["map"], r["scale"]): r for r in T["models"]}
    assert all(models[k]["xgboost"]["cfg"]["max_depth"] in (3, 4, 5) for k in models), "7: XGBoost depth inside its grid"


def extra(T, H, V, x):
    checks(T)
    models = {(r["map"], r["scale"]): r for r in T["models"]}
    n_all = T["counts"]["test_states"]
    n = {m: models[(m, 1.0)]["n_test_states"] for m in MAPS}
    e = {}
    r = T["selected"]["s1"]
    e["boot_interval_s1"] = adv_interval(r, "boot_lo", "boot_hi")
    widths = [(T["selected"][k]["hi"] - T["selected"][k]["lo"]) / (T["selected"][k]["boot_hi"] - T["selected"][k]["boot_lo"]) for k in ("s0.2", "s0.5", "s1", "change")]
    e["widen_min"], e["widen_max"] = f"{min(widths):.1f}", f"{max(widths):.1f}"
    ab1 = T["ablation"]["s1"]
    e["nospace_phrase"] = "level with"
    he = T["height_effect_by_map"]["de_nuke"]["xgboost"]["point"]
    e["nuke_share_height"] = f"{he * n['de_nuke'] / (T['aggregate_changes']['s1']['xgboost: height']['point'] * n_all):.0%}"
    for s, key in (("deepsets", "ds"), ("settransformer", "st")):
        e[f"nuke_share_space_{key}"] = f"{T['ablation_by_map']['de_nuke'][f'{s}: full minus no-space']['point'] * n['de_nuke'] / (ab1[f'{s}: full minus no-space']['point'] * n_all):.0%}"
    three = ["de_dust2", "de_mirage", "de_inferno"]
    e["three_maps_share"] = f"{sum(n[m] for m in three) / n_all:.0%}"
    e["three_maps_max"] = f"{max(abs(T['per_map_selected'][m]['s1']['point']) for m in three):.2f}"
    hw = [(T["per_map_selected"][m]["s1"]["hi"] - T["per_map_selected"][m]["s1"]["lo"]) / 2 for m in MAPS]
    e["map_hw_min"], e["map_hw_max"] = f"{min(hw):.1f}", f"{max(hw):.1f}"
    names = [NAMES[m] for m in MAPS if T["per_map_selected"][m]["s1"]["hi"] < 0]
    e["maps_gap_excl_zero"] = " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]
    one = T["breakdown"]["Total players alive|1"]
    e["n_one_alive"], e["one_alive_share"] = f"{one['states']:,.0f}", f"{one['share_of_states']:.1%}"
    e["n_mlp_256"] = WORDS[sum(models[k]["mlp"]["cfg"]["hidden"][0] == 256 for k in models)]
    from paths import RESULTS, ROOT
    with (RESULTS / "fits.csv").open(encoding="utf-8") as fh:
        fits_rows = list(csv.DictReader(fh))
    sizes = [int(r["n_train_matches"]) for r in fits_rows
             if r["scale"] == "0.2" and r["family"] == "xgboost" and r["features"] == "height" and r["settings"] == "tuned" and r["seed"] == "7"]
    e["rec20_min"], e["rec20_max"] = f"{min(sizes):,}", f"{max(sizes):,}"

    # Permutation-invariant per-map, per-family independent seed-variance check (Section 4.4)
    def _t_ppf975(df):
        if df > 1e6:
            return 1.959963984540054
        c = math.exp(math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)
        lo_t, hi_t = 1.9, 15.0
        for _ in range(55):
            mid = 0.5 * (lo_t + hi_t)
            n_step = 400
            h_step = mid / n_step
            acc = 1.0 + (1.0 + (mid * mid) / df) ** (-(df + 1.0) / 2.0)
            for idx in range(1, n_step):
                xv = idx * h_step
                acc += (4.0 if idx % 2 == 1 else 2.0) * (1.0 + (xv * xv) / df) ** (-(df + 1.0) / 2.0)
            if 0.5 + c * acc * h_step / 3.0 < 0.975:
                lo_t = mid
            else:
                hi_t = mid
        return 0.5 * (lo_t + hi_t)

    def _fmt_ind(pt, se_boot, comps):
        se_tot = math.sqrt(se_boot ** 2 + sum(c ** 2 for c in comps))
        denom = sum(c ** 4 / 3.0 for c in comps)
        dof = (se_tot ** 4 / denom) if denom > 0 else 1e9
        tq = _t_ppf975(dof)
        lo_v, hi_v = pt - tq * se_tot, pt + tq * se_tot
        s = lambda v: (MINUS if v < 0 else "+") + f"{abs(v):.2f}"
        return f"{s(pt)} [{s(lo_v)}, {s(hi_v)}]", hi_v

    test_comps = []
    for m in MAPS:
        wm = n[m] / n_all
        row_m = models[(m, 1.0)]
        test_comps.append(wm * row_m[row_m["selected_set"]]["seed_sd"] * 1e3 / 2.0)
        test_comps.append(wm * row_m[row_m["selected_aggregate"]]["seed_sd"] * 1e3 / 2.0)
    e["ind_seed_test"], _hi_t = _fmt_ind(T["selected"]["s1"]["point"], T["selected"]["s1"]["se_boot"], test_comps)
    assert _hi_t < 0, "4.4: independent seed-SE check excludes zero on test"

    if H:
        vh = json.loads((ROOT / "results" / "holdout" / "holdout_results.json").read_text(encoding="utf-8"))
        hb = json.loads((ROOT / "data_holdout" / "build_report.json").read_text(encoding="utf-8"))["maps"]
        ho_set_sd = {(row["map"], float(row["scale"]), row["model"]): row["optimization_sd_sample"] for row in vh["holdout_model_table"]}
        w_ho = sum(hb[m]["states"] for m in hb)
        ho_comps = []
        for m in hb:
            wm = hb[m]["states"] / w_ho
            row_m = models[(m, 1.0)]
            ho_comps.append(wm * ho_set_sd[(m, 1.0, row_m["selected_set"])] * 1e3 / 2.0)
            vals = [float(r["holdout_log_loss"]) for r in fits_rows
                    if r["map"] == m and float(r["scale"]) == 1.0 and r["family"] == row_m["selected_aggregate"]
                    and r["features"] == "height" and r["settings"] == "tuned"]
            ho_comps.append(wm * float(np.std(vals, ddof=1)) * 1e3 / 2.0)
        e["ind_seed_holdout"], _hi_h = _fmt_ind(H["C1_C2_selected"]["s1"]["point"], H["C1_C2_selected"]["s1"]["se_boot"], ho_comps)
        assert _hi_h < 0, "4.4: independent seed-SE check excludes zero on holdout"
    else:
        e["ind_seed_holdout"] = "[HOLDOUT PENDING]"
    pe = T["pooled_ensemble"]
    e["ens_gap"] = f"{abs(pe['ll_difference']['point']):.2f}"
    e["ens_gap_interval"] = adv_interval(pe["ll_difference"])
    e["ens_gain_set"] = f"{(pe['mean_individual_ll_set'] - pe['ll_set']) * 1e3:.2f}"
    e["ens_gain_agg"] = f"{(pe['mean_individual_ll_aggregate'] - pe['ll_aggregate']) * 1e3:.2f}"
    e["ens_mix"] = f"{T['ensemble_families']['losses']['xgboost+mlp']:.4f}"
    d10 = T["disagreement"]["0.10"]["ll_difference"]
    e["dis10_diff"] = f"{abs(d10['point']) * 1e3:.1f}"
    e["dis10_interval"] = adv_interval({"lo": d10["lo"] * 1e3, "hi": d10["hi"] * 1e3}, d=1)
    unk = T["breakdown"]["Economy (freeze-end equipment)|unknown"]
    e["n_unknown_econ"] = f"{unk['states']:,.0f}"
    if H:
        e["h_c1_margin"] = f"{abs(H['C1_C2_selected']['s1']['hi']):.2f}"
        hm = [NAMES[m] for m in H["per_map_selected"] if H["per_map_selected"][m]["s1"]["hi"] < 0]
        e["h_maps_excl"] = " and ".join(hm) if hm else "no map"
    else:
        e["h_c1_margin"] = e["h_maps_excl"] = "[HOLDOUT PENDING]"
    return e
