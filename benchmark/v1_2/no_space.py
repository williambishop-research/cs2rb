"""Set models without player space against the aggregate models: Nuke, the other maps, the holdout and the change with data.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md.

Player space means the position, view direction and velocity of the individual players. A set model
without it still receives the side, health and alive flag of every player and the 28 released aggregate
features. Fourteen of these summarise where the players are: each side's smallest and mean distance to
each bombsite, its spread, its spread in height and its number of players on a bombsite. The difference
between the full and the no-space model (full_minus_no_space) is therefore what individual positions,
view directions and velocities add to those summaries. It is not the value of all position information.

Why. Version 1.1 reported that a set model without player space is level with the selected aggregate
model on the test period, pooled over seven maps (Section 5.4). The aggregate models receive six height
summaries that the set models do not, so the comparison can differ between Nuke, where height matters
most, and the other maps. This script splits it.

What. For Deep Sets, the Set Transformer and the set family selected for each map and training scale:
  refit_agreement  the refits without player space against the archived version 1.0 predictions
  full_scale       seven comparisons at 100% of the training matches, on both periods, by map group,
                   and the contrast between Nuke and the other maps. Two of them are also given for
                   every single map, and one with the share of Nuke in the pooled difference
  change           the change from 20% to 100% of what player space is worth and of the difference
                   between the no-space models and the selected aggregate model, with and without Nuke.
                   The selected family can differ between the two scales, and selected_aggregate_family
                   shows that the aggregate family does so on four of the seven maps
  change_against_fixed_aggregate
                   the same change for each set family without player space against one aggregate family at
                   both scales, XGBoost or the MLP, so that no change of aggregate family is part of it
  nuke_at_20_percent
                   the no-space models against the selected aggregate model on Nuke at 20%, test period
  seed_order_free  the rows of full_scale and change that include zero in one form of the interval and
                   exclude it in the other. Each distinct interval is counted once. Every row of the file
                   also carries the seed-order-free interval of contrasts.py, which does not depend on how
                   the seeds of unrelated fits are paired
Every row of the output names the predictions it uses. The models without player space are the
archived version 1.0 predictions on the test period and version 1.2 refits on the holdout
(refit_nospace.py describes them). The models with the height summaries are refits on both periods.
For the Set Transformer they exist for Nuke only, so its rows, and those of the selected family, stop
there.

Each map group is scored by itself, as in version 1.1, so only matches played on its maps are
resampled. The contrast between Nuke and the other maps uses one bootstrap of the matches of both.

Run:   python benchmark/v1_2/no_space.py   ->  results/v1_2/no_space.json
Needs: the version 1.1 fits, the packed set-model predictions, runs/v1_full and the 80 archived
       refits in runs/v1_2_fits/nospace (locations in common.py). No state tables.
Time:  about three minutes, several times longer on a busy machine, under 3 GB of memory.
"""
from __future__ import annotations

import numpy as np

import common as C
import contrasts as K
import fit_v11 as F
from common import A, S

NUKE = "de_nuke"
OTHER_FIVE = [m for m in C.HOLDOUT_MAPS if m != NUKE]
OTHER_SIX = [m for m in C.MAPS if m != NUKE]
GROUPS = {"test": {"seven_maps": C.MAPS, "six_maps_without_nuke": OTHER_SIX, "nuke": [NUKE],
                   "six_holdout_maps": C.HOLDOUT_MAPS, "five_holdout_maps_without_nuke": OTHER_FIVE},
          "holdout": {"six_holdout_maps": C.HOLDOUT_MAPS, "nuke": [NUKE], "five_holdout_maps_without_nuke": OTHER_FIVE}}
CONTRASTS = {"test": {"nuke_minus_six_other_maps": OTHER_SIX, "nuke_minus_five_other_holdout_maps": OTHER_FIVE},
             "holdout": {"nuke_minus_five_other_holdout_maps": OTHER_FIVE}}
FAMILIES = [*A.SETS, "selected"]
HEIGHT_REFITS = {"deepsets": C.MAPS, "settransformer": [NUKE]}          # maps that have nospH fits
BATCH = 8192                                                             # scoring batch in models.fit_deep
POSITION_SUMMARIES = [f"{side}_{k}" for k in ("min_dA", "min_dB", "mean_dA", "mean_dB", "spread", "z_spread", "on_site") for side in ("ct", "t")]
assert set(POSITION_SUMMARIES) <= set(F.AGG_COLS) and len(F.AGG_COLS) == 28      # the no-space models keep these

PREDICTIONS = {
    "full": {"test": "archived version 1.0 set models (runs/v1_full)",
             "holdout": "archived version 1.0 set models (runs/holdout_v1, read through the packed holdout_<map>.npz)"},
    "no_space": {"test": "archived version 1.0 ablation (runs/ablation_spatial, read through the packed nospace_<map>.npz)",
                 "holdout": "version 1.2 refits (runs/v1_2_fits/nospace/nosp_<family>_<map>_<seed>.npz)"},
    "no_space_height": {"test": "version 1.2 refits (runs/v1_2_fits/nospace/nospH_<family>_<map>_<seed>.npz)",
                        "holdout": "version 1.2 refits (runs/v1_2_fits/nospace/nospH_<family>_<map>_<seed>.npz)"},
    "aggregate": {s: "version 1.1 aggregate model selected for each map and training scale (tuned, 34 features)" for s in GROUPS},
    "mlp": {s: "version 1.1 MLP (tuned, 34 features)" for s in GROUPS},
    "xgboost": {s: "version 1.1 XGBoost (tuned, 34 features)" for s in GROUPS},
}
SET_ROLES = ("full", "no_space", "no_space_height")
COMPARISONS = {
    "no_space_minus_aggregate": ("no_space", "aggregate"),
    "full_minus_no_space": ("full", "no_space"),
    "full_minus_aggregate": ("full", "aggregate"),
    "no_space_minus_mlp": ("no_space", "mlp"),
    "no_space_height_minus_aggregate": ("no_space_height", "aggregate"),
    "no_space_height_minus_no_space": ("no_space_height", "no_space"),
    "full_minus_no_space_height": ("full", "no_space_height"),
}
FIXED_AGGREGATE = {f"no_space_minus_{a}": ("no_space", a) for a in A.AGGS}     # one aggregate family at every scale
BY_MAP = ["no_space_minus_aggregate", "full_minus_no_space"]             # comparisons that are also given for single maps


def refit(split: str, m: str, kind: str, family: str, seed: int) -> np.ndarray:
    with np.load(C.FITS12 / "nospace" / f"{kind}_{family}_{m}_{seed}.npz") as z:
        return z[f"p_{split}"]


def refit_losses(split: str, m: str, kind: str, family: str) -> np.ndarray:
    key = (split, m, kind, family)
    if key not in A._memo:
        y = A.D.y(split, m)
        A._memo[key] = np.column_stack([S.loss(y, refit(split, m, kind, family, s)) for s in C.SEEDS])
    return A._memo[key]


def family_on(family: str, m: str, scale: float) -> str:
    return A.D.selected_set(m, scale) if family == "selected" else family


def losses(split: str, m: str, scale: float, family: str, role: str) -> np.ndarray:
    """Losses [states, seeds] of one role in a comparison, from the predictions that PREDICTIONS names."""
    if role == "aggregate":
        return A.L(split, m, scale, "agg_sel")
    if role in A.AGGS:
        return A.L(split, m, scale, f"{role}:tuned:height")
    fam = family_on(family, m, scale)
    if role == "full":
        return A.L(split, m, scale, fam)
    if role == "no_space" and split == "test":
        return A.L(split, m, scale, f"{fam}_nospace")
    assert scale == 1.0, "the refits are at 100% of the training matches"
    return refit_losses(split, m, "nosp" if role == "no_space" else "nospH", fam)


def terms(comparison: str, column: str = "s1") -> list:
    """The signed losses that make up a row: (sign, share of the training matches, role)."""
    a, b = (COMPARISONS | FIXED_AGGREGATE)[comparison]
    at = {"s0.2": [(1, 0.2, a), (-1, 0.2, b)], "s1": [(1, 1.0, a), (-1, 1.0, b)]}
    return at[column] if column != "change" else at["s1"] + [(-sign, scale, role) for sign, scale, role in at["s0.2"]]


def difference(split: str, family: str, parts: list):
    """The function that gives the difference of one map, [states, seeds]."""
    return lambda m: sum(sign * losses(split, m, scale, family, role) for sign, scale, role in parts)


def state_weights(split: str, maps, sign: int = 1) -> dict:
    """The weight of one state of each map in the mean over all states of these maps."""
    n = sum(len(A.D.y(split, m)) for m in maps)
    return {m: sign / n for m in maps}


def seed_losses(split: str, family: str, parts: list, weights: dict, by_family: bool = True) -> np.ndarray:
    """Contributions to a row, one column per seed, as in contrasts.py: one line per map, model family and scale.
    `weights` gives the weight of a state of each map. Every fit has its own line if by_family is false."""
    lines = {}
    for m, w in weights.items():
        for sign, scale, role in parts:
            key = (m, scale, "set" if by_family and role in SET_ROLES else role)
            lines[key] = lines.get(key, 0.0) + sign * w * losses(split, m, scale, family, role).sum(axis=0) * 1e3
    return np.array(list(lines.values()))


def order_free(split: str, family: str, parts: list, weights: dict, rec: dict) -> dict:
    """The seed-order-free form of `rec`, with the fields that contrasts.py gives."""
    lines, fits = (seed_losses(split, family, parts, weights, by_family) for by_family in (True, False))
    assert abs(lines.mean(axis=1).sum() - rec["point"]) < 1e-9, (split, family, parts)
    variances = lines.var(axis=1, ddof=1) / 4
    lo, hi, dof = K.t_interval(rec["point"], rec["se_boot"], variances)
    out = {"point": rec["point"], "lo": lo, "hi": hi, "se_match": rec["se_boot"], "se_seed": np.sqrt(variances.sum()), "dof": dof}
    out["changes_side"] = K.excludes_zero(out) != K.excludes_zero(rec)
    if len(fits) > len(lines):
        lo, hi, _ = K.t_interval(rec["point"], rec["se_boot"], fits.var(axis=1, ddof=1) / 4)
        out["all_fits_independent"] = {"lo": lo, "hi": hi}
    return out


def estimate(split: str, family: str, named: dict, maps) -> dict:
    """The pooled rows of `named` (name -> terms) over some maps, with both intervals."""
    rows = A.run(split, [(n, difference(split, family, parts)) for n, parts in named.items()], maps)
    for n, rec in rows.items():
        rec["order_free"] = order_free(split, family, named[n], state_weights(split, maps), rec)
    return rows


def available(family: str, comparison: str, maps) -> bool:
    return "no_space_height" not in COMPARISONS[comparison] or all(m in HEIGHT_REFITS[family_on(family, m, 1.0)] for m in maps)


def contrast(split: str, family: str, named: dict, others: list) -> dict:
    """Nuke minus the other maps for every comparison, from one bootstrap over the matches of all these maps."""
    both = [(f"{side}|{n}", difference(split, family, parts)) for side in ("nuke", "others") for n, parts in named.items()]
    weights = {name: (lambda m, on_nuke=name.startswith("nuke|"): np.full(len(A.D.y(split, m)), float((m == NUKE) == on_nuke))) for name, _ in both}
    rows, draws, seed_points = A.run(split, both, [NUKE, *others], weights=weights, return_draws=True)
    out, k = {}, len(named)
    signed_weights = state_weights(split, [NUKE]) | state_weights(split, others, sign=-1)
    for i, (n, parts) in enumerate(named.items()):
        nuke, other = rows[f"nuke|{n}"], rows[f"others|{n}"]
        out[n] = S.combine((nuke["point"] - other["point"]) / 1e3, draws[:, i] - draws[:, k + i], seed_points[i] - seed_points[k + i])
        out[n].update(states_nuke=nuke["states"], states_others=other["states"], matches=nuke["matches"],
                      order_free=order_free(split, family, parts, signed_weights, out[n]))
    return out


def by_map(split: str, family: str) -> dict:
    """The comparisons of BY_MAP on every single map, with what each map contributes to the pooled difference."""
    maps, out = C.SPLIT_MAPS[split], {n: {} for n in BY_MAP}
    n_all = sum(len(A.D.y(split, m)) for m in maps)
    for m in maps:
        for n, rec in estimate(split, family, {n: terms(n) for n in BY_MAP}, [m]).items():
            share = rec["states"] / n_all
            out[n][m] = {**rec, "share_of_states": share, "contribution": rec["point"] * share}
    return out


def nuke_share(split: str, family: str) -> dict:
    """The share of Nuke in the states and in the summed value of player space, a ratio of two estimates."""
    maps, value = C.SPLIT_MAPS[split], difference(split, family, terms("full_minus_no_space"))
    specs = [("nuke", lambda m: value(m) * (m == NUKE)), ("pooled", value)]
    rows, draws, seed_points = A.run(split, specs, maps, return_draws=True)
    share = draws[:, 0] / draws[:, 1]
    return {"states": len(A.D.y(split, NUKE)) / rows["pooled"]["states"],
            "difference": {"point": rows["nuke"]["point"] / rows["pooled"]["point"], "boot_lo": np.quantile(share, .025),
                           "boot_hi": np.quantile(share, .975), "seed_points": seed_points[0] / seed_points[1]}}


def full_scale(split: str, family: str) -> dict:
    """Every comparison at 100% of the training matches, by map group, with the Nuke contrasts."""
    out = {}
    for name, (a, b) in COMPARISONS.items():
        out[name] = {"predictions": {role: PREDICTIONS[role][split] for role in (a, b)}, "groups": {}, "contrasts": {}}
    for group, maps in GROUPS[split].items():
        for n, row in estimate(split, family, {n: terms(n) for n in COMPARISONS if available(family, n, maps)}, maps).items():
            out[n]["groups"][group] = row
    for label, others in CONTRASTS[split].items():
        for n, row in contrast(split, family, {n: terms(n) for n in COMPARISONS if available(family, n, [NUKE, *others])}, others).items():
            out[n]["contrasts"][label] = row
    for n, rows in by_map(split, family).items():
        out[n]["by_map"] = rows
    out["full_minus_no_space"]["nuke_share"] = nuke_share(split, family)
    return out


def change(family: str, comparisons) -> dict:
    """Test period, 20% and 100% of the training matches and the change between them."""
    return {n: {"predictions": {role: PREDICTIONS[role]["test"] for role in (COMPARISONS | FIXED_AGGREGATE)[n]},
                "groups": {g: estimate("test", family, {column: terms(n, column) for column in ("s0.2", "s1", "change")}, GROUPS["test"][g])
                           for g in ("seven_maps", "six_maps_without_nuke")}}
            for n in comparisons}


def nuke_at_20_percent() -> dict:
    """The no-space models against the selected aggregate model on Nuke at 20% of the training matches, test period."""
    n = "no_space_minus_aggregate"
    return {"comparison": n, "predictions": {role: PREDICTIONS[role]["test"] for role in COMPARISONS[n]},
            "aggregate_family": A.D.selected_agg(NUKE, 0.2),
            "by_family": {f: estimate("test", f, {"s0.2": terms(n, "s0.2")}, [NUKE])["s0.2"] for f in A.SETS}}


def order_free_intervals(result: dict) -> dict:
    """The seed-order-free interval of every distinct row of full_scale and change. Three kinds of row repeat another one
    and are left out: the 100% rows of the change block and the Nuke rows of the by_map blocks, which are also in the map
    groups, and the rows of the selected family on one map, which are those of the set family selected there."""
    out = {}
    for split, families in result["full_scale"].items():
        for family, comparisons in families.items():
            for n, block in comparisons.items():
                rows = block["groups"] | block["contrasts"] | {m: r for m, r in block.get("by_map", {}).items() if m != NUKE}
                one_map = {*C.MAPS, "nuke"} if family == "selected" else set()
                out |= {f"{split}|{family}|{n}|{where}|s1": r["order_free"] for where, r in rows.items() if where not in one_map}
    for family, comparisons in result["change"].items():
        for n, block in comparisons.items():
            out |= {f"test|{family}|{n}|{g}|{column}": rows[column]["order_free"] for g, rows in block["groups"].items() for column in ("s0.2", "change")}
    assert len({tuple(round(r[k], 9) for k in ("point", "lo", "hi")) for r in out.values()}) == len(out), "an interval is counted twice"
    return out


def independent_fits_change_side(intervals: dict) -> dict:
    """The rows whose all_fits_independent interval includes zero and whose seed-order-free interval does not, or the reverse."""
    return {k: "excludes zero" if K.excludes_zero(r["all_fits_independent"]) else "includes zero" for k, r in intervals.items()
            if "all_fits_independent" in r and K.excludes_zero(r["all_fits_independent"]) != K.excludes_zero(r)}


def refit_agreement() -> dict:
    """The nosp refits against the archived version 1.0 predictions, fit by fit, on the test period."""
    fits = []
    for m in C.HOLDOUT_MAPS:
        y = A.D.y("test", m)
        for family in A.SETS:
            for seed in C.SEEDS:
                archived = A.D._cache(f"nospace_{m}.npz", "test", m)[f"{m}__s1__seed{seed}__{family}_nospace"]
                new = refit("test", m, "nosp", family, seed)
                apart = np.abs(new.astype(np.float64) - archived)
                full_batches = len(y) // BATCH * BATCH
                old_ll, new_ll = float(S.loss(y, archived).mean()), float(S.loss(y, new).mean())
                fits.append({"map": m, "family": family, "seed": seed, "states": len(y), "states_that_differ": int((apart > 0).sum()),
                             "states_that_differ_before_last_batch": int((apart[:full_batches] > 0).sum()),
                             "max_probability_difference": float(apart.max()), "log_loss_archived": old_ll, "log_loss_refit": new_ll,
                             "log_loss_difference": new_ll - old_ll})
    return {"what": "nosp refits against the archived version 1.0 predictions without player space, test period, 100% of the training "
                    "matches, six holdout maps. Log loss here is not multiplied by 1000. The refits score the test and holdout rows in one "
                    f"pass in batches of {BATCH}, so the last test rows fall in a batch of another size, which can change the last digit "
                    "of a prediction. All rows before that batch agree exactly if states_that_differ_before_last_batch is 0.",
            "fits": len(fits), **{k: sum(f[k] for f in fits) for k in ("states", "states_that_differ", "states_that_differ_before_last_batch")},
            "identical_fits": sum(f["states_that_differ"] == 0 for f in fits),
            "max_probability_difference": max(f["max_probability_difference"] for f in fits),
            "max_abs_log_loss_difference": max(abs(f["log_loss_difference"]) for f in fits), "by_fit": fits}


def assert_reported(result: dict) -> None:
    """Rows that version 1.1 already reported must come out the same."""
    rows = result["full_scale"]
    test, holdout = C.reported("test"), C.reported("holdout")
    selected = {s: rows[s]["selected"]["full_minus_aggregate"]["groups"] for s in rows}
    pairs = [(selected["test"]["seven_maps"], test["selected"]["s1"]), (selected["test"]["six_maps_without_nuke"], test["selected_no_nuke"]["s1"]),
             (selected["test"]["six_holdout_maps"], test["selected_six_holdout_maps"]["s1"]),
             (selected["test"]["nuke"], test["per_map_selected"][NUKE]["s1"]),
             (selected["holdout"]["six_holdout_maps"], holdout["C1_C2_selected"]["s1"]),
             (selected["holdout"]["nuke"], holdout["per_map_selected"][NUKE]["s1"])]
    for f in A.SETS:
        gain, lead = (result["change"][f][n]["groups"]["seven_maps"] for n in ("full_minus_no_space", "no_space_minus_aggregate"))
        for s in ("s0.2", "s1"):
            pairs += [(gain[s], test["ablation"][s][f"{f}: full minus no-space"]),
                      (lead[s], test["ablation"][s][f"{f} no-space minus selected aggregate"])]
        fixed = result["change_against_fixed_aggregate"][f]
        pairs += [(fixed[f"no_space_minus_{a}"]["groups"]["seven_maps"][s], test["ablation"][s][f"{f} no-space minus {a}"])
                  for a in A.AGGS for s in ("s0.2", "s1")]
        full = rows["test"][f]
        pairs += [(full["no_space_minus_mlp"]["groups"]["seven_maps"], test["ablation"]["s1"][f"{f} no-space minus mlp"]),
                  (full["full_minus_no_space"]["groups"]["nuke"], test["ablation_by_map"][NUKE][f"{f}: full minus no-space"]),
                  (full["full_minus_no_space"]["groups"]["six_maps_without_nuke"], test["ablation_no_nuke"][f"{f}: full minus no-space"])]
    for new, old in pairs:
        assert all(abs(new[k] - old[k]) < 1e-9 for k in ("point", "lo", "hi")), (new, old)


def main():
    result = {
        "status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md.",
        "units": "Log loss x 1e-3 unless a field says otherwise. Each row is the first model minus the second, so a negative value favours "
                 "the first. A change is the value at 100% of the training matches minus the value at 20%. In the change block a negative "
                 "change of full_minus_no_space means that player space is worth more with more data, and a positive change of "
                 "no_space_minus_aggregate means that the no-space models move towards, or past, the selected aggregate model. "
                 "The family of that model can differ between 20% and 100% (selected_aggregate_family), so this change is not measured "
                 "against one fixed family. change_against_fixed_aggregate gives it against XGBoost and against the MLP. In by_map, "
                 "contribution is the difference times the share of the map in the states, so the contributions add up to the pooled row.",
        "interval": "95%, version 1.1 method: match bootstrap and four-seed spread combined, t quantile (benchmark/v1_1/score_v11.py). "
                    "Each map group resamples the matches played on its maps. No correction for multiple comparisons.",
        "order_free": "95%, with the same match component and one seed variance for every map, model family and training scale "
                      "(benchmark/v1_2/contrasts.py), so that it does not depend on how the seeds of unrelated fits are paired. The "
                      "difference of two fits of one set family on the same map and scale is taken seed by seed. The full and the no-space "
                      "fit of a seed start from the same weights and see the training rows in the same order. A fit with the height "
                      "summaries has more inputs to its final layers. It starts from the same player-encoder weights, but the starting "
                      "weights of its final layers and the order of its training rows differ. changes_side is true if the seed-order-free "
                      "interval (lo and hi) includes zero and the version 1.1 interval does not, or the reverse. Where a difference is taken "
                      "seed by seed, all_fits_independent also gives the interval with one variance for every fit. changes_side does not "
                      "refer to that interval. In seed_order_free, all_fits_independent_differs lists the rows where that interval "
                      "includes zero and the seed-order-free interval does not, or the reverse.",
        "nuke_share": "The share of Nuke in the states of the pooled row, and in its summed loss difference. The second is a ratio of two "
                      "estimates and is a point estimate only: boot_lo and boot_hi are the 95% range over match resampling, without seed "
                      "variation, and seed_points holds the ratio of each seed. Whether player space is worth more on Nuke than elsewhere "
                      "is tested by the contrasts of full_minus_no_space.",
        "models": {"full": "set model with all player features and the 28 released aggregate features",
                   "no_space": "the same architecture refitted with position, view direction and velocity of every player set to zero in every split. "
                               "It keeps the side, health and alive flag of every player and the 28 released aggregate features, "
                               f"{len(POSITION_SUMMARIES)} of which summarise player positions (position_summaries_kept: distances to the "
                               "bombsites, spread, spread in height, and players on a bombsite). full_minus_no_space is therefore what the "
                               "individual positions, view directions and velocities add to those summaries, not the value of all position "
                               "information",
                   "no_space_height": "the no-space model refitted with the six height summaries added to its 28 aggregate features",
                   "aggregate": "the aggregate family with the lower validation loss on each map and training scale (34 features, tuned). It can "
                                "differ between 20% and 100%, so a change can include a change of aggregate family",
                   "mlp": "the MLP on every map and training scale (34 features, tuned)",
                   "xgboost": "XGBoost on every map and training scale (34 features, tuned)",
                   "selected": "in the rows of the selected family, the set family that version 1.0 selected for the map and training scale. "
                               "It can differ between 20% and 100%, so a change for the selected family can include a change of family"},
        "position_summaries_kept": POSITION_SUMMARIES,
        "map_groups": GROUPS,
        "selected_family": {f"s{s:g}": {m: A.D.selected_set(m, s) for m in C.MAPS} for s in (0.2, 1.0)},
        "selected_aggregate_family": {f"s{s:g}": {m: A.D.selected_agg(m, s) for m in C.MAPS} for s in (0.2, 1.0)},
        "maps_with_height_refits": HEIGHT_REFITS,
        "rows_left_out": "Groups and contrasts that need a height refit on a map without one are absent. For the Set Transformer and the "
                         "selected family that leaves Nuke. Nothing is extrapolated.",
        "refit_agreement": refit_agreement(),
        "full_scale": {}, "change": {f: change(f, ("full_minus_no_space", "no_space_minus_aggregate")) for f in FAMILIES},
        "change_against_fixed_aggregate": {f: change(f, FIXED_AGGREGATE) for f in A.SETS},
        "nuke_at_20_percent": nuke_at_20_percent()}
    for split in GROUPS:
        C.assert_baseline(split)
        result["full_scale"][split] = {f: full_scale(split, f) for f in FAMILIES}
        A._memo.clear()
    assert_reported(result)
    intervals = order_free_intervals(result)
    result["seed_order_free"] = {
        "counted": "Every distinct interval of full_scale and change, once. The 100% rows of change, the Nuke rows of by_map and the rows of "
                   "the selected family on one map repeat other rows and are left out. change_against_fixed_aggregate and "
                   "nuke_at_20_percent are not counted. Their rows give changes_side themselves.",
        **K.count_changes(intervals), "all_fits_independent_differs": independent_fits_change_side(intervals)}
    print("written", C.write("no_space", result).name)


if __name__ == "__main__":
    main()
