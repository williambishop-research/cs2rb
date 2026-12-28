"""Further contrasts between the archived fits: the two aggregate families, single maps, seed variation, ensembles and grids.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md and has no correction for multiple comparisons, so the output is descriptive.

For the test period and the holdout:
  xgboost_minus_mlp      the tuned XGBoost minus the tuned MLP at each training scale, and the change
                         from 20% to 100%, which tests directly whether the two families scale differently
  without_one_map        the selected gap with each map left out in turn
  interval_widths        version 1.1 interval width over match-only bootstrap width, and seed over match standard error
  loss_and_scale         mean loss of the selected models at each scale, and its change from 20% to 100%
  ensembles              four-seed ensembles at full scale: gaps, and gaps as a share of the loss. The intervals are from
                         match resampling only
  disagreement           states where two ensembles differ by ten points or more, and their spread over rounds
For the test period:
  v10_aggregate_rule     the aggregate ensemble of version 1.0 (its own rule on its own fits) beside that of version
                         1.1. The two differ in the rule and in the fits, so a third entry gives the families
                         that the version 1.0 rule chose with the version 1.1 fits
For the printed results:
  seed_order_free        the check of Section 4.4, an interval that does not depend on how the seeds of unrelated
                         fits are paired, for the intervals that version 1.1 printed, and counts of the intervals
                         that include zero in one form and exclude it in the other
  weighted_rows          the same check for the selected gap when states are weighted or removed: equal weight for every
                         round, without the last 10 s of each round (the rule of version 1.0, and on the test period also
                         that of version 1.1), and without the rounds that carry one flag, or any flag, of
                         evidence/quality_flags.parquet. Each row gives the states and rounds that it removes
  seed_correlation       how closely the losses of two fits with the same seed move together on the same map
  seed_effects_across_maps  whether a seed moves the loss of one model family in the same direction on different maps
  seed_pairing           how often random pairings of the seeds would leave zero outside the full-scale interval
  tuning_grid            how often the chosen settings sit at the edge of their grid

exclusions.py describes the checks of weighted_rows and gives the full records of most of them. The records of the 10 s
rule of version 1.1 and of the missing plant flag are in results/v1_1 (results_test.json under sensitivity, and
posthoc_plant_flag.json). equipment_missing, clock_starts_too_early and equipment_value_too_high are flags that no other
script removes one at a time.

The seed-order-free interval replaces the variance of four totals, which pair the seeds of all fits by index, with a
sum of variances, one per map, model family and training scale (state share x seed SD / 2, squared). The match
component is the same. It makes two choices about fits that share a seed.

Fits of one family on the same map and scale share the seed and the training rows, for example Deep Sets with and
without player space. Their losses can move together, as seed_correlation shows for Deep Sets and the MLP, so their
difference is taken seed by seed before the variance. The same rule is applied to all four families for consistency,
although the Set Transformer and XGBoost show no clear relation there. A relation is called clear here if its p is below
0.05. For the tuned MLP with height features against the published MLP without them the relation is clear at 50% and 100%
of the training matches and not at 20%. Fits of one family at 20% and 100% show no clear relation and are kept apart.
Where two fits share a variance in this way, all_fits_independent gives the interval with one variance for each fit
instead.

Fits of one family on different maps share the seed too. They use the same random numbers, and networks of equal size
start from the same weights, but they are trained on different matches. The seed-order-free form counts their seed
effects as unrelated. seed_effects_across_maps checks this for each family, with little power because there are only
four seeds. Its ratio is 1 on average for unrelated effects and larger if a seed moves the maps in one direction. At
100% no family shows a clear relation on either period. At 20% the ratio is above 1 for every family on both periods,
which score the same fits. For XGBoost on the holdout it is larger than chance explains (4.2, p = 0.0001). For the Set
Transformer there it is also high (2.8, p = 0.02). That is weaker evidence, because about one of the 24 checks would fall
below 0.05 by chance. At 20%, and for the change from 20% to 100%, the seed-order-free interval can therefore be too
narrow, while the interval of version 1.1 keeps such a relation. A row at 20% that excludes zero in the seed-order-free
form only should not be read as evidence of a difference.

The seed-by-seed rule decides whether two of the intervals that version 1.1 printed exclude zero in the seed-order-free
form. They do so when the difference is taken seed by seed, and include zero when every fit has its own variance
(depends_on_family_rule):
  The selected aggregate model of version 1.1 minus that of version 1.0 at 20%, test period (Table B3). The two share a
  family on five maps, each time the MLP, and at 20% the relation between these fits is not clear. The interval that
  version 1.1 printed includes zero. This difference should not be described as one that excludes zero.
  Deep Sets with minus without player space at 100%, test period without Nuke (Section 5.4). Over all seven maps the
  relation between these fits is clear at 100%. On the six maps without Nuke, which this interval uses, it is of similar
  size but just short of clear (r = 0.59, p = 0.05). The interval that version 1.1 printed excludes zero as well.
breakdowns.py lists the rows for single game situations that depend on the rule in the same way.

The counts cover seven groups. The first is Tables 3, 4, 5 and 7, which include checks C1 and C2. The second is every
other interval that version 1.1 printed for a difference over all states of a map or a period (Tables 6, B3, B4, B5 and
B8, and Sections 5.1 to 5.4 and 5.6). The next three are the 50% gaps of the Table 7 pairs, without_one_map and
xgboost_minus_mlp. The last two are weighted_rows on the test period, which includes every row that version 1.1 printed
in Table B9, and on the holdout. A flag that marks no state of a period changes nothing there, so its row repeats the
selected gap. Such a row is left out of the counts and named under left_out. The groups overlap: the test period without
Overpass is a row of Table 7, for example. breakdowns.py makes the same check for the game situations (Table B6).

The gaps of the selected ensembles given here (ensembles) have intervals from match resampling only. ensemble_seeds.py
adds seed variation to them (selected_ensembles) and to the ensemble differences of Tables 9 and B10. With it, the gap to
the XGBoost plus MLP ensemble on the test period (-0.49) no longer excludes zero, so it should not be described as one that
does. The gap with the version 1.0 fits (version_1_0 under v10_aggregate_rule) has no seed component in either file.

Run:   python benchmark/v1_2/contrasts.py   ->  results/v1_2/contrasts.json
Needs: the version 1.1 fits, the packed set-model predictions, runs/v1_full and data/states (locations in common.py),
       data/, data_holdout/ and evidence/quality_flags.parquet.
Time:  three to nine minutes, under 2 GB of memory.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

import common as C
from common import A, S

XGB, MLP = "xgboost:tuned:height", "mlp:tuned:height"
MIX = "xgboost+mlp"
FIXED = {f"{s}-{a}": (s, f"{a}:tuned:height") for s in A.SETS for a in A.AGGS}
SELECTED, V10_REFIT, V10_HEIGHT = ("set_sel", "agg_sel"), ("set_sel", "agg_v10"), ("set_sel", "agg_v10_height")
SCALE = {"s0.2": 0.2, "s0.5": 0.5, "s1": 1.0}
COLUMNS = [*SCALE, "change"]
WEIGHTED_COLUMNS = ("s0.2", "s1", "change")
N_PAIRINGS, PAIRING_SEED = 100_000, 42
FOUR_TABLES = {"Table 3", "Table 4", "Table 5", "Table 7"}
DISAGREE = 0.10
NO_SPACE_GAIN = {s: f"{s}: full minus no-space" for s in A.SETS}
CORRECTED = "selected aggregate: v1.1 minus v1.0"
# the printed intervals that exclude zero only if two fits of one family are taken seed by seed (see the docstring)
DEPEND_ON_FAMILY_RULE = {f"test|{CORRECTED}|s0.2", f"test|{NO_SPACE_GAIN['deepsets']}, without de_nuke|s1"}


# ------------------------------------------------------------------ seed variation

def t_interval(point, se_match, seed_variances):
    """Interval of version 1.1 for seed variances on the last axis, each with three degrees of freedom."""
    v = np.asarray(seed_variances, dtype=float)
    se = np.sqrt(se_match ** 2 + v.sum(axis=-1))
    dof = se ** 4 / (v ** 2 / 3).sum(axis=-1)
    half = stats.t.ppf(0.975, dof) * se
    return point - half, point + half, dof


@lru_cache(maxsize=None)
def family_of(m, scale, model):
    """The model family behind a name that analyse_v11.py understands."""
    if model == "set_sel":
        return A.D.selected_set(m, scale)
    if model == "agg_sel":
        return A.D.selected_agg(m, scale)
    if model in ("agg_v10", "agg_v10_height"):
        return A.D.v10_aggregate(m, scale)
    return model.split(":")[0].removesuffix("_nospace")


def seed_losses(split, maps, a, b, column, by_family=True, weight=None):
    """Contributions to a pooled gap or change: one row per map, model family and scale, one column per seed.
    Models of one family share a row, so that their difference is taken seed by seed, unless by_family is false.
    `weight(m)` gives one weight per state, as in common.weighted_selected. Without it all states count the same."""
    n = {m: len(A.D.y(split, m)) if weight is None else weight(m).sum() for m in maps}

    def mean(m, scale, model):
        losses = A.L(split, m, scale, model)
        return losses.mean(axis=0) if weight is None else (losses * weight(m)[:, None]).sum(axis=0) / n[m]

    terms = [(1, SCALE[column], a), (-1, SCALE[column], b)] if column in SCALE else [(1, 1.0, a), (-1, 1.0, b), (-1, 0.2, a), (1, 0.2, b)]
    rows = {}
    for m in maps:
        for sign, scale, model in terms:
            key = (m, scale, family_of(m, scale, model) if by_family else model)
            rows[key] = rows.get(key, 0.0) + sign * mean(m, scale, model) * n[m] / sum(n.values()) * 1e3
    return np.array(list(rows.values()))


def excludes_zero(r):
    return r["lo"] > 0 or r["hi"] < 0


def order_free(split, maps, a, b, column, rec, weight=None):
    """The seed-order-free form of `rec`, an estimate for the models a and b."""
    return order_free_form(*(seed_losses(split, maps, a, b, column, by_family, weight) for by_family in (True, False)), rec)


def order_free_form(rows, fits, rec):
    """The estimate of `rec` with one seed variance per line of `rows`. `rows` and `fits` hold its contributions, one
    column per seed, with one line for each family and for each fit. changes_side is true if this interval includes
    zero and the interval of `rec` does not, or the reverse. The point estimate, and so its sign, is the same in both."""
    assert abs(rows.mean(axis=1).sum() - rec["point"]) < 1e-9, rec
    var = rows.var(axis=1, ddof=1) / 4
    lo, hi, dof = t_interval(rec["point"], rec["se_boot"], var)
    out = {"point": rec["point"], "lo": lo, "hi": hi, "se_match": rec["se_boot"], "se_seed": np.sqrt(var.sum()), "dof": dof}
    out["changes_side"] = excludes_zero(out) != excludes_zero(rec)
    if len(fits) > len(rows):
        lo, hi, _ = t_interval(rec["point"], rec["se_boot"], fits.var(axis=1, ddof=1) / 4)
        out["all_fits_independent"] = {"lo": lo, "hi": hi}
    return out


def with_order_free(split, maps, a, b):
    rows = A.gaps_and_change(split, a, b, maps)
    for column, rec in rows.items():
        rec["order_free"] = order_free(split, maps, a, b, column, rec)
    return rows


def printed_intervals(T, H):
    """The rows of Tables 3, 4, 5 and 7: where each column is printed, period, maps, name, pair and reported records.
    Check C1 is the holdout gap at 100%, and C2 the holdout gap at 20% and its change (first row of Table 7). Version 1.1
    printed no 50% gaps for the pairs of Table 7, so those have no place."""
    test, six = C.MAPS, C.HOLDOUT_MAPS
    table_4 = {c: ["Table 4"] for c in COLUMNS}
    tables_3_and_4 = {**table_4, "s1": ["Table 3", "Table 4"]}
    selected = {c: [*tables, "Table B5"] for c, tables in tables_3_and_4.items()}
    yield {"s1": ["Table 3"]}, "test", test, "v1.0 aggregate families with height features", V10_HEIGHT, T["v10_height_selected"]
    yield selected, "test", test, "selected", SELECTED, T["selected"]
    yield tables_3_and_4, "test", test, "v1.0 aggregate models", V10_REFIT, T["v10_refit_selected"]
    for k, pair in FIXED.items():
        yield table_4, "test", test, k, pair, T["fixed"][k]
    for s in A.SETS:
        for name, pair in ((NO_SPACE_GAIN[s], (s, f"{s}_nospace")), (f"{s} no-space minus selected aggregate", (f"{s}_nospace", "agg_sel")),
                           (f"{s} no-space minus v1.0 mlp", (f"{s}_nospace", "mlp:published:base"))):
            yield {c: ["Table 5"] for c in ("s0.2", "s1")}, "test", test, name, pair, {c: T["ablation"][c][name] for c in ("s0.2", "s1")}
    table_7 = {"s0.2": ["Table 7"], "s0.5": [], "s1": ["Table 7"], "change": ["Table 7"]}
    with_checks = {"s0.2": ["Table 7", "C2"], "s0.5": [], "s1": ["Table 7", "C1"], "change": ["Table 7", "C2"]}
    yield with_checks, "holdout", six, "selected", SELECTED, H["C1_C2_selected"]
    yield table_7, "test", six, "selected, six holdout maps", SELECTED, T["selected_six_holdout_maps"]
    yield table_7, "holdout", six, "v1.0 aggregate models", V10_REFIT, H["v10_refit_selected"]
    for k, pair in FIXED.items():
        yield table_7, "holdout", six, k, pair, H["fixed"][k]


def intervals_printed_elsewhere(T, H):
    """The other intervals that version 1.1 printed for a difference over all states, in the same form. A section is
    named only where no table prints the interval. C3 and C4 are rows of Table 6."""
    test, six, nuke = C.MAPS, C.HOLDOUT_MAPS, "de_nuke"
    steps = {"height": ("published:height", "published:base"), "tuning": ("tuned:height", "published:height"), "both": ("tuned:height", "published:base")}
    table_b3 = {f"{family}: {step}": (f"{family}:{new}", f"{family}:{old}") for family in A.AGGS for step, (new, old) in steps.items()}
    table_b3[CORRECTED] = ("agg_sel", "agg_v10")
    for name, pair in table_b3.items():
        yield {c: ["Table B3"] for c in SCALE}, "test", test, name, pair, {c: T["aggregate_changes"][c][name] for c in SCALE}
    families = "xgboost tuned minus mlp tuned"
    yield {c: ["Section 5.2"] for c in ("s0.2", "s1")}, "test", test, families, (XGB, MLP), {c: T["aggregate_changes"][c][families] for c in ("s0.2", "s1")}
    for m in test:
        for family in A.AGGS:
            yield {"s1": ["Table B4"]}, "test", [m], f"{m}, {family}: height", table_b3[f"{family}: height"], {"s1": T["height_effect_by_map"][m][family]}
        yield {c: ["Table B5"] for c in COLUMNS}, "test", [m], f"{m}, selected", SELECTED, T["per_map_selected"][m]
    others = [m for m in test if m != nuke]
    yield {"s1": ["Section 5.1"]}, "test", others, "selected, without de_nuke", SELECTED, T["selected_no_nuke"]
    yield {"s1": ["Section 5.3"]}, "test", [nuke], f"{nuke}, v1.0 aggregate models", V10_REFIT, {"s1": T["nuke_steps"]["v1.0 selected aggregate"]}
    for s in A.SETS:
        space = NO_SPACE_GAIN[s]
        yield {"s1": ["Section 5.4"]}, "test", others, f"{space}, without de_nuke", (s, f"{s}_nospace"), {"s1": T["ablation_no_nuke"][space]}
    for m in six:
        yield {c: ["Table B8"] for c in ("s1", "change")}, "holdout", [m], f"{m}, selected", SELECTED, H["per_map_selected"][m]
    c3, c4 = H["C3_nuke_height"], H["C4_tuning_at_20"]
    yield {"s1": ["C3"]}, "holdout", [nuke], f"{nuke}, xgboost: height", table_b3["xgboost: height"], {"s1": c3["xgboost published: height minus base"]}
    yield {"s0.2": ["C4"]}, "holdout", six, "xgboost: tuning", table_b3["xgboost: tuning"], {"s0.2": c4["xgboost: tuned minus published, height features"]}
    yield {"s1": ["Section 5.6"]}, "holdout", [nuke], f"{nuke}, v1.0 aggregate models", V10_REFIT, {"s1": c3["selected set minus v1.0 aggregate"]}
    yield {"s1": ["Section 5.6"]}, "holdout", six, CORRECTED, table_b3[CORRECTED], {"s1": H["aggregate_changes"]["s1"][CORRECTED]}


def seed_order_free(split):
    """The intervals of one period, each beside its seed-order-free form."""
    out = {}
    T, H = C.reported("test"), C.reported("holdout")
    for where, period, maps, name, pair, reported in [*printed_intervals(T, H), *intervals_printed_elsewhere(T, H)]:
        if period != split:
            continue
        for column, tables in where.items():
            rec = order_free(split, maps, *pair, column, reported[column])
            old = {f: reported[column][f] for f in ("point", "lo", "hi")}
            out[f"{split}|{name}|{column}"] = {**rec, "v1_1": old, "printed_in": tables}
    return out


def state_weights(split):
    """Weights per state for the rows of weighted_rows: name -> map -> weights. A removed state has the weight 0. A row that
    is named after a flag removes the rounds with that flag, and any_flag those with at least one."""
    maps, rounds_file = C.SPLIT_MAPS[split], C.P.ROOT / ("data" if split == "test" else "data_holdout") / "rounds.parquet"
    ends = pd.read_parquet(rounds_file, columns=[*C.RK, "last_exported_tick"])
    flags = pd.read_parquet(C.FLAGS)
    flags = flags[flags.split == ("corpus" if split == "test" else "holdout")]
    names = [c for c in flags.columns if flags[c].dtype == bool and c != "plant_site_checked"]
    out = {"round_weighted": {}, "last_10s": {}}
    for m in maps:
        keys = A.D.keys(split, m)[S.KEY]
        df = keys.merge(ends, on=C.RK, how="left", validate="many_to_one").merge(flags[[*C.RK, *names]], on=C.RK, how="left", validate="many_to_one")
        assert (df[S.KEY].to_numpy() == keys.to_numpy()).all() and df.notna().all(axis=None), (split, m)
        out["round_weighted"][m] = 1.0 / df.groupby(C.RK).tick.transform("size").to_numpy()
        out["last_10s"][m] = df.tick <= df.last_exported_tick - 10 * 64
        if split == "test":
            elapsed = A.test_state_columns(m)[[*C.RK, "elapsed_s"]]
            out.setdefault("last_10s_rule_of_version_1_1", {})[m] = elapsed.elapsed_s <= elapsed.groupby(C.RK).elapsed_s.transform("max") - 10
        for name in names:
            out.setdefault(name, {})[m] = ~df[name].astype(bool)
        out.setdefault("any_flag", {})[m] = ~df[names].astype(bool).any(axis=1)
    return {name: {m: np.asarray(w, dtype=np.float64) for m, w in by_map.items()} for name, by_map in out.items()}


def weighted_rows(split):
    """The selected gap at 20% and 100% and its change under each weighting, with the seed-order-free form and the number
    of states and rounds that the weighting removes."""
    out = {}
    for name, weights in state_weights(split).items():
        rows = C.weighted_selected(split, weights.get)
        out[name] = {f: rows[f] for f in ("removed_states", "removed_rounds")}
        out[name] |= {c: {f: rows[c][f] for f in ("point", "lo", "hi")} | {"order_free": order_free(split, C.SPLIT_MAPS[split], *SELECTED, c, rows[c], weights.get)}
                      for c in WEIGHTED_COLUMNS}
    return out


def check_weighted_rows(rows):
    """The rows that version 1.1 printed (Table B9 and Section 5.7) must be the same."""
    sensitivity = C.reported("test")["sensitivity"]
    plant = json.loads((C.P.RESULTS / "posthoc_plant_flag.json").read_text())["exclusion"]
    pairs = [(rows["test"]["round_weighted"], sensitivity["round_weighted"]), (rows["test"]["last_10s_rule_of_version_1_1"], sensitivity["last_10s_removed"]),
             *((rows[split]["plant_flag_missing"], plant[split]) for split in ("test", "holdout"))]
    assert all(abs(new[c][f] - old[c][f]) < 1e-9 for new, old in pairs for c in WEIGHTED_COLUMNS for f in ("point", "lo", "hi"))


def depends_on_family_rule(intervals):
    """The intervals that exclude zero in the seed-order-free form and include it if every fit has its own variance, or
    the reverse."""
    return {k: {"printed_in": r["printed_in"], "seed_by_seed": {f: r[f] for f in ("lo", "hi")}, "all_fits_independent": r["all_fits_independent"]}
            for k, r in intervals.items() if "all_fits_independent" in r and excludes_zero(r) != excludes_zero(r["all_fits_independent"])}


def count_changes(intervals):
    """How many intervals include zero under one method and exclude it under the other, and what the seed-order-free
    form of those intervals does."""
    turned = {k: r for k, r in intervals.items() if r["changes_side"]}
    out = {"intervals": len(intervals), "change_side": len(turned), "now_exclude_zero": sum(excludes_zero(r) for r in turned.values())}
    return {**out, "now_include_zero": len(turned) - out["now_exclude_zero"],
            "which": {k: "excludes zero" if excludes_zero(r) else "includes zero" for k, r in turned.items()}}


def count_weighted_rows(split, rows):
    """The same counts for weighted_rows. A row that removes no state repeats the selected gap and is not counted. Equal
    weight for every round removes no state either, but it changes the weights."""
    left_out = [name for name, r in rows.items() if name != "round_weighted" and not r["removed_states"]]
    counted = {f"{split}|{name}|{c}": r[c]["order_free"] for name, r in rows.items() if name not in left_out for c in WEIGHTED_COLUMNS}
    return {**count_changes(counted), "left_out": left_out}


def seed_order_counts(out, intervals):
    """Counts for the seven groups that the module docstring names."""
    periods = ("test", "holdout")
    return {"tables_3_4_5_7": count_changes({k: r for k, r in intervals.items() if FOUR_TABLES & {*r["printed_in"]}}),
            "printed_elsewhere": count_changes({k: r for k, r in intervals.items() if r["printed_in"] and not FOUR_TABLES & {*r["printed_in"]}}),
            "table_7_pairs_at_50_percent": count_changes({k: r for k, r in intervals.items() if not r["printed_in"]}),
            "without_one_map": count_changes({f"{split}|without {m}|{c}": r["order_free"] for split in periods
                                              for m, rows in out[split]["without_one_map"].items() for c, r in rows.items()}),
            "xgboost_minus_mlp": count_changes({f"{split}|xgboost minus mlp|{c}": r["order_free"] for split in periods
                                                for c, r in out[split]["xgboost_minus_mlp"].items()}),
            **{f"weighted_rows_{split}": count_weighted_rows(split, out["weighted_rows"][split]) for split in periods}}


def seed_pairing(split, rec):
    """The full-scale selected gap under random pairings of the seeds. The seeds of every fitted model are shuffled
    independently, which leaves the point estimate alone and changes only the seed standard error."""
    rows = seed_losses(split, C.SPLIT_MAPS[split], *SELECTED, "s1")
    rng = np.random.default_rng(PAIRING_SEED)
    shuffled = rng.permuted(np.repeat(rows[None], N_PAIRINGS, axis=0), axis=2)
    lo, hi, _ = t_interval(rec["point"], rec["se_boot"], shuffled.sum(axis=1).var(axis=1, ddof=1)[:, None] / 4)
    return {"pairings": N_PAIRINGS, "share_excluding_zero": np.mean((hi < 0) | (lo > 0)), "share_including_zero": np.mean((hi >= 0) & (lo <= 0)),
            "upper_end": {"reported": rec["hi"], "median": np.median(hi), "p05": np.quantile(hi, .05), "p95": np.quantile(hi, .95),
                          "share_below_reported": np.mean(hi < rec["hi"])}}


def seed_correlation():
    """Correlation of seed effects between two fits with the same seed on the test period: each fit's mean loss minus the
    mean of its four seeds, over all maps. p is the share of random seed pairings with a correlation at least as large
    in size. The two fits come from one family, map and scale, from one family and map at two scales, or from two families.
    For the selected aggregate models of versions 1.1 and 1.0 only the maps count on which both are of one family. The set
    models with and without player space are also compared on the six maps without Nuke, which one printed interval uses,
    and on the six holdout maps (without Overpass), which breakdowns.py uses."""
    def correlation(a, scale_a, b, scale_b, maps=C.MAPS):
        x, y = (np.array([A.L("test", m, scale, model).mean(axis=0) for m in maps]) for model, scale in ((a, scale_a), (b, scale_b)))
        x, y = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
        size = np.sqrt((x ** 2).sum() * (y ** 2).sum())
        shuffled = np.random.default_rng(PAIRING_SEED).permuted(np.repeat(y[None], N_PAIRINGS, axis=0), axis=2)
        r = (x * y).sum() / size
        return {"r": r, "p": np.mean(np.abs((x * shuffled).sum(axis=(1, 2)) / size) >= abs(r) - 1e-12)}

    def selected_aggregates(scale):
        shared = {m: family_of(m, scale, "agg_sel") for m in C.MAPS if family_of(m, scale, "agg_sel") == family_of(m, scale, "agg_v10")}
        return {**correlation("agg_sel", scale, "agg_v10", scale, list(shared)), "shared_family": shared}

    one_family = {f"{s} with and without player space": (s, f"{s}_nospace", (0.2, 1.0)) for s in A.SETS}
    one_family |= {f"{f} with and without height features": (f"{f}:published:height", f"{f}:published:base", SCALE.values()) for f in A.AGGS}
    one_family |= {f"{f} tuned with height features and published without": (f"{f}:tuned:height", f"{f}:published:base", SCALE.values()) for f in A.AGGS}
    two_families = {"selected set and aggregate model": SELECTED, "xgboost and mlp": (XGB, MLP)}
    six_maps = {f"{s} with and without player space, without {out}": {"s1": correlation(s, 1.0, f"{s}_nospace", 1.0, [m for m in C.MAPS if m != out])}
                for s in A.SETS for out in ("de_nuke", "de_overpass")}
    return {"same_family_map_and_scale": {**{k: {f"s{sc:g}": correlation(a, sc, b, sc) for sc in scales} for k, (a, b, scales) in one_family.items()},
                                          **six_maps,
                                          "selected aggregate models of versions 1.1 and 1.0": {c: selected_aggregates(sc) for c, sc in SCALE.items()}},
            "same_family_and_map_at_20_and_100_percent": {k: correlation(k, 0.2, k, 1.0) for k in (*A.SETS, XGB, MLP)},
            "two_families_on_the_same_map_and_scale": {k: {c: correlation(a, sc, b, sc) for c, sc in SCALE.items()} for k, (a, b) in two_families.items()}}


def across_maps(rows):
    """Do the seeds move one family in the same direction on different maps? `rows` holds what each map adds to the pooled
    loss, one column per seed. ratio is the variance of the four pooled losses over the sum of the variances of the maps.
    It is 1 on average if the seed effects of different maps are unrelated. p is the share of random pairings of the seeds
    with a ratio at least as large."""
    shuffled = np.random.default_rng(PAIRING_SEED).permuted(np.repeat(rows[None], N_PAIRINGS, axis=0), axis=2)
    pooled, unrelated = rows.sum(axis=0).var(ddof=1), rows.var(axis=1, ddof=1).sum()
    return {"ratio": pooled / unrelated, "p": np.mean(shuffled.sum(axis=1).var(axis=1, ddof=1) >= pooled * (1 - 1e-12))}


def seed_effects_across_maps(split, maps):
    """The check of across_maps for every family with the fits that the comparisons use."""
    n = {m: len(A.D.y(split, m)) for m in maps}
    return {c: {k.split(":")[0]: across_maps(np.array([A.L(split, m, sc, k).mean(axis=0) * n[m] for m in maps]) / sum(n.values()) * 1e3)
                for k in (*A.SETS, XGB, MLP)} for c, sc in SCALE.items()}


def interval_widths(rec):
    width = {c: (r["hi"] - r["lo"]) / (r["boot_hi"] - r["boot_lo"]) for c, r in rec.items()}
    seed_to_match = {c: r["sd_seed"] / 2 / r["se_boot"] for c, r in rec.items()}
    return {name: {**v, "min": min(v.values()), "max": max(v.values())} for name, v in (("width_ratio", width), ("seed_to_match_se", seed_to_match))}


# ------------------------------------------------------------------ scale

def loss_and_scale(split, maps, gap):
    n = {m: len(A.D.y(split, m)) for m in maps}
    models = {"selected set model": "set_sel", "selected aggregate model": "agg_sel"}
    change = A.run(split, [(k, lambda m, v=v: A.L(split, m, 1.0, v) - A.L(split, m, 0.2, v)) for k, v in models.items()], maps)
    loss = {k: {c: sum(A.L(split, m, sc, v).mean() * n[m] for m in maps) / sum(n.values()) for c, sc in SCALE.items()} for k, v in models.items()}
    return {"loss": loss, "change": change, "full_scale_gap_over_aggregate_change": gap["point"] / change["selected aggregate model"]["point"]}


# ------------------------------------------------------------------ four-seed ensembles at full scale

def archived_mean(m, family):
    """Mean test forecast of the four archived version 1.0 fits of a family."""
    keys, p = A.D.keys("test", m)[S.KEY].to_numpy(), []
    for seed in C.SEEDS:
        f = pd.read_parquet(A.RUNS / "v1_full" / "jobs" / f"{m}__s1__seed{seed}__{family}" / "test_predictions.parquet")
        assert (f[S.KEY].to_numpy() == keys).all(), (m, family, seed)
        p.append(f.probability.to_numpy())
    return np.mean(p, axis=0)


def ensemble_forecasts(split, m):
    p = {}
    for family in A.AGGS:
        p[family] = np.mean([S.load_fit(A.OUT, f"{m}__s1__{family}__height__tuned__seed{seed}.npz")[f"p_{split}"].astype(np.float64) for seed in C.SEEDS], axis=0)
    p[MIX] = (p["xgboost"] + p["mlp"]) / 2
    p["selected aggregate"] = p[A.D.selected_agg(m, 1.0)]
    family = A.D.selected_set(m, 1.0)
    if split == "test":
        p["selected set"] = archived_mean(m, family)
    else:
        z = A.D._cache(f"holdout_{m}.npz", split, m)
        p["selected set"] = np.mean([z[f"{m}__s1__seed{seed}__{family}"].astype(np.float64) for seed in C.SEEDS], axis=0)
    return p


def ensembles(split, maps, forecasts):
    """Gaps of the selected set ensemble, and every ensemble gap as a share of the comparison ensemble's loss.
    Intervals are from match resampling only, as in version 1.1. ensemble_seeds.py adds seed variation to these gaps."""
    others = ["selected aggregate", "xgboost", "mlp", MIX]
    loss = {m: {k: S.loss(A.D.y(split, m), v) for k, v in forecasts[m].items()} for m in maps}
    n = sum(len(A.D.y(split, m)) for m in maps)
    pooled = {k: sum(loss[m][k].sum() for m in maps) / n for k in loss[maps[0]]}
    parts = [(A.D.matches(split, m), np.stack([loss[m]["selected set"] - loss[m][k] for k in others], axis=1)[:, :, None]) for m in maps]
    gaps = S.estimate(parts, [f"selected set minus {k}" for k in others])
    families = C.reported(split)["ensemble_families"]
    return {"loss": pooled, "gaps": gaps, "share_of_loss": {f"selected set minus {k}": gaps[f"selected set minus {k}"]["point"] / 1e3 / pooled[k] for k in others},
            "share_of_loss_by_family": {k: r["point"] / 1e3 / families["losses"][k.split(" minus ")[1]] for k, r in families["differences"].items()}}


def v10_aggregate_rule(forecasts, v11):
    """Version 1.0 chose each track's ensemble on the validation loss of the ensemble. Validation forecasts were kept
    for the version 1.0 fits only, so its rule is applied to those fits. It chose the MLP on every map, and the MLP
    ensembles of version 1.1 show what that choice gives with the fits of version 1.1. `v11` holds the version 1.1
    ensembles of the same period."""
    rows = json.loads((C.P.ROOT / "results" / "secondary" / "ensembles_full_scale.json").read_text())["rows"]
    chosen = {role: {r["map"]: r["family"] for r in rows if r["role"] == role} for role in ("aggregate", "tokens")}
    assert chosen["tokens"] == {m: A.D.selected_set(m, 1.0) for m in C.MAPS}, "both rules must choose the same set models"
    assert set(chosen["aggregate"].values()) == {"mlp"}
    parts, total, n = [], 0.0, 0
    for m in C.MAPS:
        y = A.D.y("test", m)
        aggregate = S.loss(y, archived_mean(m, chosen["aggregate"][m]))
        parts.append((A.D.matches("test", m), (S.loss(y, forecasts[m]["selected set"]) - aggregate)[:, None, None]))
        total, n = total + aggregate.sum(), n + len(y)
    gap = S.estimate(parts, ["gap"])["gap"]
    old = {"rule": "version 1.0: lowest validation loss of the ensemble", "fits": "version 1.0: 28 features, published settings"}
    new = {"rule": "version 1.1: lowest mean validation loss of the four single fits", "fits": "version 1.1: 34 features, tuned settings"}

    def with_v11_fits(name):
        key = f"selected set minus {name}"
        return {"aggregate_loss": v11["loss"][name], "gap": v11["gaps"][key], "share_of_loss": v11["share_of_loss"][key]}
    return {"version_1_0": {**old, "aggregate_family": chosen["aggregate"], "aggregate_loss": total / n, "gap": gap,
                            "share_of_loss": gap["point"] / 1e3 / (total / n)},
            "version_1_0_families_with_version_1_1_fits": {"rule": "the families that version 1.0 chose on its own fits", "fits": new["fits"],
                                                           "aggregate_family": chosen["aggregate"], **with_v11_fits("mlp")},
            "version_1_1": {**new, "aggregate_family": {m: A.D.selected_agg(m, 1.0) for m in C.MAPS}, **with_v11_fits("selected aggregate")}}


def disagreement(split, maps, forecasts):
    pairs = [("selected set", "selected aggregate"), ("selected set", "mlp"), ("selected set", MIX), ("mlp", "xgboost")]
    keys = pd.concat([A.D.keys(split, m)[C.RK].assign(map=m) for m in maps], ignore_index=True)
    rounds = keys.groupby(["map", *C.RK]).ngroup().to_numpy()
    out = {}
    for a, b in pairs:
        apart = np.concatenate([np.abs(forecasts[m][a] - forecasts[m][b]) >= DISAGREE for m in maps])
        per_round = np.bincount(rounds, weights=apart)
        hit = np.sort(per_round[per_round > 0])[::-1]
        half = int(np.searchsorted(np.cumsum(hit), hit.sum() / 2) + 1)
        out[f"{a} against {b}"] = {"states": int(apart.sum()), "share_of_states": apart.mean(), "rounds": len(per_round), "rounds_with_any": len(hit),
                                   "share_of_rounds_with_any": len(hit) / len(per_round), "median_states_in_those_rounds": np.median(hit),
                                   "rounds_holding_half_of_the_states": half, "share_of_rounds_holding_half": half / len(per_round)}
    return out


# ------------------------------------------------------------------ tuning

def tuning_grid():
    """Settings chosen on the 21 cells (seven maps, three scales) against the values that the search tried."""
    log = pd.read_csv(C.P.RESULTS / "search_log.csv")
    cells = C.reported("test")["models"]
    out = {"cells": len(cells)}
    for family, names in (("xgboost", ("max_depth", "learning_rate", "min_child_weight")), ("mlp", ("hidden", "alpha"))):
        for name in names:
            tried = log[log.family == family][name].unique()
            if name == "hidden":                     # both layers have the same width
                tried, chosen = [json.loads(v)[0] for v in tried], [c[family]["cfg"][name][0] for c in cells]
            else:
                chosen = [c[family]["cfg"][name] for c in cells]
            grid = sorted(float(v) for v in tried)
            counts = {f"{v:g}": sum(float(x) == v for x in chosen) for v in grid}
            assert sum(counts.values()) == len(cells), (family, name)
            out[f"{family} {name}"] = {"chosen": counts, "at_lowest_value": counts[f"{grid[0]:g}"], "at_highest_value": counts[f"{grid[-1]:g}"]}
    return out


def check_against_v11(test):
    """Where version 1.1 already reported one of these contrasts, the record must be the same."""
    T = C.reported("test")
    pairs = [(test["without_one_map"]["de_nuke"][c], T["selected_no_nuke"][c]) for c in COLUMNS]
    pairs += [(test["without_one_map"]["de_overpass"][c], T["selected_six_holdout_maps"][c]) for c in COLUMNS]
    pairs += [(test["xgboost_minus_mlp"][c], T["aggregate_changes"][c]["xgboost tuned minus mlp tuned"]) for c in SCALE]
    assert all(abs(new[f] - v11[f]) < 1e-9 for new, v11 in pairs for f in ("point", "lo", "hi"))
    ensemble_gap = test["ensembles"]["gaps"]["selected set minus selected aggregate"]["point"]
    # version 1.1 averaged the aggregate forecasts in single precision, hence the wider tolerance
    assert abs(ensemble_gap - T["pooled_ensemble"]["ll_difference"]["point"]) < 1e-5


def check_docstring(correlation, across, decided):
    """What the docstring and the note say about fits with the same seed must hold for the results."""
    clear, unclear = (lambda r: r["p"] < 0.05), (lambda r: r["p"] > 0.05)
    one = correlation["same_family_map_and_scale"]
    assert all(clear(r) for k in ("deepsets with and without player space", "mlp with and without height features") for r in one[k].values())
    assert all(unclear(r) for k, rows in one.items() if k.startswith(("settransformer", "xgboost")) for r in rows.values())
    no_nuke, no_overpass = (one[f"deepsets with and without player space, without {m}"]["s1"] for m in ("de_nuke", "de_overpass"))
    assert unclear(no_nuke) and [f"{no_nuke[f]:.2f}" for f in ("r", "p")] == ["0.59", "0.05"] and clear(no_overpass)
    tuned, selected = one["mlp tuned with height features and published without"], one["selected aggregate models of versions 1.1 and 1.0"]["s0.2"]
    assert unclear(tuned["s0.2"]) and clear(tuned["s0.5"]) and clear(tuned["s1"])
    assert unclear(selected) and len(selected["shared_family"]) == 5 and set(selected["shared_family"].values()) == {"mlp"}
    assert all(unclear(r) for r in correlation["same_family_and_map_at_20_and_100_percent"].values())
    checks = {(split, c, family): r for split in across for c, rows in across[split].items() for family, r in rows.items()}
    assert len(checks) == 24 and all(r["ratio"] > 1 for (_, c, _), r in checks.items() if c == "s0.2")
    assert {k: f"{r['ratio']:.1f}, p = {r['p']:.1g}" for k, r in checks.items() if clear(r)} == {
        ("holdout", "s0.2", "xgboost"): "4.2, p = 0.0001", ("holdout", "s0.2", "settransformer"): "2.8, p = 0.02"}
    assert set(decided) == DEPEND_ON_FAMILY_RULE, "the docstring and the note must name these intervals"


def main():
    out = {"note": "Post hoc, added in version 1.2 after the holdout results were known. Gaps, changes and their intervals are log loss x 1e-3. "
                   "Fields named loss or aggregate_loss are log loss without that factor, and shares are fractions. A gap is the first model named "
                   "minus the second, or the selected set model minus the aggregate model where no pair is named, so a negative value favours the "
                   "first. Names such as 'xgboost: height' stand for the change in an aggregate model's loss from that correction. A change is the "
                   "gap at 100% of the training matches minus the gap at 20%, except in loss_and_scale, where it is the loss of one model at 100% "
                   "minus its loss at 20%, so a negative value is an improvement. changes_side and change_side mark intervals that include zero with "
                   "seeds paired by index and exclude it in the seed-order-free form, or the reverse. The point estimate is the same in both. "
                   "all_fits_independent is given where two fits of a comparison share a family, map and scale. It is the interval if their seeds "
                   "were unrelated. Taking such fits seed by seed is one rule for all four families, for consistency. seed_correlation supports it "
                   "for Deep Sets and the MLP and shows no clear relation for the Set Transformer and XGBoost. Two intervals printed in version 1.1 "
                   "exclude zero in the seed-order-free form because of this rule and include it without the rule (depends_on_family_rule): the "
                   "selected aggregate model of version 1.1 minus that of version 1.0 at 20% (test period, Table B3), and Deep Sets with minus "
                   "without player space at 100% (test period without Nuke, Section 5.4). For the first, seed_correlation gives the rule no clear "
                   "support at 20%, so it should not be described as excluding zero. For the second, the relation is clear over all seven maps and "
                   "just short of that on the six maps without Nuke (r = 0.59, p = 0.05), and the interval printed in version 1.1 excludes zero as "
                   "well. A relation is called clear if p is below 0.05. breakdowns.json lists the rows for single game situations that "
                   "depend on the rule. The seed-order-free form counts the seed effects of different maps as unrelated. seed_effects_across_maps "
                   "checks this: ratio is the variance of the four pooled losses over the sum of the variances of the maps (1 on average if "
                   "unrelated), and p the share of random seed pairings with a ratio at least as large. It gives no clear sign of a relation at "
                   "100%. At 20% it does for XGBoost on the holdout (p = 0.0001) and, as weaker evidence among 24 such checks, for the Set "
                   "Transformer there (p = 0.02), so at 20% and for the change the seed-order-free interval can be too narrow. The gaps under "
                   "ensembles and v10_aggregate_rule have intervals from match resampling only. ensemble_seeds.json adds seed variation to those of "
                   "the selected ensembles (selected_ensembles). In weighted_rows, removed_states and removed_rounds say what a row leaves out. A "
                   "row that removes nothing is not counted (left_out)."}
    intervals, pairing, weighted, across = {}, {}, {}, {}
    for split in ("test", "holdout"):
        C.assert_baseline(split)
        maps = C.SPLIT_MAPS[split]
        selected = C.reported(split)["selected" if split == "test" else "C1_C2_selected"]
        forecasts = {m: ensemble_forecasts(split, m) for m in maps}
        out[split] = {"xgboost_minus_mlp": with_order_free(split, maps, XGB, MLP),
                      "without_one_map": {m: with_order_free(split, [k for k in maps if k != m], *SELECTED) for m in maps},
                      "interval_widths": interval_widths(selected),
                      "loss_and_scale": loss_and_scale(split, maps, selected["s1"]),
                      "ensembles": ensembles(split, maps, forecasts),
                      "disagreement": disagreement(split, maps, forecasts)}
        if split == "test":
            check_against_v11(out[split])
            out[split]["v10_aggregate_rule"] = v10_aggregate_rule(forecasts, out[split]["ensembles"])
            correlation = seed_correlation()
        intervals.update(seed_order_free(split))
        pairing[split] = seed_pairing(split, selected["s1"])
        across[split] = seed_effects_across_maps(split, maps)
        weighted[split] = weighted_rows(split)
        A._memo.clear()
    check_weighted_rows(weighted)
    out["weighted_rows"] = weighted
    decided = depends_on_family_rule(intervals)
    check_docstring(correlation, across, decided)
    out["seed_order_free"] = {"counts": seed_order_counts(out, intervals), "depends_on_family_rule": decided, "intervals": intervals}
    out["seed_correlation"] = correlation
    out["seed_effects_across_maps"] = across
    out["seed_pairing"] = pairing
    out["tuning_grid"] = tuning_grid()
    print("written", C.write("contrasts", out))


if __name__ == "__main__":
    main()
