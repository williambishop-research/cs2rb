"""Seed variation for the differences between seed ensembles (Section 6, Tables 9 and B10).

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. No reported estimate changes.

Why. Version 1.1 gave the differences between ensembles with intervals from match resampling only.
Such an interval describes the particular fits that were averaged and leaves out what another four
training runs would have given. This script adds an approximate seed component, so that the paper can
say which differences still exclude zero with it.

What. The eight comparisons of Table 9 (test period) and Table B10 (holdout). One of them is the best
set-model ensemble against the best aggregate ensemble: Deep Sets plus Set Transformer against XGBoost
plus MLP. Each record has the difference with its match-bootstrap interval (point, lo, hi) as version
1.1 printed it, and three jackknife forms of the seed component. A jackknife leaves one of the four
seeds out, averages the ensembles again from the other three fits of each family, and repeats this for
every seed. The standard error is the root of 3/4 times the sum of the squared deviations of the four
differences from their mean.
  paired             seed k is left out of every family on every map at once. For a gap between single
                     fits this equals the seed component of version 1.1, the SD of the four seeds over two
  by_map             one variance for every map, from leaving seed k out of every family on that map. The
                     standard error is the root of the sum of these variances
  by_map_and_family  one variance for every map and family, from leaving seed k out of that family only.
                     This is the counterpart of the seed-order-free interval of contrasts.py
Each form has the 95% interval that combines the match and the seed standard error with the t rule of
version 1.1, where every seed variance has three degrees of freedom.

selected_ensembles gives the same for the gaps under `ensembles` in contrasts.json: the ensemble of the set
family that the version 1.1 rule selects on each map, minus the ensemble of the selected aggregate family
and minus those of XGBoost, the MLP and XGBoost plus MLP. The first of these is the difference that Section
6 gives (-2.17 on the test period), and it excludes zero in every form. The gap to XGBoost plus MLP on the
test period (-0.49) excludes zero with match resampling only and includes it in every form with a seed
component, so it should not be described as one that excludes zero.

Which form to use: by_map. Fits of different maps with the same seed start from the same weights or use
the same random numbers, but they are trained on different matches. `paired` holds whether or not a seed
has related effects on different maps, but it rests on a single variance from four values. by_map adds one
variance for every map, six or seven in all, so it is the steadier estimate. In return it assumes that the
seed effects of different maps are unrelated, and it would be too small if a seed moved the fits of all
maps in the same direction. seed_effects_across_maps checks this for every family with the fits that the
ensembles average, as contrasts.py does: the variance of the four pooled losses over the sum of the
variances of the maps, which is 1 on average for unrelated effects. At 100% of the training matches the
seed effects of different maps show no clear relation. The ratio is 1.2 at most, and at least 31% of the
random pairings of the seeds reach it in every case. The check has little power with four seeds, and at 20%
of the training matches contrasts.py does find a relation for XGBoost on the holdout and a weaker sign of
one for the Set Transformer there, so the choice holds for these full-scale ensembles only.

Two more things show how firm the choice is. random_pairings gives the standard error of `paired` for
seeds that are paired at random between the maps, and share_with_smaller_se the share of these pairings
with a smaller one than the pairing by index. For the reported fits this share is 0.66 at most in the 16
comparisons of the two tables, and all three forms agree about zero in each of them. For the reshuffled MLP
fits (below) `paired` lies higher: the share is 0.82 and 0.94 for the best pair on the test period, first
and second draw. There the forms disagree about zero twice (forms_disagree), both times on the test period:
for the best pair with the first draw, and for Deep Sets minus the MLP with the second. by_map excludes
zero there and `paired` does not. Such a difference should not be described as one that excludes zero. In
selected_ensembles the share reaches 0.94 for the reported fits too, on the test period against the selected
aggregate ensemble, but the three forms agree about zero in every comparison and for every set of fits.

`paired` stays in the file because it is the form that matches the intervals of the single fits. Within a
map, by_map still pairs the seeds of different families by their index. by_map_and_family avoids that as
well and serves as a check.

Limits. Four seeds give three degrees of freedom for each variance. If the seed effects were normal, a
95% confidence interval for one such standard error would run from 0.57 to 3.73 times its estimate
(standard_error_of_four_seeds). The replicates are ensembles of three fits in place of four, so the
result holds for a four-seed ensemble only approximately. The fits differ in their random numbers and
not in their training matches or settings, so variation between training sets or searches is not
covered. The intervals are therefore approximate, and an end close to zero should not decide a claim.

The comparisons with an MLP are repeated with the two sets of MLP fits of refit_mlp_order.py, in which
every epoch has a new minibatch order (repeated and second_draw, as in mlp_order.py). The settings of
these fits were searched again with that order rule, and at 100% they differ from the reported ones on
four of the seven maps (mlp_settings_that_differ). The second draw keeps the settings of the first. So the
first draw differs from the reported fits in the orders and in the settings, and also in the software
environment (mlp_order.py), while the two draws differ from each other in the orders only. In
selected_ensembles the aggregate family of each map is selected again with these fits, by the same rule.

Run:   python benchmark/v1_2/ensemble_seeds.py   ->  results/v1_2/ensemble_seeds.json
Needs: the version 1.1 fits, the packed set-model predictions, runs/v1_full and the fits in
       runs/v1_2_fits/mlp_order (locations in common.py). No state tables.
Time:  one to six minutes, under 2 GB of memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import common as C
import contrasts as K
import mlp_order as M
from common import A, S

BEST_PAIR = ("deepsets+settransformer", "xgboost+mlp")
COMPARISONS = [("settransformer", "xgboost"), ("settransformer", "mlp"), ("settransformer", "xgboost+mlp"),
               ("deepsets", "xgboost"), ("deepsets", "mlp"), ("deepsets", "xgboost+mlp"), BEST_PAIR, ("mlp", "xgboost")]
SELECTED = [("selected set", k) for k in ("selected aggregate", "xgboost", "mlp", "xgboost+mlp")]        # the ensemble gaps of contrasts.py
FIT_SETS = {"reported": None, **M.DRAWS}                # name in the result file: folder of MLP fits
FORMS = ("paired", "by_map", "by_map_and_family")
SEEDS = range(len(C.SEEDS))


def aggregate_forecasts(split, m, family):
    """Forecasts of the four fits of an aggregate family at 100% of the training matches, [seeds, states]."""
    return np.stack([S.load_fit(A.OUT, f"{m}__s1__{family}__height__tuned__seed{s}.npz")[f"p_{split}"].astype(np.float64) for s in C.SEEDS])


def set_forecasts(split, m, family):
    """The same for the archived version 1.0 fits of a set family."""
    if split == "holdout":
        z = A.D._cache(f"holdout_{m}.npz", split, m)
        return np.stack([z[f"{m}__s1__seed{s}__{family}"].astype(np.float64) for s in C.SEEDS])
    keys, out = A.D.keys(split, m)[S.KEY].to_numpy(), []
    for s in C.SEEDS:
        f = pd.read_parquet(A.RUNS / "v1_full" / "jobs" / f"{m}__s1__seed{s}__{family}" / "test_predictions.parquet")
        assert (f[S.KEY].to_numpy() == keys).all(), (m, family, s)
        out.append(f.probability.to_numpy())
    return np.stack(out)


def mlp_settings():
    """The settings of the MLP fits at 100% of the training matches for every set of fits and map."""
    out = {}
    for label, folder in FIT_SETS.items():
        with M.mlp_fits(folder):
            out[label] = {m: A.D.agg("test", m, 1.0, "mlp", "tuned", "height")[2] for m in C.MAPS}
    return out


def families(a, b):
    return [*a.split("+"), *b.split("+")]


def difference(y, p, a, b, left_out=None, of=None):
    """Loss of ensemble a minus loss of ensemble b per state. `left_out` is the number of a seed that is left out of the
    families `of`, or of every family if `of` is not given. An ensemble of two families averages their two means."""
    def forecast(name):
        return np.mean([(p[f] if left_out is None or (of and f not in of) else np.delete(p[f], left_out, axis=0)).mean(axis=0)
                        for f in name.split("+")], axis=0)
    return S.loss(y, forecast(a)) - S.loss(y, forecast(b))


def map_parts(split, m, fit_sets):
    """What one map adds to every comparison: the loss difference per state, and the sums over states with one seed left out.
    Also what it adds to the summed loss of every family, one number per seed. The selected families are those of the
    version 1.1 rule on this map, applied to the fits in use."""
    y, out = A.D.y(split, m), {}
    fixed = {"xgboost": aggregate_forecasts(split, m, "xgboost"), **{s: set_forecasts(split, m, s) for s in A.SETS}}
    for label, folder in fit_sets.items():
        with M.mlp_fits(folder):
            p = {**fixed, "mlp": aggregate_forecasts(split, m, "mlp")}
            p |= {"selected set": p[A.D.selected_set(m, 1.0)], "selected aggregate": p[A.D.selected_agg(m, 1.0)]}
        for f in (*A.SETS, *A.AGGS) if folder is None else ("mlp",):
            out["loss", label, f] = S.loss(y, p[f]).sum(axis=1)
        for a, b in (*COMPARISONS, *SELECTED):
            if folder is None or {"mlp", "selected aggregate"} & {*families(a, b)}:         # the others do not change with the MLP fits
                out[label, a, b] = {"states": difference(y, p, a, b),
                                    "all": [difference(y, p, a, b, k).sum() for k in SEEDS],
                                    "one": {f: [difference(y, p, a, b, k, [f]).sum() for k in SEEDS] for f in families(a, b)}}
    return out


def jackknife_variance(replicates):
    """Variance of an estimate from its leave-one-seed-out replicates on the last axis."""
    n = replicates.shape[-1]
    return (n - 1) / n * ((replicates - replicates.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)


def with_seeds(rec, variances):
    """Seed standard error and combined interval for independent variances with three degrees of freedom each."""
    lo, hi, dof = K.t_interval(rec["point"], rec["se_boot"], variances)
    out = {"se_seed": np.sqrt(variances.sum()), "lo": lo, "hi": hi, "dof": dof}
    return {**out, "excludes_zero": K.excludes_zero(out)}


def random_pairings(rec, by_map):
    """The standard error and interval of `paired` if the seeds of the maps are paired at random and not by their index."""
    shuffled = np.random.default_rng(K.PAIRING_SEED).permuted(np.repeat(by_map[None], K.N_PAIRINGS, axis=0), axis=2)
    variance = jackknife_variance(shuffled.sum(axis=1))
    lo, hi, _ = K.t_interval(rec["point"], rec["se_boot"], variance[:, None])
    se = np.sqrt(variance)
    return {"pairings": K.N_PAIRINGS, "se_seed": {"p05": np.quantile(se, .05), "median": np.median(se), "p95": np.quantile(se, .95)},
            "share_with_smaller_se": np.mean(se < np.sqrt(jackknife_variance(by_map.sum(axis=0))) - 1e-12),
            "share_excluding_zero": np.mean((lo > 0) | (hi < 0))}


def compare(split, parts, label, a, b):
    """One comparison with its match interval and the three forms of the seed component."""
    own = {m: p[label, a, b] for m, p in parts.items()}
    rec = S.estimate([(A.D.matches(split, m), v["states"][:, None, None]) for m, v in own.items()], ["d"])["d"]
    per_state = 1e3 / sum(len(v["states"]) for v in own.values())
    by_map = np.array([v["all"] for v in own.values()]) * per_state                                                # [maps, seeds]
    by_map_and_family = np.array([v["one"][f] for v in own.values() for f in families(a, b)]) * per_state          # [maps x families, seeds]
    pooled, map_variances = by_map.sum(axis=0), jackknife_variance(by_map)
    out = {**{f: rec[f] for f in ("point", "lo", "hi")}, "se_match": rec["se_boot"], "excludes_zero": K.excludes_zero(rec),
           "paired": {**with_seeds(rec, jackknife_variance(pooled)[None]), "without_seed": dict(zip(map(str, C.SEEDS), pooled)),
                      "random_pairings": random_pairings(rec, by_map)},
           "by_map": {**with_seeds(rec, map_variances), "se_seed_of_map": dict(zip(own, np.sqrt(map_variances)))},
           "by_map_and_family": with_seeds(rec, jackknife_variance(by_map_and_family))}
    return out


def seed_effects_across_maps(parts, states):
    """The check of contrasts.py for every family: does a seed move its loss in the same direction on different maps?"""
    named = {("loss", "reported", f): f for f in (*A.SETS, *A.AGGS)}
    named |= {("loss", label, "mlp"): f"mlp, {label}" for label in M.DRAWS}
    return {name: K.across_maps(np.array([p[key] for p in parts.values()]) / states * 1e3) for key, name in named.items()}


def name_of(a, b):
    return f"{a} minus {b}"


def excluding_zero(rows):
    """The comparisons that exclude zero with match resampling only and under each form of the seed component."""
    return {"match_only": [n for n, r in rows.items() if r["excludes_zero"]], **{f: [n for n, r in rows.items() if r[f]["excludes_zero"]] for f in FORMS}}


def forms_disagree(excluding):
    """The comparisons that exclude zero under some forms of the seed component and include it under others."""
    return [n for n in dict.fromkeys(n for f in FORMS for n in excluding[f]) if not all(n in excluding[f] for f in FORMS)]


def about_zero(differences):
    """Both lists for every set of fits and period."""
    excluding = {label: {split: excluding_zero(rows) for split, rows in periods.items()} for label, periods in differences.items()}
    return {"excluding_zero": excluding, "forms_disagree": {label: {split: forms_disagree(v) for split, v in periods.items()} for label, periods in excluding.items()}}


def check_docstring(out):
    """What the docstring says about the choice of the form must hold for the results."""
    share = {(label, split, n): r["paired"]["random_pairings"]["share_with_smaller_se"] for label, periods in out["differences"].items()
             for split, rows in periods.items() for n, r in rows.items()}
    assert max(v for (label, _, _), v in share.items() if label == "reported") < 0.665
    assert [round(share[label, "test", out["best_pair"]], 2) for label in M.DRAWS] == [0.82, 0.94]
    across = [r for rows in out["seed_effects_across_maps"].values() for r in rows.values()]
    assert max(r["ratio"] for r in across) < 1.25 and min(r["p"] for r in across) > 0.31
    found = {(label, split): names for label, periods in out["forms_disagree"].items() for split, names in periods.items() if names}
    assert found == {("repeated", "test"): [out["best_pair"]], ("second_draw", "test"): [name_of("deepsets", "mlp")]}
    for (label, split), (n,) in found.items():
        r = out["differences"][label][split][n]
        assert r["by_map"]["excludes_zero"] and r["by_map_and_family"]["excludes_zero"] and not r["paired"]["excludes_zero"]
    assert [len(v) for v in out["mlp_settings_that_differ"].values()] == [4, 4]
    selected, (gap, _, _, mixed) = out["selected_ensembles"], (name_of(*pair) for pair in SELECTED)
    assert not any(names for periods in selected["forms_disagree"].values() for names in periods.values())
    assert all(gap in names for periods in selected["excluding_zero"].values() for lists in periods.values() for names in lists.values())
    assert [form for form, names in selected["excluding_zero"]["reported"]["test"].items() if mixed in names] == ["match_only"]
    share = {(split, n): r["paired"]["random_pairings"]["share_with_smaller_se"] for split, rows in selected["differences"]["reported"].items() for n, r in rows.items()}
    assert max(share, key=share.get) == ("test", gap) and round(share["test", gap], 2) == 0.94


def main():
    ends = np.sqrt(3 / stats.chi2.ppf([0.975, 0.025], 3))
    settings = mlp_settings()
    out = {"status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md.",
           "units": "Log loss x 1e-3, first ensemble minus second, at 100% of the training matches, so a negative value favours the first.",
           "note": "point, lo and hi are the difference and its 95% interval from match resampling only, as in version 1.1. paired, by_map and "
                   "by_map_and_family add a leave-one-seed-out jackknife of the four seeds. Their lo and hi combine both sources with the t rule of "
                   "version 1.1. excludes_zero refers to the interval beside it. without_seed holds the four pooled differences with one seed left "
                   "out of every family on every map. random_pairings is the standard error of `paired` if the seeds of the maps are paired at random, and "
                   "share_with_smaller_se the share of these pairings with a smaller one than the pairing by index. In seed_effects_across_maps, "
                   "ratio is the variance of the four pooled losses of a family over the sum of the variances of the maps, which is 1 on average "
                   "if the seed effects of different maps are unrelated, and p the share of random pairings with a ratio at least as large. "
                   "For the two sets of reshuffled MLP fits only the comparisons with an MLP are given, because the others stay the same. "
                   "selected_ensembles has the same fields for the ensemble of the selected set family of each map, against the ensembles of the "
                   "selected aggregate family, XGBoost, the MLP and XGBoost plus MLP. These are the gaps under ensembles in contrasts.json. With "
                   "the reshuffled MLP fits the aggregate family is selected again by the same rule.",
           "recommended_form": "by_map",
           "why": "Fits of different maps with the same seed start from the same weights or use the same random numbers, but they are trained "
                  "on different matches. At 100% of the training matches the seed effects of different maps show no clear relation "
                  "(seed_effects_across_maps), so by_map adds their variances. It rests on one variance per map and not on a single one, as "
                  "paired does. Where the forms disagree about zero (forms_disagree), a difference should not be described as one that "
                  "excludes zero.",
           "limits": "Approximate. Each variance comes from four seeds. The replicates are ensembles of three fits per family in place of four. "
                     "Only the random numbers of the training runs vary, not the training matches or the settings. Within a map, by_map still pairs "
                     "the seeds of different families by their index, and by_map_and_family does not. Both assume that a seed has unrelated "
                     "effects on different maps. seed_effects_across_maps finds no sign against this, but with four seeds it would miss a "
                     "moderate relation.",
           "standard_error_of_four_seeds": {"degrees_of_freedom": 3, "ci95_as_multiple_of_the_estimate": ends.tolist()},
           "fit_sets": {"reported": "the version 1.1 fits",
                        "repeated": "MLP fits with a new minibatch order in every epoch and the settings chosen by the repeated search, first draw. At "
                                    "100% these settings differ from the reported ones on the maps in mlp_settings_that_differ",
                        "second_draw": "the same settings, second draw of the orders"},
           "mlp_settings_that_differ": {label: {m: {"reported": cfg, label: settings[label][m]} for m, cfg in settings["reported"].items()
                                                if cfg != settings[label][m]} for label in M.DRAWS},
           "best_pair": name_of(*BEST_PAIR), "differences": {label: {} for label in FIT_SETS},
           "seed_effects_across_maps": {}}
    selected = {label: {} for label in FIT_SETS}
    for split, maps in C.SPLIT_MAPS.items():
        parts = {m: map_parts(split, m, FIT_SETS) for m in maps}
        for label in FIT_SETS:
            for pairs, differences in ((COMPARISONS, out["differences"]), (SELECTED, selected)):
                differences[label][split] = {name_of(a, b): compare(split, parts, label, a, b) for a, b in pairs if (label, a, b) in parts[maps[0]]}
        out["seed_effects_across_maps"][split] = seed_effects_across_maps(parts, sum(len(A.D.y(split, m)) for m in maps))
        printed, rows = C.reported(split)["ensemble_families"]["differences"], out["differences"]["reported"][split]
        assert set(rows) == set(printed), "every comparison of Tables 9 and B10"
        assert all(abs(rows[n][f] - printed[n][f]) < 1e-9 for n in rows for f in ("point", "lo", "hi")), split
    # version 1.1 averaged the aggregate forecasts of this gap in single precision, hence the wider tolerance
    gap, printed = selected["reported"]["test"][name_of(*SELECTED[0])], C.reported("test")["pooled_ensemble"]["ll_difference"]
    assert all(abs(gap[f] - printed[f]) < 1e-5 for f in ("point", "lo", "hi")), "the gap of Section 6"
    out |= about_zero(out["differences"])
    out["selected_ensembles"] = {"differences": selected, **about_zero(selected)}
    check_docstring(out)
    print("written", C.write("ensemble_seeds", out).name)


if __name__ == "__main__":
    main()
