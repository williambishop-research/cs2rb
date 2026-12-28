"""Does the MLP's repeated minibatch order matter for the results of version 1.1?

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. The reported fits and results are unchanged.

In both versions the MLP is trained with one partial_fit call per epoch and an integer
random_state, so every epoch after the first visits the training rows in the same order. The
set models draw a new order each epoch. This script
  1. shows the behaviour on a small data set with the installed scikit-learn, and shows that the
     reported fits, made in another environment, carry it too,
  2. scores the MLP track again from the fits of refit_mlp_order.py, in which every epoch has a
     new order: the search and the four-seed refits at three scales, and a second draw of the
     orders at 20% and 100%. The second draw keeps the settings that the first search chose, so
     it repeats the fits and not the search,
  3. traces the change of the selected gap to the maps on which the validation rule now picks
     the other aggregate family, and does the same for the seed ensembles that Section 6 compares,
  4. runs the whole version 1.1 analysis again with the MLP fits of the first draw and lists
     every interval that starts or stops excluding zero (full_rerun). interval_changes does the
     same for the blocks of this file and for both draws. The second draw has no fits at 50% or at
     the version 1.0 settings, so the whole analysis cannot be run on it. Version 1.1 lists some
     results under two names, for example the selected gap on a map and the gap of the fixed pair
     that is selected there. The counts under `distinct` take two such entries once if they agree
     both before and after the refits. On Dust2 and on Anubis at 100% the refits change the pair that
     the validation rule selects, so the two entries agree only before them and count as two. The
     counts to quote are those of the intervals that move and that change their reading. The number
     of distinct intervals among the reported results is intervals_before_the_refits. The share of
     states in which the set model is closer to the outcome (set_closer) is compared with one half
     and not with zero. One such share is among the test-period intervals that change in full_rerun.
The scoring functions are those of version 1.1, and those of breakdowns.py, contrasts.py and
no_space.py for the results that version 1.2 changed or added. Before they are used on the
repeated fits they are run on the reported fits, and every number that version 1.1 released must
come out the same (released_numbers_reproduced).

In scikit-learn (neural_network/_multilayer_perceptron.py) partial_fit calls _fit, which sets
self._random_state = check_random_state(self.random_state) and then shuffles the row numbers
0..n-1 with that generator. From an integer, check_random_state builds a new generator at every
call. The first call also draws the initial weights from it, which is why the first epoch has an
order of its own. The file of scikit-learn 1.9.1 (reported fits) differs from that of 1.8.0
(repeated fits) in the form of one test for non-finite predictions only.

Usage: python benchmark/v1_2/mlp_order.py  ->  results/v1_2/mlp_order.json
Needs the reported fits and set-model predictions (CS2RB_V11_FITS, CS2RB_V11_CACHE, CS2RB_RUNS),
data/states, data_holdout/states and runs/v1_2_fits/{mlp_order,nospace} (CS2RB_V12_FITS). Eight
to fourteen minutes and 2 GB of memory.

Units: gaps and loss differences are log loss x 1e-3, mean losses are plain log loss. A gap is
set model minus aggregate model. A change is the gap at 100% minus the gap at 20%. The blocks
called disagreement keep the form of version 1.1, with plain log loss and shares as fractions.
"""
from __future__ import annotations

import inspect
import json
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier

import breakdowns as B
import common as C
import contrasts as K
import no_space as N
from common import A, S

FITS = C.FITS12 / "mlp_order"
REPEATED, SECOND_DRAW = "new_order", "new_order_draw2"
REPORTED_SETTINGS, SAME_ORDER = "new_order_reported_settings", "same_order_local"
DRAWS = {"repeated": REPEATED, "second_draw": SECOND_DRAW}
END_SCALES = [0.2, 1.0]                 # the second draw and the two controls have no fits at 50%
APART = (0.05, 0.10, 0.20)              # the disagreements of Table B7
NO_SPACE = "no_space_minus_aggregate"
FIT_SETS = {                            # folder: (use in the result file, minibatch order, settings)
    REPEATED: ("repeated", "new in every epoch",
               "chosen by the six-setting search, repeated with this order rule, and the version 1.0 settings"),
    SECOND_DRAW: ("second_draw", "new in every epoch, drawn again from the second epoch on",
                  "those that the search of new_order chose. The search was not repeated for this draw"),
    REPORTED_SETTINGS: ("control", "new in every epoch, by the rule of new_order", "those reported in version 1.1"),
    SAME_ORDER: ("control", "the same in every epoch after the first, as in version 1.1", "those reported in version 1.1"),
}
MLP_CHANGES = {                         # (fits, minus fits), None for the reported fits
    "new order minus same order, reported settings": (REPORTED_SETTINGS, SAME_ORDER),
    "repeated search minus reported settings, new order": (REPEATED, REPORTED_SETTINGS),
    "repeated track minus reported": (REPEATED, None),
    "second draw minus reported": (SECOND_DRAW, None),
    "same order refitted here minus reported": (SAME_ORDER, None),
}


# ---------------------------------------------------------------- 1. the behaviour itself
class RowOrder(MLPClassifier):
    """MLPClassifier that records the first feature, a row number, of every minibatch it trains on."""

    def _backprop(self, X, *args):
        self.rows.append(X[:, 0].copy())
        return super()._backprop(X, *args)


def row_orders(random_state, epochs=8, n=5000):
    """The row order of each partial_fit call and the weights after the first."""
    X = np.random.default_rng(0).normal(size=(n, 6)).astype(np.float32)
    X[:, 0] = np.arange(n, dtype=np.float32) / n
    y = X[:, 1] * X[:, 2] + X[:, 3] > 0
    model = RowOrder(hidden_layer_sizes=(16, 16), batch_size=1024, random_state=random_state)
    orders, first_weights = [], None
    for _ in range(epochs):
        model.rows = []
        model.partial_fit(X, y, classes=[False, True])
        orders.append(np.concatenate(model.rows))
        if first_weights is None:
            first_weights = np.concatenate([w.ravel() for w in model.coefs_])
    assert all(len(np.unique(o)) == n for o in orders)
    return orders, first_weights


def demonstrate():
    integer, w_integer = row_orders(7)
    instance, w_instance = row_orders(np.random.RandomState(7))

    def describe(orders):
        return dict(epochs=len(orders), distinct_orders=len({o.tobytes() for o in orders}),
                    epochs_with_the_order_of_epoch_2=[i + 1 for i, o in enumerate(orders) if (o == orders[1]).all()])

    source = inspect.getsource(MLPClassifier._fit) + inspect.getsource(MLPClassifier._fit_stochastic)
    return dict(scikit_learn=sklearn.__version__,
                source_lines=[s.strip() for s in source.splitlines() if "check_random_state(" in s or "= shuffle(" in s],
                integer_random_state=describe(integer), random_state_instance=describe(instance),
                same_first_epoch_order=bool((integer[0] == instance[0]).all()),
                same_weights_after_first_epoch=bool((w_integer == w_instance).all()))


# ---------------------------------------------------------------- reading the repeated fits
@contextmanager
def mlp_fits(name):
    """Within the block the version 1.1 code reads its MLP fits from FITS/<name>. None keeps the reported fits."""
    reported = S.load_fit

    def load(out, file):
        return np.load(FITS / name / file) if "__mlp__" in file else reported(out, file)

    A._memo.clear()
    if name:
        S.load_fit = load
    try:
        yield
    finally:
        S.load_fit = reported
        A._memo.clear()


def fit_sets():
    """What each folder of repeated fits holds. The second draw must have the settings of the first."""
    out, settings = {}, {}
    for name, (use, order, rule) in FIT_SETS.items():
        metas = []
        for f in sorted((FITS / name).glob("*.npz")):
            with np.load(f) as z:
                metas.append(json.loads(str(z["meta"])))
        assert all(r["set"] == name for r in metas)
        settings[name] = {r["job"]: r["cfg"] for r in metas}
        records = sum(len(f.read_text().splitlines()) for f in (FITS / name).glob("search__*.jsonl"))
        out[name] = dict(use=use, minibatch_order=order, settings=rule, scales=sorted({r["scale"] for r in metas}),
                         fits=len(metas), search_records=records)
    assert all(settings[REPEATED][job] == cfg for job, cfg in settings[SECOND_DRAW].items())
    return out


def tuned(name, split, m, scale, family="mlp"):
    """Losses (states x seeds), mean validation loss and settings of the tuned fits of one family."""
    with mlp_fits(name):
        return A.D.agg(split, m, scale, family)


def meta_and_test(name, m, scale, seed):
    with mlp_fits(name):
        z = S.load_fit(C.P.FITS, f"{m}__s{scale:g}__mlp__height__tuned__seed{seed}.npz")
        return json.loads(str(z["meta"])), z["p_test"].astype(np.float64)


def compare_with_reported_fits():
    """Two refits of every reported setting at 20% and 100%, against the reported fit: which order rule does it follow?"""
    names = (SAME_ORDER, REPORTED_SETTINGS)
    same_epoch, distance, val = ({n: [] for n in names} for _ in range(3))
    for scale in END_SCALES:
        for m in C.MAPS:
            for seed in C.SEEDS:
                meta0, p0 = meta_and_test(None, m, scale, seed)
                for n in names:
                    meta1, p1 = meta_and_test(n, m, scale, seed)
                    assert meta0["cfg"] == meta1["cfg"]
                    same_epoch[n].append(meta0["iterations"] == meta1["iterations"])
                    distance[n].append(np.abs(p1 - p0).mean())
                    val[n].append(abs(meta1["val_ll"] - meta0["val_ll"]) * 1e3)
    nearer = np.array(distance[SAME_ORDER]) - np.array(distance[REPORTED_SETTINGS])
    out = {n: dict(same_best_epoch=sum(same_epoch[n]), mean_absolute_probability_difference=np.mean(distance[n]),
                   mean_absolute_validation_loss_difference=np.mean(val[n])) for n in names}
    return dict(out, fits=len(nearer), fits_nearer_to_same_order=(nearer < 0).sum(), fits_nearer_to_new_order=(nearer > 0).sum())


# ---------------------------------------------------------------- 2. the results that use the MLP
def run_in_parts(split, specs, maps, weights=None, return_draws=False, run=A.run):
    """analyse_v11.run for seven comparisons at a time. Every part uses the same resamples, so only the memory differs.
    `run` keeps the original function, because full_rerun puts this one in its place."""
    parts = [run(split, specs[i:i + 7], maps, weights, return_draws=True) for i in range(0, len(specs), 7)]
    rows = {n: r for part, _, _ in parts for n, r in part.items()}
    return (rows, np.hstack([d for _, d, _ in parts]), np.vstack([p for _, _, p in parts])) if return_draws else rows


def gaps(split, a, b, maps, scales):
    """The version 1.1 gaps_and_change for any scales that include 20% and 100%."""
    specs = [(f"s{sc:g}", lambda m, sc=sc: A.gap(split, m, sc, a, b)) for sc in scales]
    specs.append(("change", lambda m: A.gap(split, m, 1.0, a, b) - A.gap(split, m, 0.2, a, b)))
    return A.run(split, specs, maps)


@lru_cache(maxsize=None)
def slice_masks(split, m):
    """The game situations of Table B6 as version 1.2 defines them: equipment stored as zero for both sides is missing."""
    return B.corrected_slices(B.state_columns(split, m))


def situations(split):
    """The selected gap at 100% in every game situation, and the pre-plant minus post-plant contrasts."""
    maps = C.SPLIT_MAPS[split]
    names = list(slice_masks(split, maps[0]))
    specs = [(n, lambda m: A.gap(split, m, 1.0, "set_sel", "agg_sel")) for n in names]
    weights = {n: (lambda m, n=n: slice_masks(split, m)[n].astype(np.float64)) for n in names}
    rows, draws, seeds = run_in_parts(split, specs, maps, weights, return_draws=True)

    def minus(a, b):
        i, j = names.index(a), names.index(b)
        return S.combine((rows[a]["point"] - rows[b]["point"]) / 1e3, draws[:, i] - draws[:, j], seeds[i] - seeds[j])

    return {"gaps": rows, "contrasts": {label: minus(a, b) for label, (a, b) in B.CONTRASTS.items()}}


def player_space(split):
    """Set models without player space minus the selected aggregate model, by map group and between Nuke and the other maps.
    The holdout has predictions without player space at 100% only."""
    columns = ("s0.2", "s1", "change") if split == "test" else ("s1",)
    rows = {c: N.terms(NO_SPACE, c) for c in columns}
    return {s: {"groups": {g: N.estimate(split, s, rows, maps) for g, maps in N.GROUPS[split].items()},
                "contrasts": {k: N.contrast(split, s, rows, others) for k, others in N.CONTRASTS[split].items()}} for s in A.SETS}


def round_weighted(split):
    """The selected gap with equal weight for every round in place of every state."""
    def weight(m):
        rounds = A.D.keys(split, m)[C.RK]
        return 1.0 / rounds.groupby(C.RK).demo_id.transform("size").to_numpy()

    rows = C.weighted_selected(split, weight)
    return {k: rows[k] for k in ("s0.2", "s1", "change")}


def selected_ensembles(split):
    """The four-seed ensembles of the two selected families at 100%, and the states in which they are far apart."""
    maps = C.SPLIT_MAPS[split]
    forecasts = [K.ensemble_forecasts(split, m) for m in maps]
    p_set, p_agg = (np.concatenate([p[k] for p in forecasts]) for k in ("selected set", "selected aggregate"))
    y, ids = (np.concatenate([f(split, m) for m in maps]) for f in (A.D.y, A.D.matches))
    loss_set, loss_agg, distance = S.loss(y, p_set), S.loss(y, p_agg), np.abs(p_set - p_agg)
    single = {k: np.concatenate([A.L(split, m, 1.0, k).mean(axis=1) for m in maps]).mean() for k in ("set_sel", "agg_sel")}
    pooled = dict(auc_set=S.auc(y, p_set), auc_aggregate=S.auc(y, p_agg), ll_set=loss_set.mean(), ll_aggregate=loss_agg.mean(),
                  accuracy_set=np.mean((p_set > 0.5) == (y > 0.5)), accuracy_aggregate=np.mean((p_agg > 0.5) == (y > 0.5)),
                  mean_abs_difference=distance.mean(), n_states=len(y),
                  mean_individual_ll_set=single["set_sel"], mean_individual_ll_aggregate=single["agg_sel"],
                  ll_difference=S.estimate([(ids, (loss_set - loss_agg)[:, None, None])], ["gap"])["gap"])
    set_closer, disagreement = np.abs(p_set - y) < np.abs(p_agg - y), {}
    cube = np.stack([loss_set - loss_agg, set_closer], axis=1)[:, :, None]
    for limit in APART:
        apart = distance >= limit
        rows = S.estimate([(ids, cube)], ["ll_difference", "set_closer"], weights=[np.column_stack([apart, apart])], scale=1.0)
        disagreement[f"{limit:.2f}"] = dict(states=apart.sum(), share=apart.mean(), set_ll=loss_set[apart].mean(), aggregate_ll=loss_agg[apart].mean(), **rows)
    return dict(pooled=pooled, disagreement=disagreement)


def score(split, name, scales, published):
    """The main results that use the MLP, from the fits called `name`: the selected and fixed pairs (Tables 4, 7, B5 and B8),
    the two aggregate families against each other, the ensembles (Section 6, Tables 9, B7 and B10), the game situations
    (Table B6), round weighting (Table B9) and the set models without player space (Section 5.4). full_rerun covers the rest
    of version 1.1 for the first draw. The other checks of version 1.2 are not repeated with these fits."""
    maps = C.SPLIT_MAPS[split]
    with mlp_fits(name):
        out = {"selected": gaps(split, "set_sel", "agg_sel", maps, scales),
               "fixed": {f"{s}-mlp": gaps(split, s, "mlp:tuned:height", maps, scales) for s in A.SETS},
               "xgboost_minus_mlp": gaps(split, "xgboost:tuned:height", "mlp:tuned:height", maps, scales),
               "ensemble_families": A.ensemble_families(split, maps),
               "selected_ensembles": selected_ensembles(split),
               "per_map_selected": {m: gaps(split, "set_sel", "agg_sel", [m], scales) for m in maps},
               "situations": situations(split),
               "round_weighted": round_weighted(split),
               "player_space": player_space(split)}
        if published:                   # the fits at the version 1.0 settings, and what the changes of version 1.1 did
            out["v10_refit_selected"] = gaps(split, "set_sel", "agg_v10", maps, scales)
            out["mlp_changes"] = {"height": gaps(split, "mlp:published:height", "mlp:published:base", maps, scales),
                                  "tuning": gaps(split, "mlp:tuned:height", "mlp:published:height", maps, scales),
                                  "both": gaps(split, "mlp:tuned:height", "mlp:published:base", maps, scales)}
    return out


def released(split):
    """The same results as released, in the layout of score()."""
    r = C.reported(split)
    changes = r["aggregate_changes"]
    out = {k: r[k] for k in ("fixed", "ensemble_families", "per_map_selected", "v10_refit_selected")}
    out["selected"] = r["selected" if split == "test" else "C1_C2_selected"]
    if split == "test":
        out["xgboost_minus_mlp"] = {s: v["xgboost tuned minus mlp tuned"] for s, v in changes.items()}
        out["mlp_changes"] = {k: {s: v[f"mlp: {k}"] for s, v in changes.items()} for k in ("height", "tuning", "both")}
        out["selected_ensembles"] = {"pooled": r["pooled_ensemble"], "disagreement": r["disagreement"]}
        same_states = {k: v for k, v in r["breakdown"].items() if k.split("|")[1] not in ("within 3k", "unknown")}
        out["situations"] = {"gaps": same_states, "contrasts": r["breakdown_contrasts"]}
        out["round_weighted"] = r["sensitivity"]["round_weighted"]
        out["player_space"] = {s: {"groups": {"seven_maps": {c: r["ablation"][c][f"{s} no-space minus selected aggregate"] for c in ("s0.2", "s1")}}}
                               for s in A.SETS}
    else:
        out["mlp_changes"] = {"both": {s: v["mlp: both"] for s, v in changes.items()}}
    return out


def assert_equal(mine, ref, where=()):
    """Every number of `mine` that `ref` also has must agree. Returns how many were compared.
    Version 1.1 averaged the selected ensembles in single precision, hence their wider tolerance."""
    if isinstance(mine, dict):
        return sum(assert_equal(v, ref[k], where + (k,)) for k, v in mine.items() if k in ref)
    if isinstance(mine, list):
        assert len(mine) == len(ref), where
        return sum(assert_equal(a, b, where + (i,)) for i, (a, b) in enumerate(zip(mine, ref)))
    assert abs(mine - ref) <= (1e-6 if "selected_ensembles" in where else 1e-8) * max(1.0, abs(ref)), (where, mine, ref)
    return 1


def mlp_loss_change(split, scale):
    """Paired changes in the pooled loss of the tuned MLP."""
    changes = {k: v for k, v in MLP_CHANGES.items() if scale in END_SCALES or v == (REPEATED, None)}
    parts = []
    for m in C.SPLIT_MAPS[split]:
        loss = {n: tuned(n, split, m, scale)[0] for n in {x for pair in changes.values() for x in pair}}
        parts.append((A.D.matches(split, m), np.stack([loss[a] - loss[b] for a, b in changes.values()], axis=1)))
    return S.estimate(parts, list(changes))


def ensemble_changes(split):
    """The four-seed ensembles at 100% with the repeated fits, for each draw:
    loss_change   the loss of the two ensembles with MLP fits, repeated minus reported,
    selected_gap  the gap between the two selected ensembles, with the fits and the validation choice changed one at a time,
    share_apart   the share of states in which these two are at least 5, 10 or 20 points apart, by the same steps.
    Match bootstrap only, as for every ensemble."""
    def with_change(steps):
        return {**steps, "new minus reported": steps["new fits, new choice"] - steps["reported"]}

    parts = {label: ([], []) for label in DRAWS}
    for m in C.SPLIT_MAPS[split]:
        y, ids, p, choice = A.D.y(split, m), A.D.matches(split, m), {}, {}
        for name in (None, *DRAWS.values()):
            with mlp_fits(name):
                p[name], choice[name] = K.ensemble_forecasts(split, m), A.D.selected_agg(m, 1.0)
        p_set = p[None]["selected set"]
        for label, name in DRAWS.items():
            aggregate = {"reported": p[None][choice[None]], "new fits, reported choice": p[name][choice[None]],
                         "reported fits, new choice": p[None][choice[name]], "new fits, new choice": p[name][choice[name]]}
            losses = {("loss_change", e): S.loss(y, p[name][e]) - S.loss(y, p[None][e]) for e in ("mlp", K.MIX)}
            losses |= {("selected_gap", k): v for k, v in with_change({k: S.loss(y, p_set) - S.loss(y, v) for k, v in aggregate.items()}).items()}
            shares = {(f"{limit:.2f}", k): v for limit in APART
                      for k, v in with_change({k: (np.abs(p_set - v) >= limit).astype(np.float64) for k, v in aggregate.items()}).items()}
            for part, columns in zip(parts[label], (losses, shares)):
                part.append((ids, np.stack(list(columns.values()), axis=1)[:, :, None]))

    out = {}
    for label, (loss_parts, share_parts) in parts.items():
        out[label] = {"loss_change": {}, "selected_gap": {}, "share_apart": {f"{limit:.2f}": {} for limit in APART}}
        for (block, k), rec in S.estimate(loss_parts, list(losses)).items():
            out[label][block][k] = rec
        for (limit, k), rec in S.estimate(share_parts, list(shares), scale=1.0).items():
            out[label]["share_apart"][limit][k] = rec
    return out


# ---------------------------------------------------------------- which intervals change their reading
def intervals(results, where=()):
    """Every interval of a nested result with its place in it. The version 1.1 slice of 116 states has none."""
    if isinstance(results, dict) and {"point", "lo", "hi"} <= results.keys():
        if np.isfinite(results["lo"]):
            yield "/".join(where), results
    elif isinstance(results, dict):
        for k, v in results.items():
            yield from intervals(v, where + (k,))


INTERVAL_COUNTS = (
    "For interval_changes and full_rerun. intervals counts the entries with an interval that both results have, move_with_the_mlp_fits those "
    "whose estimate moves, and change_reading those that then start or stop excluding zero. They are listed under which. Some results stand "
    "under two names. Under distinct, entries that have the same estimate and interval ends before and after the refits are counted once, and "
    "repeats gives the name under which such an entry was counted. Entries that agree only before the refits or only after them, because the "
    "refits change the pair that the validation rule selects, are counted separately. distinct/intervals can therefore exceed the number of "
    "distinct intervals among the reported results, which is intervals_before_the_refits. set_closer is a share of states. It is compared "
    "with one half, not with zero (compared_with), and shares_that_change_reading is the number of such shares among the distinct intervals "
    "that change their reading.")


def reading_changes(reported, repeated):
    """The number of intervals in both results, of those that move with the MLP fits, and of those that then start or stop
    excluding zero, which are listed. An interval that stands under two names before and after the refits is counted once
    under `distinct`, where intervals_before_the_refits compares the reported values alone.
    set_closer is a share of states, so it is read against one half."""
    old, new = dict(intervals(reported)), dict(intervals(repeated))

    def is_share(k):
        return k.endswith("set_closer")

    def excludes(k, r):
        no_difference = 0.5 if is_share(k) else 0.0
        return r["lo"] > no_difference or r["hi"] < no_difference

    def values(k, results=(old, new)):
        return tuple(round(r[k][f], 9) for r in results for f in ("point", "lo", "hi"))

    shared, first = [k for k in old if k in new], {}
    for k in shared:
        first.setdefault(values(k), k)
    moved = [k for k in shared if abs(new[k]["point"] - old[k]["point"]) > 1e-9]
    which = {k: {"now_excludes_no_difference": excludes(k, new[k]), "reported": {f: old[k][f] for f in ("point", "lo", "hi")},
                 "repeated": {f: v for f, v in new[k].items() if f != "order_free"},
                 **({"compared_with": 0.5} if is_share(k) else {}), **({"repeats": first[values(k)]} if first[values(k)] != k else {})}
             for k in moved if excludes(k, old[k]) != excludes(k, new[k])}
    distinct = {name: sum(first[values(k)] == k for k in keys) for name, keys in
                (("intervals", shared), ("move_with_the_mlp_fits", moved), ("change_reading", which))}
    distinct["shares_that_change_reading"] = sum(is_share(k) and first[values(k)] == k for k in which)
    distinct["intervals_before_the_refits"] = len({values(k, (old,)) for k in shared})
    return dict(intervals=len(shared), move_with_the_mlp_fits=len(moved), change_reading=len(which), distinct=distinct, which=which)


def full_rerun(split):
    """The version 1.1 analysis of one period, complete, with the MLP fits of the first draw."""
    whole, A.run = A.run, run_in_parts
    try:
        with mlp_fits(REPEATED), np.errstate(invalid="ignore"):         # the slice of 116 states is empty in some resamples
            return A.analyse_test() if split == "test" else A.analyse_holdout()
    finally:
        A.run = whole


# ---------------------------------------------------------------- 3. families, settings and where the gap changes
def cells():
    """For each map and scale: the settings and mean validation losses, and the family the validation rule picks."""
    out = []
    for m in C.MAPS:
        for scale in A.SCALES:
            sources = {"reported": None, "repeated": REPEATED}
            if scale in END_SCALES:
                sources["second_draw"] = SECOND_DRAW
            xgb = tuned(None, "test", m, scale, "xgboost")[1]
            row = dict(map=m, scale=scale, xgboost_validation_loss=xgb, mlp={}, selected={})
            for label, name in sources.items():
                _, val, cfg = tuned(name, "test", m, scale)
                row["mlp"][label] = dict(width=cfg["hidden"][0], alpha=cfg["alpha"], validation_loss=val)
                row["selected"][label] = "mlp" if val < xgb else "xgboost"
            log = [json.loads(line) for line in (FITS / REPEATED / f"search__{m}__s{scale:g}.jsonl").read_text().splitlines()]
            row["repeated_search"] = [dict(width=r["cfg"]["hidden"][0], alpha=r["cfg"]["alpha"], validation_loss=r["val_ll"]) for r in log]
            best, chosen = min(row["repeated_search"], key=lambda r: r["validation_loss"]), row["mlp"]["repeated"]
            assert len(log) == 6 and (best["width"], best["alpha"]) == (chosen["width"], chosen["alpha"])
            out.append(row)
    return out


def summarise(table):
    """Width counts over the 21 cells, the maps on which each family is selected, and the cells whose family changes."""
    widths = {k: {str(w): sum(r["mlp"][k]["width"] == w for r in table) for w in (64, 128, 256)} for k in ("reported", "repeated")}
    changed = {k: [dict(map=r["map"], scale=r["scale"], reported=r["selected"]["reported"], now=r["selected"][k])
                   for r in table if r["selected"].get(k, r["selected"]["reported"]) != r["selected"]["reported"]]
               for k in ("repeated", "second_draw")}
    families = {k: {f"s{sc:g}": {f: sum(r["selected"].get(k) == f for r in table if r["scale"] == sc) for f in ("xgboost", "mlp")}
                    for sc in (A.SCALES if k != "second_draw" else END_SCALES)} for k in ("reported", "repeated", "second_draw")}
    same_setting = sum(all(r["mlp"]["reported"][f] == r["mlp"]["repeated"][f] for f in ("width", "alpha")) for r in table)
    return dict(cells=len(table), width_counts=widths, cells_with_unchanged_setting=same_setting,
                maps_by_selected_family=families, selected_family_changes=changed)


def gap_steps(split, scale, name):
    """The selected gap with the fits and the validation choice changed one at a time, and what each map adds.
    `contribution` is a map's change in gap times its share of the states, so the contributions sum to the pooled change."""
    maps = C.SPLIT_MAPS[split]
    n_all = sum(len(A.D.y(split, m)) for m in maps)
    parts, by_map = [], []
    for m in maps:
        set_loss = A.D.setm(split, m, scale, A.D.selected_set(m, scale))
        xgb, xgb_val, _ = tuned(None, split, m, scale, "xgboost")
        old, old_val, _ = tuned(None, split, m, scale)
        new, new_val, _ = tuned(name, split, m, scale)
        old_choice, new_choice = ("mlp" if v < xgb_val else "xgboost" for v in (old_val, new_val))
        with_old, with_new = {"xgboost": xgb, "mlp": old}, {"xgboost": xgb, "mlp": new}
        variants = {"reported": with_old[old_choice], "new fits, reported choice": with_new[old_choice],
                    "reported fits, new choice": with_old[new_choice], "new fits, new choice": with_new[new_choice]}
        gap = {k: set_loss - v for k, v in variants.items()}
        gap["new minus reported"] = gap["new fits, new choice"] - gap["reported"]
        parts.append((A.D.matches(split, m), np.stack(list(gap.values()), axis=1)))
        share = len(set_loss) / n_all
        by_map.append(dict(map=m, state_share=share, reported_choice=old_choice, new_choice=new_choice,
                           validation_margin_reported=(xgb_val - old_val) * 1e3, validation_margin_new=(xgb_val - new_val) * 1e3,
                           loss=dict(xgboost=xgb.mean(), mlp_reported=old.mean(), mlp_new=new.mean()),
                           gap_reported=gap["reported"].mean() * 1e3, gap_new=gap["new fits, new choice"].mean() * 1e3,
                           contribution=gap["new minus reported"].mean() * 1e3 * share))
    pooled = S.estimate(parts, list(gap))
    assert abs(sum(r["contribution"] for r in by_map) - pooled["new minus reported"]["point"]) < 1e-9
    return dict(pooled=pooled, by_map=by_map)


def main():
    out = {"check": "MLP search and fits repeated with a new minibatch order in every epoch",
           "status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md.",
           "units": "Gaps and loss differences in log loss x 1e-3, first model minus second. Mean losses, and the blocks called "
                    "disagreement, in plain log loss. Shares are fractions. Negative gaps favour the set model.",
           "demonstration": demonstrate(), "fit_sets": fit_sets(), "refits_against_reported_fits": compare_with_reported_fits()}
    table = cells()
    out["settings"] = dict(summarise(table), by_cell=table)
    for split in C.SPLIT_MAPS:
        C.assert_baseline(split)
    out["reported"] = {split: score(split, None, A.SCALES, published=True) for split in C.SPLIT_MAPS}
    out["released_numbers_reproduced"] = {split: assert_equal(out["reported"][split], released(split)) for split in C.SPLIT_MAPS}
    out["repeated"] = {split: score(split, REPEATED, A.SCALES, published=True) for split in C.SPLIT_MAPS}
    out["second_draw"] = {split: score(split, SECOND_DRAW, END_SCALES, published=False) for split in C.SPLIT_MAPS}
    out["mlp_loss_change"] = {split: {f"s{sc:g}": mlp_loss_change(split, sc) for sc in A.SCALES} for split in C.SPLIT_MAPS}
    out["ensemble_changes"] = {split: ensemble_changes(split) for split in C.SPLIT_MAPS}
    out["selected_gap_steps"] = {label: {split: {f"s{sc:g}": gap_steps(split, sc, name) for sc in END_SCALES} for split in C.SPLIT_MAPS}
                                 for label, name in DRAWS.items()}
    out["interval_counts"] = INTERVAL_COUNTS
    out["interval_changes"] = {label: {split: reading_changes(out["reported"][split], out[label][split]) for split in C.SPLIT_MAPS} for label in DRAWS}
    out["full_rerun"] = {split: reading_changes(C.reported(split), full_rerun(split)) for split in C.SPLIT_MAPS}
    print("written", C.write("mlp_order", out).name)


if __name__ == "__main__":
    main()
