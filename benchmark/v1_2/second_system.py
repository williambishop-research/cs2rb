"""How far do the results of version 1.1 move when its aggregate models are refitted on a second system?

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. The reported fits and results are unchanged.

The reported aggregate fits were made on Linux with one thread per fit. Every fit used here was
made on Windows and has a counterpart among them with the same training matches, setting and seed.
The script
  1. checks and lists what the three sets of refit_second_system.py hold. Each contains the selected
     aggregate model of all seven maps at 20% and at 100% of the training matches,
  2. compares the loss of every such fit with that of the reported fit. Next to the three sets it
     uses the MLP refits of mlp_order.py that keep the row order of version 1.1 (tuned settings at
     20% and 100%, two threads) and the fits of version 1.0 (four threads). Those came first:
     version 1.1 repeated them on Linux at the version 1.0 settings and three scales. It also
     compares fits made on the second system with each other: set a with set b, whose inputs were
     standardised with slightly different means and standard deviations, and two threads with one.
     The largest differences listed are the largest among these fits. They are no limit, and a
     further refit can differ by more,
  3. scores the selected gap at 20% and at 100% and its change again with each set in place of the
     reported aggregate fits, and gives the movement of the point and of the interval ends. Each
     estimate also has the seed-order-free interval that contrasts.py explains. The set models are
     the same in every row, those of version 1.0, which were fitted on Windows and are not
     refitted. The three sets are not three independent repeats. They share the settings, the seeds
     and part of the row draws, and set b uses means and standard deviations that fit_v11.py does
     not produce. Each interval end comes with its Monte Carlo standard error, because an end closer
     to zero than about three of these can change side when the bootstrap is drawn again,
  4. looks for the reason. XGBoost draws 90% of the training rows for every tree. The script reads
     which rows it draws with one and with two threads, and compares fits with one and two threads
     when all rows are used. These fits are made when the script runs, so they show the behaviour of
     the system that runs it. Their number of threads is set in the script and does not depend on
     OMP_NUM_THREADS. The result file was written on the second system, and the effect of the number
     of threads was not measured on Linux. The script also compares the distance between
     two fits with the same seed (on two systems, or with one and two threads) with the distance
     between fits with different seeds, for their probabilities and for their mean losses.

Usage: python benchmark/v1_2/second_system.py  ->  results/v1_2/second_system.json
Needs the reported fits and set-model predictions (CS2RB_V11_FITS, CS2RB_V11_CACHE, CS2RB_RUNS),
runs/v1_2_fits/{second_system,mlp_order} (CS2RB_V12_FITS), data/states and data_holdout/states.
One and a half to three minutes and 1.6 GB of memory.

Units: log loss x 1e-3. A gap is set model minus aggregate model. A loss difference is refit minus
reported fit unless it is labelled otherwise.
"""
from __future__ import annotations

import json
import platform
from functools import cache

import numpy as np
import pandas as pd
import xgboost as xgb
from threadpoolctl import threadpool_limits

import common as C
import contrasts as K
import refit_second_system as R
from common import A, S

FITS = pd.read_csv(C.P.RESULTS / "fits.csv", index_col="job")
SETS = ("a", "b", "c")
COLUMNS = {"s0.2": (0.2,), "s1": (1.0,), "change": (1.0, 0.2)}      # the scales that each estimate uses
QUANTITIES = ("validation", "test", "holdout")          # Overpass has no holdout states
SOURCES = {
    "a": "set a of refit_second_system.py (inputs as version 1.1 made them) minus the reported fits",
    "b": "set b of refit_second_system.py (standardised with less precise means and standard deviations) minus the reported fits",
    "c": "set c of refit_second_system.py (inputs of set a, two threads per fit) minus the reported fits",
    "mlp_same_order": "MLP refits of mlp_order.py with the row order of version 1.1 minus the reported fits",
    "v1_0": "fits of version 1.0 minus the fits that repeated them in version 1.1, 28 features and the version 1.0 settings",
}


# ---------------------------------------------------------------- 1. what the three sets hold
def contents(name):
    """The groups of four seeds in one set. The files must be these fits and no others."""
    cells = R.cells(name)
    assert {f.name for f in (R.ARCHIVED / name).glob("*.npz")} == {R.file_name(name, *c, s) for c in cells for s in C.SEEDS}
    selected = {(m, scale, K.family_of(m, scale, "agg_sel")) for m in C.MAPS for scale in R.SCALES}
    assert selected <= {c[:3] for c in cells}
    return dict(fits=len(cells) * len(C.SEEDS),
                groups=[dict(map=m, scale=scale, family=family, selected=(m, scale, family) in selected, threads=threads, seeds=C.SEEDS,
                             setting=R.REPORTED[m, scale][family]["cfg"]) for m, scale, family, threads in cells])


# ---------------------------------------------------------------- 2. losses of single fits
def mean_losses(m, arrays, validation):
    """Mean loss of one fit on the three partitions, from its test and holdout probabilities and its validation loss."""
    out = dict.fromkeys(QUANTITIES)
    out["validation"] = float(validation)
    for split, maps in C.SPLIT_MAPS.items():
        if m in maps:
            out[split] = S.loss(A.D.y(split, m), arrays[f"p_{split}"]).mean()
    return out


@cache
def refit_loss(name, m, scale, family, threads, seed):
    with np.load(R.ARCHIVED / name / R.file_name(name, m, scale, family, threads, seed)) as z:
        return mean_losses(m, z, z["val"])


def reported_loss(m, scale, family, seed, settings="tuned", features="height"):
    r = FITS.loc[f"{m}__s{scale:g}__{family}__{features}__{settings}__seed{seed}"]
    return {q: r[f"{q}_log_loss"] if q != "holdout" or m in C.HOLDOUT_MAPS else None for q in QUANTITIES}


def same_order_mlp_loss(m, scale, seed):
    with np.load(C.FITS12 / "mlp_order" / "same_order_local" / f"{m}__s{scale:g}__mlp__height__tuned__seed{seed}.npz") as z:
        return mean_losses(m, z, json.loads(str(z["meta"]))["val_ll"])


def v10_loss(m, scale, family, seed):
    """The losses that version 1.0 recorded for its fit."""
    job = f"{m}__s{scale:g}__seed{seed}__{family}"
    r = json.loads((C.P.ROOT / "results" / "jobs" / job / "metrics.json").read_text())
    out = dict(validation=r["val"]["log_loss"], test=r["test"]["log_loss"], holdout=None)
    if m in C.HOLDOUT_MAPS:
        r = json.loads((C.P.RUNS / "holdout_v1" / "jobs" / job / "metrics.json").read_text())
        out["holdout"] = r["holdout"]["log_loss"]
    return out


def difference(m, scale, family, threads, seed, new, old):
    return dict(map=m, scale=scale, family=family, threads=threads, seed=seed,
                **{q: None if new[q] is None else (new[q] - old[q]) * 1e3 for q in QUANTITIES})


def against_reported():
    """Every refit on the second system minus the reported fit of the same training matches, setting and seed."""
    out = {name: [difference(*c, s, refit_loss(name, *c, s), reported_loss(*c[:3], s)) for c in R.cells(name) for s in C.SEEDS] for name in SETS}
    out["mlp_same_order"] = [difference(m, scale, "mlp", 2, s, same_order_mlp_loss(m, scale, s), reported_loss(m, scale, "mlp", s))
                             for scale in (0.2, 1.0) for m in C.MAPS for s in C.SEEDS]
    out["v1_0"] = [difference(m, scale, family, 4, s, v10_loss(m, scale, family, s), reported_loss(m, scale, family, s, "published", "base"))
                   for family in A.AGGS for scale in A.SCALES for m in C.MAPS for s in C.SEEDS]
    return out


def every_fit_once(reported):
    """The rows of all sources with their source. The MLP fits of set c are also in mlp_same_order and count once."""
    twice = [r for r in reported["c"] if r["family"] == "mlp"]
    assert twice and all(r in reported["mlp_same_order"] for r in twice)
    return [dict(r, source=name) for name, rows in reported.items() for r in rows if name != "c" or r not in twice]


def between_refits():
    """Fits of the second system minus each other. `threads` is the number of the first of the two."""
    one, two = [c for c in R.cells("b") if c not in R.cells("a")]
    return {"set a minus set b": [difference(*c, s, refit_loss("a", *c, s), refit_loss("b", *c, s)) for c in R.cells("a") for s in C.SEEDS],
            "set c minus set a (two threads minus one)": [difference(*c, s, refit_loss("c", *c, s), refit_loss("a", *a, s))
                                                          for c, a in zip(R.cells("c"), R.cells("a")) for s in C.SEEDS],
            "two threads minus one, set b": [difference(*two, s, refit_loss("b", *two, s), refit_loss("b", *one, s)) for s in C.SEEDS]}


def summarise(rows, by=("scale", "family", "threads")):
    """Median and largest absolute difference, and the mean difference, for each group of fits."""
    out = []
    for key in sorted({tuple(r[k] for k in by) for r in rows}):
        group = [r for r in rows if tuple(r[k] for k in by) == key]
        entry = dict(zip(by, key), fits=len(group))
        for q in QUANTITIES:
            have = [r for r in group if r[q] is not None]
            if have:
                worst = max(have, key=lambda r: abs(r[q]))
                entry[q] = dict(fits=len(have), median_absolute=np.median([abs(r[q]) for r in have]), largest_absolute=abs(worst[q]),
                                largest_fit={k: worst[k] for k in ("source", "map", "seed", "threads") if k in worst},
                                mean=np.mean([r[q] for r in have]))
        out.append(entry)
    return out


# ---------------------------------------------------------------- 3. the selected gap and its change
@cache
def probabilities(name, split, m, scale):
    """Probabilities (states x seeds) of the selected aggregate model of one map and scale, as reported or refitted."""
    if name == "reported":
        family = K.family_of(m, scale, "agg_sel")
        fits = [S.load_fit(C.P.FITS, f"{m}__s{scale:g}__{family}__height__tuned__seed{s}.npz") for s in C.SEEDS]
    else:
        cell = R.selected_cell(name, m, scale)
        fits = [np.load(R.ARCHIVED / name / R.file_name(name, *cell, s)) for s in C.SEEDS]
    return np.column_stack([z[f"p_{split}"] for z in fits])


def aggregate_loss(name, split, m, scale):
    """Losses (states x seeds) of the same models."""
    return S.loss(A.D.y(split, m)[:, None], probabilities(name, split, m, scale))


def gap(name, split, m, column):
    """Set model minus aggregate model (states x seeds) at one scale, or the change of that gap from 20% to 100%."""
    first, *rest = [A.L(split, m, scale, "set_sel") - aggregate_loss(name, split, m, scale) for scale in COLUMNS[column]]
    return first - rest[0] if rest else first


def order_free(name, split, column, rec):
    """The seed-order-free interval of contrasts.py: one seed variance for each map, model and scale instead of four paired totals."""
    maps = C.SPLIT_MAPS[split]
    n_all = sum(len(A.D.y(split, m)) for m in maps)
    totals = np.array([x.sum(axis=0) / n_all * 1e3 for m in maps for scale in COLUMNS[column]
                       for x in (A.L(split, m, scale, "set_sel"), aggregate_loss(name, split, m, scale))])
    var = totals.var(axis=1, ddof=1) / len(C.SEEDS)
    lo, hi, dof = K.t_interval(rec["point"], rec["se_boot"], var)
    return dict(point=rec["point"], lo=lo, hi=hi, se_match=rec["se_boot"], se_seed=np.sqrt(var.sum()), dof=dof,
                end_monte_carlo_se=monte_carlo_se(rec, var))


def monte_carlo_se(rec, seed_variances):
    """How far an interval end moves when the match standard error is off by one standard error of its own, which is about
    1 / sqrt(2B) of it for B bootstrap draws. An end closer to zero than about three times this value can change side
    when the bootstrap is drawn again."""
    wider = rec["se_boot"] * (1 + 1 / np.sqrt(2 * S.N_BOOT))
    return K.t_interval(rec["point"], wider, seed_variances)[1] - K.t_interval(rec["point"], rec["se_boot"], seed_variances)[1]


def selected_gap(split, column):
    """One estimate with the reported fits and with each set, and the paired difference from the reported one."""
    names = ("reported", *SETS)
    specs = [(name, lambda m, name=name: gap(name, split, m, column)) for name in names]
    specs += [(f"{name} minus reported", lambda m, name=name: gap(name, split, m, column) - gap("reported", split, m, column)) for name in SETS]
    out = A.run(split, specs, C.SPLIT_MAPS[split])
    for name in names:
        out[name]["end_monte_carlo_se"] = monte_carlo_se(out[name], np.array([out[name]["sd_seed"] ** 2 / len(C.SEEDS)]))
        out[name]["order_free"] = order_free(name, split, column, out[name])
    return out


def includes_zero(estimates):
    """Whether zero lies in the interval of version 1.1 and in the seed-order-free one."""
    return {name: dict(interval=not K.excludes_zero(estimates[name]), order_free=not K.excludes_zero(estimates[name]["order_free"]))
            for name in ("reported", *SETS)}


def movements(gaps, column):
    """Movement of the point and of both interval ends for each period and set, and the largest of each."""
    rows = [dict(period=split, set=name, **{f"{k}_movement": g[column][name][k] - g[column]["reported"][k] for k in ("point", "lo", "hi")})
            for split, g in gaps.items() for name in SETS]

    def largest(quantities):
        r, k = max(((r, k) for r in rows for k in quantities), key=lambda x: abs(x[0][f"{x[1]}_movement"]))
        return dict(period=r["period"], set=r["set"], quantity=k, movement=r[f"{k}_movement"])

    return dict(rows=rows, largest_point=largest(["point"]), largest_interval_end=largest(["lo", "hi"]))


# ---------------------------------------------------------------- 4. why the same seed gives another model
def rows_drawn(threads, seed, n=5000):
    """Which of n artificial rows XGBoost uses for its first tree. The tree grows until every row drawn is alone in a leaf,
    so the rows drawn, and no others, get their own target back."""
    X = np.column_stack(np.divmod(np.arange(n), 250))
    target = np.random.default_rng(0).permutation(n)
    model = xgb.XGBRegressor(n_estimators=1, learning_rate=1, max_depth=0, min_child_weight=0, reg_lambda=0, base_score=0,
                             subsample=0.9, tree_method="hist", random_state=seed, n_jobs=threads)
    with threadpool_limits(limits=threads):                 # n_jobs alone is capped by OMP_NUM_THREADS
        drawn = np.abs(model.fit(X, target).predict(X) - target) < 0.25
    assert drawn.sum() == model.get_booster().trees_to_dataframe().Cover[0]
    return drawn


def row_draws():
    """The rows drawn with one and with two threads, for the four seeds."""
    out = []
    for seed in C.SEEDS:
        one, two = rows_drawn(1, seed), rows_drawn(2, seed)
        half = len(one) // 2
        out.append(dict(seed=seed, rows=len(one), one_thread=one.sum(), two_threads=two.sum(), both=(one & two).sum(),
                        differ_in_first_half=(one != two)[:half].sum(), differ_in_second_half=(one != two)[half:].sum()))
    return out


def thread_effect(m="de_anubis", scale=0.2, seed=C.SEEDS[0]):
    """Two threads against one thread for one reported setting, with 90% of the training rows in every tree and with all rows.
    The other options are those of fit_xgb in fit_v11.py."""
    order, frames = R.load_map(m)
    data = R.inputs("a", scale, order, frames)
    cfg = R.REPORTED[m, scale]["xgboost"]["cfg"]
    out = dict(map=m, scale=scale, seed=seed, setting=cfg)
    for name, share in (("rows_sampled", 0.9), ("all_rows", 1.0)):
        p = []
        for threads in (1, 2):
            model = xgb.XGBClassifier(subsample=share, colsample_bytree=0.9, tree_method="hist", early_stopping_rounds=50,
                                      random_state=seed, eval_metric="logloss", n_jobs=threads, **cfg)
            with threadpool_limits(limits=threads):
                model.fit(*data["train"], eval_set=[data["validation"]], verbose=False)
                p.append(model.predict_proba(data["test"][0])[:, 1].astype(np.float64))
        out[name] = dict(rms_difference=rms(p[1] - p[0]), largest_difference=np.abs(p[1] - p[0]).max())
    return out


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def distances(split):
    """How far apart two XGBoost fits at 100% are, for fits with the same seed and with different seeds, over the maps where
    XGBoost is selected: the root mean square difference between their probabilities (mean over the pairs of fits) and the
    absolute difference between their mean losses (median over the pairs)."""
    maps = [m for m in C.SPLIT_MAPS[split] if K.family_of(m, 1.0, "agg_sel") == "xgboost"]
    pairs = [("reported", "reported"), *(("reported", name) for name in SETS), ("a", "b"), ("a", "c")]
    same = np.eye(len(C.SEEDS), dtype=bool)
    out = {}
    for one, two in pairs:
        p, q = ([probabilities(name, split, m, 1.0).astype(np.float64) for m in maps] for name in (one, two))
        rms_p = np.array([[[rms(a - b) for b in y.T] for a in x.T] for x, y in zip(p, q)])
        x, y = (np.array([aggregate_loss(name, split, m, 1.0).mean(axis=0) for m in maps]) * 1e3 for name in (one, two))
        loss = np.abs(x[:, :, None] - y[:, None, :])
        groups = {"different_seeds": ~same} if one == two else {"same_seed": same, "different_seeds": ~same}
        out[f"{one} and {two}"] = {k: dict(rms_probability_difference=rms_p[:, g].mean(), median_loss_difference=np.median(loss[:, g]))
                                   for k, g in groups.items()}
    return dict(maps=maps, pairs=out)


def main():
    base = {split: C.assert_baseline(split) for split in C.SPLIT_MAPS}
    gaps = {split: {column: selected_gap(split, column) for column in COLUMNS} for split in C.SPLIT_MAPS}
    assert all(abs(gaps[split][column]["reported"][k] - base[split][column][k]) < 1e-9
               for split in C.SPLIT_MAPS for column in COLUMNS for k in ("point", "lo", "hi"))
    reported, between = against_reported(), between_refits()
    out = {"check": "Aggregate models of version 1.1 refitted on a second system with the same settings and seeds",
           "status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md.",
           "units": "Log loss x 1e-3, except the differences between probabilities under cause. Gaps are set model minus aggregate model. "
                    "s0.2 and s1 are the gaps at 20% and 100% of the training matches, and change is the second minus the first. "
                    "Loss differences are refit minus reported fit unless the source says otherwise. In movement, point_movement, "
                    "lo_movement and hi_movement are the shifts of the estimate and of the two ends of its version 1.1 interval, "
                    "refitted minus reported. They are not an interval.",
           "intervals": "95%, with the match bootstrap and the four seeds paired by index, as in version 1.1. order_free has the same match "
                        "component and one seed variance for every map, model and scale. end_monte_carlo_se is the standard error of an interval end "
                        "that comes from the finite number of bootstrap draws. An interval end closer to zero than about three times "
                        "this value can change side when the bootstrap is drawn again, and so can its entry in zero_in_interval.",
           "sets": {name: contents(name) for name in SETS},
           "loss_differences": {"sources": SOURCES,
                                "by_source": {k: summarise(rows) for k, rows in reported.items()},
                                "all_sources": summarise(every_fit_once(reported), by=("scale", "family")),
                                "between_refits": {k: summarise(rows) for k, rows in between.items()},
                                "fits": reported, "fits_between_refits": between},
           "selected_gap": gaps,
           "zero_in_interval": {split: {column: includes_zero(g[column]) for column in COLUMNS} for split, g in gaps.items()},
           "movement": {column: movements(gaps, column) for column in COLUMNS},
           "cause": {"system": platform.system(), "xgboost": xgb.__version__, "rows_drawn": row_draws(),
                     "two_threads_against_one": thread_effect(),
                     "distance_between_fits": {split: distances(split) for split in C.SPLIT_MAPS}}}
    print("written", C.write("second_system", out).name)


if __name__ == "__main__":
    main()
