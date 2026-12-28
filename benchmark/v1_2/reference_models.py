"""Four simple reference models that give a scale for the differences between the published models.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. No reported fit, gap or interval depends on it.

Why. At 100% of the training matches the selected set model is ahead of the selected aggregate model
by 0.98 x 10^-3 log loss on the test period and 0.61 x 10^-3 on the holdout. This script gives the
distance from the same aggregate model to four simple models, and what that model itself gains from
more data, so that a reader can judge the size of the advantage.

What. For every map, at 20% and at 100% of the training matches (the subsets of fit_v11.py):
  constant                       the share of training states whose round the CT side won
  win_rate_table                 the CT win rate of the training states by CT players alive, T players
                                 alive and bomb planted or not. Every cell gets one more state with the
                                 constant as its result, so an empty cell gives the constant
  logistic_regression            on the 34 aggregate features, standardised as in fit_v11.py
  logistic_regression_man_count  the same with one more indicator for every cell of the table that has at
                                 least 50 training states
The regressions minimise the mean log loss plus penalty / 2 times the sum of the squared coefficients.
The penalty is the one of four values with the lowest validation loss. They are simple references and
not tuned competitors. Nothing in the four models is random.

The references are scored like the published fits, on the test period and on the holdout:
  measures                  log loss, Brier score and AUC of every model
  minus_selected_aggregate  loss of a model minus the loss of the selected aggregate model
  change_with_data          loss of a model at 100% of the training matches minus its loss at 20%
  advantage_as_share_of     the lead of the selected set model at 100%, divided by the lead of the
                            selected aggregate model over each reference, and by what that model gains
                            from five times as many training matches
  loss_by_map               log loss of every model on every map

Usage
  python benchmark/v1_2/reference_models.py                              both steps, one map after the other
  python benchmark/v1_2/reference_models.py fit --maps de_nuke de_dust2  step 1 for these maps
  python benchmark/v1_2/reference_models.py score                        step 2
Step 1 fits the references and writes their probabilities to runs/v1_2_fits/reference_models/<map>.npz
(CS2RB_V12_FITS), in place of any earlier file. Step 2 reads the seven files and writes
results/v1_2/reference_models.json. No map depends on another, so step 1 can be split over several
processes, and the result file is the same.

Needs data/states, data_holdout/states, the version 1.1 fits, the packed set-model predictions and
runs/v1_full (locations in common.py). Step 2 needs no state tables. Step 1 takes about seven
minutes in one process and two and a half in three, and step 2 one minute. Each process needs up to
2 GB of memory.
"""
from __future__ import annotations

import argparse
import json
from functools import cache

import numpy as np
import sklearn
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import common as C
import fit_v11 as F
from common import A, S
from refit_second_system import FEATURES, load_map

FITS = C.FITS12 / "reference_models"
SCALES = {"s0.2": 0.2, "s1": 1.0}
PENALTIES = [1e-6, 1e-5, 1e-4, 1e-3]
CELLS, MIN_STATES = 72, 50
REFERENCES = ["constant", "win_rate_table", "logistic_regression", "logistic_regression_man_count"]
PUBLISHED = {"xgboost": "xgboost:tuned:height", "mlp": "mlp:tuned:height", "deepsets": "deepsets", "settransformer": "settransformer",
             "selected_aggregate": "agg_sel", "selected_set": "set_sel"}          # name here -> name in analyse_v11.py
MODELS = [*REFERENCES, *PUBLISHED]


# ---------------------------------------------------------------- 1. fits
def cell(frame):
    """The cell of the win-rate table that each state belongs to."""
    return (12 * frame.ct_alive + 2 * frame.t_alive + (frame.planted > 0.5)).to_numpy(int)


def fit_references(train, validation, scored):
    """Fits the references on one training set. Returns {(split, model): probabilities} for the tables in `scored`, and
    what was fitted."""
    y = train.label_ct.to_numpy(np.float64)
    constant = y.mean()
    states = np.bincount(cell(train), minlength=CELLS)
    rate = (np.bincount(cell(train), weights=y, minlength=CELLS) + constant) / (states + 1)
    with_indicator = np.flatnonzero(states >= MIN_STATES)
    standardisation = F.prep(train, FEATURES)[2]

    def inputs(frame, man_count):
        X = F.prep(frame, FEATURES, standardisation)[0].astype(np.float64)
        return np.hstack([X, cell(frame)[:, None] == with_indicator]) if man_count else X

    p, fitted = {}, {"training_states": len(train), "training_matches": train.match_id.nunique(), "constant": constant,
                     "cells_with_training_states": int((states > 0).sum()), "indicators": len(with_indicator)}
    for split, frame in scored.items():
        p[split, "constant"] = np.full(len(frame), constant)
        p[split, "win_rate_table"] = rate[cell(frame)]
    for name in ("logistic_regression", "logistic_regression_man_count"):
        man_count = name.endswith("man_count")
        X, X_validation = inputs(train, man_count), inputs(validation, man_count)
        # the default tolerance of 1e-4 stops short of the minimum, by up to 0.02 in a single probability
        fits = [LogisticRegression(C=1 / (penalty * len(y)), solver="newton-cholesky", tol=1e-8).fit(X, y) for penalty in PENALTIES]
        loss = [F.log_loss(validation.label_ct, fit.predict_proba(X_validation)[:, 1]) for fit in fits]
        best = int(np.argmin(loss))
        fitted[name] = {"penalty": PENALTIES[best], "validation_loss": {f"{penalty:g}": v for penalty, v in zip(PENALTIES, loss)}}
        for split, frame in scored.items():
            p[split, name] = fits[best].predict_proba(inputs(frame, man_count))[:, 1]
    return p, fitted


def fit_map(m):
    """Step 1 for one map. The probabilities are kept in single precision, like those of the published fits."""
    order, frames = load_map(m)
    scored = {split: frames[split] for split in C.SPLIT_MAPS if split in frames}
    arrays, meta = {}, {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
    for column, scale in SCALES.items():
        chosen = order[:max(10, round(scale * len(order)))]
        train = frames["train"][frames["train"].match_id.isin(chosen)]
        with threadpool_limits(limits=1):                   # so that rounding cannot depend on the number of threads
            p, meta[column] = fit_references(train, frames["validation"], scored)
        arrays |= {f"p_{split}__{model}__{column}": v.astype(np.float32) for (split, model), v in p.items()}
    FITS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FITS / f"{m}.npz", meta=json.dumps(meta), **arrays)
    print("fitted", m, flush=True)


# ---------------------------------------------------------------- 2. scores
@cache
def reference_fits(m):
    with np.load(FITS / f"{m}.npz") as z:
        return dict(z)


def losses(split, m, model, column):
    """Losses [states, seeds] of one model. A reference has no seed and therefore one column."""
    if model in PUBLISHED:
        return A.L(split, m, SCALES[column], PUBLISHED[model])
    return S.loss(A.D.y(split, m), reference_fits(m)[f"p_{split}__{model}__{column}"])[:, None]


def difference(split, one, two):
    """A function of the map that gives the losses of `one` minus those of `two`, each a (model, column) pair."""
    return lambda m: np.broadcast_to(losses(split, m, *one) - losses(split, m, *two), (len(A.D.y(split, m)), len(C.SEEDS)))


def measures(split, model, column):
    """Log loss, Brier score and AUC over all states of a period, as the mean over the fits of a model."""
    maps = C.SPLIT_MAPS[split]
    y = np.concatenate([A.D.y(split, m) for m in maps])
    loss = np.concatenate([losses(split, m, model, column) for m in maps])
    p = np.where(y[:, None] == 1, np.exp(-loss), -np.expm1(-loss)).astype(np.float32)          # the probabilities that were scored
    return {"log_loss": loss.mean(), "brier": ((p - y[:, None]) ** 2).mean(), "auc": np.mean([S.auc(y, q) for q in p.T])}


def share(part, whole):
    """The ratio of two positive differences, each given as (point, draws, seed points). The interval (Fieller) holds every
    share r for which the interval of version 1.1 for part - r * whole includes zero. It therefore excludes zero whenever the
    interval of `part` does."""
    def end(r, side):
        return S.combine(*(a - r * b for a, b in zip(part, whole)))[side]
    point = part[0] / whole[0]
    ratios = part[1] / whole[1]
    return {"point": point, "lo": brentq(end, point - 1, point, args=("lo",)), "hi": brentq(end, point, point + 1, args=("hi",)),
            "boot_lo": np.quantile(ratios, .025), "boot_hi": np.quantile(ratios, .975), "seed_points": part[2] / whole[2]}


def score_period(split):
    maps, base = C.SPLIT_MAPS[split], C.assert_baseline(split)
    specs = {column: {model: difference(split, (model, column), ("selected_aggregate", column)) for model in MODELS if model != "selected_aggregate"}
             for column in SCALES}
    specs["change"] = {model: difference(split, (model, "s1"), (model, "s0.2")) for model in MODELS}
    records, estimates = {}, {}
    for column, contrasts in specs.items():
        records[column], draws, seed_points = A.run(split, list(contrasts.items()), maps, return_draws=True)
        for i, model in enumerate(contrasts):
            estimates[column, model] = records[column][model]["point"] / 1e3, draws[:, i], seed_points[i]
    assert all(abs(records[column]["selected_set"][k] - base[column][k]) < 1e-9 for column in SCALES for k in ("point", "lo", "hi"))

    def lead(column, model):
        """The estimate with its sign turned: how much lower the loss of `model` is."""
        return tuple(-x for x in estimates[column, model])

    shares = {f"aggregate_lead_over_{model}": share(lead("s1", "selected_set"), estimates["s1", model]) for model in REFERENCES}
    shares["aggregate_gain_from_20_to_100_percent"] = share(lead("s1", "selected_set"), lead("change", "selected_aggregate"))
    return {"states": sum(len(A.D.y(split, m)) for m in maps), "matches": records["s1"]["selected_set"]["matches"],
            "measures": {model: {column: measures(split, model, column) for column in SCALES} for model in MODELS},
            "minus_selected_aggregate": {model: {column: records[column][model] for column in SCALES} for model in specs["s1"]},
            "change_with_data": records["change"],
            "advantage_as_share_of": shares,
            "loss_by_map": {m: {model: {column: losses(split, m, model, column).mean() for column in SCALES} for model in MODELS} for m in maps}}


def score():
    """Step 2."""
    fitted = {m: json.loads(str(reference_fits(m)["meta"])) for m in C.MAPS}
    software = [{k: f.pop(k) for k in ("numpy", "scikit-learn")} for f in fitted.values()]
    assert all(v == software[0] for v in software), "the maps were fitted with different versions"
    out = {
        "check": "Simple reference models that give a scale for the differences between the published models",
        "status": "Post hoc: added in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md. Descriptive reference "
                  "models. The regressions are simple references and not tuned competitors.",
        "units": "minus_selected_aggregate and change_with_data are log loss x 1e-3, and a positive value means a higher loss than the selected "
                 "aggregate model, or than the same model at 20% of the training matches. measures, loss_by_map, constant and validation_loss "
                 "are not multiplied, and shares are fractions. s0.2 and s1 stand for 20% and 100% of the training matches. Log loss, Brier "
                 "score and AUC are over all states of a period and are the mean over the four fits of a published model. The AUC ranks the "
                 "states of all maps together, so the constant, which differs between maps, does not give exactly 0.5.",
        "intervals": "95%, with the match bootstrap and the four seeds, as in version 1.1. A reference has no seed, so the seed part comes from "
                     "the published model alone. A share in advantage_as_share_of is the lead of the selected set model over the selected "
                     "aggregate model at 100% divided by the quantity in its name. lo and hi enclose every share r for which the interval of "
                     "the lead minus r times that quantity includes zero (Fieller), and boot_lo and boot_hi are the 95% range over match "
                     "resampling alone.",
        "models": {"constant": "share of training states whose round the CT side won, for each map",
                   "win_rate_table": "CT win rate by map, CT players alive, T players alive and bomb planted or not, with one more state in every "
                                     "cell that has the constant as its result",
                   "logistic_regression": "logistic regression on the 34 aggregate features",
                   "logistic_regression_man_count": "logistic regression on the 34 aggregate features and one indicator for every cell of the "
                                                    f"win-rate table with at least {MIN_STATES} training states",
                   "xgboost": "version 1.1 XGBoost (tuned, 34 features)", "mlp": "version 1.1 MLP (tuned, 34 features)",
                   "deepsets": "archived version 1.0 Deep Sets", "settransformer": "archived version 1.0 Set Transformer",
                   "selected_aggregate": "XGBoost or the MLP, whichever has the lower validation loss on the map and training scale. The family "
                                         "can differ between 20% and 100%, so its change with data can include a change of family",
                   "selected_set": "the set family that version 1.0 selected for the map and training scale, which can differ in the same way"},
        "selected_families": {m: {column: {"aggregate": A.D.selected_agg(m, scale), "set": A.D.selected_set(m, scale)}
                                  for column, scale in SCALES.items()} for m in C.MAPS},
        "fits": fitted, "software": software[0]}
    for split in C.SPLIT_MAPS:
        out[split] = score_period(split)
        A._memo.clear()
    print("written", C.write("reference_models", out).name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=["fit", "score"], help="both steps if left out")
    ap.add_argument("--maps", nargs="+", choices=C.MAPS, default=C.MAPS, metavar="map", help="maps of step 1, all seven if left out")
    a = ap.parse_args()
    if a.step != "score":
        for m in a.maps:
            fit_map(m)
    if a.step != "fit":
        score()


if __name__ == "__main__":
    main()
