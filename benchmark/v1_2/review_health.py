"""What each side's five player health values did to the aggregate models' loss in the November 2026 review, at 20% and 100%.

Post hoc: added in version 1.2 after the holdout results were known, not part of
PROTOCOL_v1.1.md. The fits themselves are older. The review of version 1.0 made them on
28 November 2026, before the protocol was written.

Why. Version 1.1 said that the review had not tried health summaries at the smallest training
scale (Section 5.4). It had: benchmark/v1_1/review_controls/fits.csv holds those fits at both
scales. This script extracts them.

What was added. Ten values per state: the health of each side's five players, sorted from high to
low, zero for a dead player. The 28 released aggregate features already hold each side's total
health and number of players alive, so the new content is how the total is spread over the living
players. The values say nothing about who a player is or where that player stands. They hold the
same health and alive content as the player tokens of the set models without player space, which
keep side, health and the alive flag, because a player is alive exactly when health is above zero
(benchmark/build/rebuild_states.py).

What is compared. Four settings at each scale, each fitted with and without the ten values and
otherwise identical: XGBoost at the version 1.0 settings without and with the six height summaries,
XGBoost tuned by the review (20%) or by version 1.0 (100%) with height, and the MLP at the version
1.0 settings with height. For each setting the script gives the change in test log loss, pooled over
maps by test states and averaged over four seeds, and the change in validation log loss in the same
way. A positive change means that the health values made the model worse.

Overlap with version 1.1. No setting is the tuned model of version 1.1 on every map. On some maps the
fits without the health values are identical to the version 1.1 tuned fits, with the same losses and
stopping iteration for every seed: the tuned XGBoost on Mirage, Anubis and Overpass at 20% and on
Mirage at 100%, and the MLP on Mirage at 20% and on Inferno and Overpass at 100%. On those maps the
health values were tried on a tuned model of version 1.1. The script finds these maps by comparing the
two fits.csv files and lists them in the result file.

Uncertainty. The review kept one mean loss per fit and no predictions in its folder, so an interval
that resamples matches cannot be computed here. The four seed estimates and the seven map estimates
are given instead. For the one setting that the review reported at both scales, its own interval is
copied from results.json. It resamples test matches and leaves out seed variation.

Every change in test loss, pooled and by map, is checked against the unrounded losses in the review's
results.json. That file holds no validation losses, so the changes in validation loss rest on fits.csv
alone.

Run:   python benchmark/v1_2/review_health.py   ->  results/v1_2/review_health.json
Needs: files in the repository only (the review folder, fits.csv and results_test.json in results/v1_1, results/jobs).
Time:  under a minute.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

import common as C

REVIEW = C.P.V11 / "review_controls"
SCALES = {"s0.2": 0.2, "s1": 1.0}
HEALTH_ALONE, HEALTH_WITH_HEIGHT = ("base", "hp"), ("z", "hpz")           # feature sets of the review: without, with
SETTINGS = {
    "xgboost_published": dict(
        family="xgboost", features=HEALTH_ALONE, tag={"s0.2": "", "s1": ""},
        description="XGBoost at the version 1.0 settings, 28 released features"),
    "xgboost_published_height": dict(
        family="xgboost", features=HEALTH_WITH_HEIGHT, tag={"s0.2": "", "s1": ""},
        description="XGBoost at the version 1.0 settings, 28 released features and six height summaries"),
    "xgboost_tuned_height": dict(
        family="xgboost", features=HEALTH_WITH_HEIGHT, tag={"s0.2": "__tuned20", "s1": "__tuned"},
        description="XGBoost tuned on the 28 released features by validation loss, at 20% by the review (depth 3 to 9) and at 100% by "
                    "version 1.0 (depth 5 to 9), with the six height summaries added"),
    "mlp_published_height": dict(
        family="mlp", features=HEALTH_WITH_HEIGHT, tag={"s0.2": "", "s1": ""},
        description="MLP at the version 1.0 settings, 28 released features and six height summaries"),
}
REVIEW_NAMES = {                                                           # the same settings in the review's results.json: without, with
    "xgboost_published": {"s0.2": ("XGB base@20", "XGB +health@20"), "s1": ("XGB base@100", "XGB +health@100")},
    "xgboost_published_height": {"s0.2": ("XGB +height@20", "XGB +both@20"), "s1": ("XGB +height@100", "XGB +both@100")},
    "xgboost_tuned_height": {"s0.2": ("XGB tuned20 +height@20", "XGB tuned20 +both@20"),
                             "s1": ("XGB tuned +height@100", "XGB tuned +both@100")},
    "mlp_published_height": {"s0.2": ("MLP +height@20", "MLP +both@20"), "s1": ("MLP +height@100", "MLP +both@100")},
}
INTERVAL_ROW = ("xgboost_published", "XGB +health - XGB base")               # the health contrast that the review reported at both scales
INTERVAL_TABLES = {"s0.2": "D. Tuning effect on XGBoost at 20%", "s1": "A. What the extra team-level features do to XGBoost at 100%"}
ROUNDING = 1e-3                                                            # losses in the review's fits.csv have six decimals


def state_counts() -> dict:
    """Test and validation states of each map."""
    test = {r["map"]: r["n_test_states"] for r in C.reported("test")["models"]}
    val = {m: json.loads((C.P.ROOT / "results" / "jobs" / f"{m}__s1__seed7__xgboost" / "metrics.json").read_text())["n_validation_states"]
           for m in C.MAPS}
    return {"test": np.array([test[m] for m in C.MAPS]), "validation": np.array([val[m] for m in C.MAPS])}


def losses(fits: pd.DataFrame, scale: str, setting: dict, features: str, column: str) -> np.ndarray:
    """Mean losses of 28 fits, maps x seeds."""
    jobs = [[f"{m}__s{SCALES[scale]:g}__seed{s}__{setting['family']}__{features}{setting['tag'][scale]}" for s in C.SEEDS] for m in C.MAPS]
    return np.array([[fits.at[j, column] for j in row] for row in jobs])


def change(fits: pd.DataFrame, scale: str, setting: dict, column: str, states: np.ndarray) -> dict:
    """Loss with the health values minus loss without them, x 1e-3."""
    without, with_health = (losses(fits, scale, setting, f, column) for f in setting["features"])
    d = (with_health - without) * 1e3
    seeds = states @ d / states.sum()
    maps = d.mean(axis=1)
    return dict(point=seeds.mean(), sd_seed=seeds.std(ddof=1), seed_points=seeds, seeds_raised=(seeds > 0).sum(), seeds=len(seeds),
                by_map=dict(zip(C.MAPS, maps)), maps_raised=(maps > 0).sum(), maps=len(maps),
                loss_without=(states @ without / states.sum()).mean(), loss_with=(states @ with_health / states.sum()).mean(),
                states=states.sum())


def model_settings(fits: pd.DataFrame, scale: str, setting: dict) -> dict:
    """The fitted settings that differ from the version 1.0 defaults, by map. Empty means none."""
    out = {}
    for m in C.MAPS:
        jobs = [f"{m}__s{SCALES[scale]:g}__seed{s}__{setting['family']}__{f}{setting['tag'][scale]}" for s in C.SEEDS for f in setting["features"]]
        values = set(fits.loc[jobs, "settings"])
        assert len(values) == 1, (scale, m, values)
        out[m] = json.loads(values.pop())
    return out if any(out.values()) else {}


def same_as_v11_tuned(fits: pd.DataFrame, v11: pd.DataFrame, scale: str, setting: dict) -> list:
    """Maps on which the four fits without the health values are the version 1.1 tuned fits."""
    out = []
    for m in C.MAPS:
        start = f"{m}__s{SCALES[scale]:g}__"
        review = fits.loc[[f"{start}seed{s}__{setting['family']}__{setting['features'][0]}{setting['tag'][scale]}" for s in C.SEEDS]]
        tuned = v11.loc[[f"{start}{setting['family']}__height__tuned__seed{s}" for s in C.SEEDS]]
        columns = ["validation_log_loss", "test_log_loss"]
        same_losses = (np.abs(review[columns].to_numpy() - tuned[columns].to_numpy()) * 1e3 < ROUNDING).all()
        if same_losses and (review.stopping_iteration.to_numpy() == tuned.iterations.to_numpy()).all():
            out.append(m)
    return out


def check_against_review(changes: dict, review: dict, states: np.ndarray) -> dict:
    """The changes in test loss must agree with the losses that the review computed from the predictions and stored without rounding."""
    mean_loss = review["mean_test_log_loss"]
    worst = 0.0
    for scale, rows in changes.items():
        for name, r in rows.items():
            without, with_health = REVIEW_NAMES[name][scale]
            d = np.array([mean_loss[m][with_health] - mean_loss[m][without] for m in C.MAPS]) * 1e3
            worst = max(worst, abs(r["test"]["point"] - states @ d / states.sum()),
                        *(abs(r["test"]["by_map"][m] - x) for m, x in zip(C.MAPS, d)))
    assert worst < ROUNDING, worst
    return dict(file=(REVIEW / "results.json").relative_to(C.P.ROOT).as_posix(), test_changes_checked=sum(len(rows) for rows in changes.values()),
                largest_difference=worst, tolerance=ROUNDING)


def review_interval(review: dict, scale: str) -> dict:
    """The review's own interval for the health values on XGBoost at the version 1.0 settings."""
    table, = [t for t in review["tables"] if t["title"].startswith(INTERVAL_TABLES[scale])]
    row, = [r for r in table["rows"] if r["contrast"] == INTERVAL_ROW[1]]
    return dict(point=row["point"], lo=row["lo95"], hi=row["hi95"], states=table["n_states"], matches=table["n_matches"])


def main():
    source = REVIEW / "fits.csv"
    fits = pd.read_csv(source, index_col="job", keep_default_na=False)
    v11 = pd.read_csv(C.P.RESULTS / "fits.csv", index_col="job")
    states, review = state_counts(), json.loads((REVIEW / "results.json").read_text())
    changes = {scale: {name: {"test": change(fits, scale, s, "test_log_loss", states["test"]),
                              "validation": change(fits, scale, s, "validation_log_loss", states["validation"]),
                              "model_settings": model_settings(fits, scale, s),
                              "maps_same_as_version_1_1_tuned": same_as_v11_tuned(fits, v11, scale, s)}
                       for name, s in SETTINGS.items()} for scale in SCALES}
    check = check_against_review(changes, review, states["test"])
    for scale in SCALES:
        changes[scale][INTERVAL_ROW[0]]["review_interval"] = review_interval(review, scale)

    summary = {}
    for scale, rows in changes.items():
        summary[scale] = {}
        for split in ("test", "validation"):
            points = [r[split]["point"] for r in rows.values()]
            summary[scale][split] = dict(settings=len(points), raised=sum(p > 0 for p in points), smallest=min(points), largest=max(points),
                                         seed_estimates=sum(r[split]["seeds"] for r in rows.values()),
                                         seed_estimates_raised=sum(r[split]["seeds_raised"] for r in rows.values()))
    f = C.write("review_health", {
        "check": "Change in the aggregate models' loss from adding each side's five sorted player health values, fits of the November 2026 review",
        "status": "Post hoc: extracted in version 1.2 after the holdout results were known, not part of PROTOCOL_v1.1.md. The fits date from "
                  "28 November 2026.",
        "units": "Changes in log loss x 1e-3, with the health values minus without them, so a positive value means a higher loss. loss_with and "
                 "loss_without are plain log loss.",
        "added_features": "Ten values: the health of each side's five players sorted from high to low, zero for a dead player. No player "
                          "identity and no link to a position.",
        "pooling": "Maps weighted by their states, mean of four seeds. Seed estimates pair the two fits that share a seed.",
        "uncertainty": "The review folder holds no predictions, so there is no interval of the version 1.1 kind. review_interval is the review's "
                       "own 95% interval where it reported the contrast. It resamples test matches and leaves out seed variation.",
        "overlap": "maps_same_as_version_1_1_tuned lists the maps on which the four fits without the health values are identical to the version "
                   "1.1 tuned fits (features with height) in validation loss, test loss and stopping iteration.",
        "source": {"file": source.relative_to(C.P.ROOT).as_posix(), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
        "settings": {n: dict(family=s["family"], description=s["description"]) for n, s in SETTINGS.items()},
        "summary": summary,
        "changes": changes,
        "check_against_review": check,
    })
    print("written", f.name)


if __name__ == "__main__":
    main()
