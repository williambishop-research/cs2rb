"""Where the full-scale gap sits by game situation, on both periods, with missing equipment treated as unknown.

Post hoc: added in version 1.2 after the holdout results were known. It is not part of
PROTOCOL_v1.1.md, no slice was fixed in advance for the holdout, the slices overlap and there is
no correction for multiple comparisons, so the output is descriptive.

Version 1.1 split the selected gap at 100% of the training matches by game situation on the test
period (Table B6). Some rounds have no usable economy record and store the freeze-end equipment of
both sides as zero. Version 1.1 counted those rounds as "within 3k" unless they were pistol rounds.
Here a zero for both sides is a missing value, so the rounds outside the pistol slice move to
"unknown". Pistol rounds stay in the pistol slice, and nothing else in the slices changes.

The breakdown is computed for the test period (seven maps), for the test period on the six holdout
maps, and for the holdout. Each has six pairs. Four compare families: the selected set model against
the selected aggregate model, against the tuned XGBoost and against the tuned MLP, and the tuned MLP
against the tuned XGBoost. The last one shows which patterns separate the neural models from boosted
trees rather than the set models from the aggregate models. The other two pairs show what player space
(the position, view direction and velocity of the individual players) adds: the Set Transformer and
Deep Sets, each with player space minus the same model without it. The models without it keep the
aggregate features that summarise where the players are, so this is not the value of all position
information. On the test period their predictions are those archived with version 1.0, and on the
holdout those of the refits in refit_nospace.py, as in no_space.py.

Each row counts the matches that supply its states (matches_with_states) beside the matches of the
period, all of which the bootstrap resamples (matches), because some slices rest on few matches. The
pre-plant minus post-plant contrasts are computed for the same pairs, and every slice that the
equipment change does not touch is checked against results/v1_1/results_test.json.

Every row and contrast also has the seed-order-free interval of contrasts.py (order_free), which
does not depend on how the seeds of unrelated fits are paired. seed_order_free counts, for every
block and pair, the rows that include zero in one form of the interval and exclude it in the other.
The slices with all ten players alive and with five on each side hold the same states, so the counts
take them twice. The selected pair on the test period is Table B6. The row "within 3k" as version 1.1
printed it is checked too, because its states differ here.

For the two pairs that show what player space adds, both fits are of one family, and order_free takes
their difference seed by seed. contrasts.py explains this rule. For the test period at 100% of the training
matches, its seed_correlation supports the rule for Deep Sets, over the seven maps and over the six holdout
maps, and shows no clear relation for the Set Transformer.
all_fits_independent gives the interval with one variance for every fit instead, as if the seeds of the
two fits were unrelated. all_fits_independent_differs lists the rows where that interval and order_free
disagree about zero, with what the former does. This happens on the test period only, and there every
such row excludes zero seed by seed and includes it with one variance for every fit. Over seven maps
these are four Deep Sets rows, one of them the time slice from 15 to 30 s. On the six holdout maps of the
test period they are six Deep Sets rows and two Set Transformer rows. Each of the three lists holds the
states with all ten players alive twice, as above. Whether these rows exclude zero depends on the rule,
so a statement about player space should not rest on one of them alone.

Run:   python benchmark/v1_2/breakdowns.py   ->  results/v1_2/breakdowns.json
Needs: the version 1.1 fits, the packed set-model predictions, runs/v1_full, the refits in
       runs/v1_2_fits/nospace, and the state tables of both periods (locations in common.py).
Time:  four to ten minutes, under 2 GB of memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C
import contrasts as K
import no_space as N
from common import A, S

XGB, MLP = "xgboost:tuned:height", "mlp:tuned:height"
PAIRS = {"selected": ("set_sel", "agg_sel"), "set-xgboost": ("set_sel", XGB), "set-mlp": ("set_sel", MLP), "mlp-xgboost": (MLP, XGB),
         "settransformer-settransformer_nospace": ("settransformer", "settransformer_nospace"), "deepsets-deepsets_nospace": ("deepsets", "deepsets_nospace")}
ONE_FAMILY = [pair for pair in PAIRS if pair.endswith("_nospace")]      # what player space adds
COLUMNS = ["planted", "ct_alive", "t_alive", "elapsed_s", "is_pistol", "ct_equip", "t_equip"]
PRE, POST = "Bomb phase|pre-plant", "Bomb phase|post-plant"
POST_TWO = "Bomb phase|post-plant, at least two players alive"
ONE_ALIVE = "Total players alive|1"
WITHIN_3K = "Economy (freeze-end equipment)|within 3k"
CONTRASTS = {"pre-plant minus post-plant": (PRE, POST),
             "pre-plant minus post-plant with at least two players alive": (PRE, POST_TWO)}


def state_columns(split: str, m: str) -> pd.DataFrame:
    """The columns that define the slices, in the row order of the predictions."""
    keys = A.D.keys(split, m)[S.KEY]
    states = pd.read_parquet(C.STATE_DIR[split] / f"{m}.parquet", columns=S.KEY + COLUMNS)
    df = keys.merge(states, on=S.KEY, how="left", validate="one_to_one")
    assert (df[S.KEY].to_numpy() == keys.to_numpy()).all() and df.planted.notna().all(), (split, m)
    return df


def zero_equipment(df: pd.DataFrame) -> np.ndarray:
    return ((df.ct_equip == 0) & (df.t_equip == 0)).to_numpy()


def corrected_slices(df: pd.DataFrame) -> dict:
    """The version 1.1 slices, with equipment stored as zero for both sides read as missing."""
    df = df.copy()
    df.loc[zero_equipment(df), ["ct_equip", "t_equip"]] = np.nan
    return A.slices(df)


def losses(split: str, m: str, model: str) -> np.ndarray:
    """Losses [states, seeds] at 100% of the training matches. On the holdout the models without player space are the refits."""
    if split == "holdout" and model.endswith("_nospace"):
        return N.refit_losses(split, m, "nosp", model.removesuffix("_nospace"))
    return A.L(split, m, 1.0, model)


def seed_losses(split: str, masks: dict, pair: tuple, by_family: bool) -> np.ndarray:
    """Contributions to the gap of one slice, one column per seed, as in contrasts.py: one line for every map and model
    family, or for every fit if by_family is false. `masks` gives the states of the slice for each map."""
    lines, n = {}, sum(int(mask.sum()) for mask in masks.values())
    for m, mask in masks.items():
        for sign, model in zip((1, -1), pair):
            key = (m, K.family_of(m, 1.0, model) if by_family else model)
            lines[key] = lines.get(key, 0.0) + sign * losses(split, m, model)[mask].sum(axis=0) / n * 1e3
    return np.array(list(lines.values()))


def breakdown(split: str, maps: list, masks: dict) -> dict:
    specs = [(pair, lambda m, a=a, b=b: losses(split, m, a) - losses(split, m, b)) for pair, (a, b) in PAIRS.items()]
    overall = A.run(split, specs, maps)
    n_all = overall["selected"]["states"]
    est = {}
    for name in masks[maps[0]]:
        def weight(m, name=name):
            return masks[m][name].astype(np.float64)
        est[name] = A.run(split, specs, maps, weights={pair: weight for pair in PAIRS}, return_draws=True)
    supplying = {name: len(np.unique(np.concatenate([A.D.matches(split, m)[masks[m][name]] for m in maps]))) for name in est}
    out = {"overall": overall, "breakdown": {}, "contrasts": {}}
    for i, (pair, models) in enumerate(PAIRS.items()):
        rows = {name: rec[pair] for name, (rec, _, _) in est.items()}
        lines = {name: [seed_losses(split, {m: masks[m][name] for m in maps}, models, by_family) for by_family in (True, False)] for name in est}
        for name, r in rows.items():
            r["matches_with_states"] = supplying[name]
            r["share_of_states"] = r["states"] / n_all
            r["share_of_advantage"] = r["point"] * r["states"] / (overall[pair]["point"] * n_all)
            r["order_free"] = K.order_free_form(*lines[name], r)
        out["breakdown"][pair] = rows
        out["contrasts"][pair] = {
            label: S.combine(rows[x]["point"] / 1e3 - rows[y]["point"] / 1e3, est[x][1][:, i] - est[y][1][:, i], est[x][2][i] - est[y][2][i])
            for label, (x, y) in CONTRASTS.items()}
        for label, (x, y) in CONTRASTS.items():
            r = out["contrasts"][pair][label]
            r["order_free"] = K.order_free_form(*(a - b for a, b in zip(lines[x], lines[y])), r)
    return out


def seed_order_counts(result: dict) -> dict:
    """The rows and contrasts of every block and pair that change their side of zero in the seed-order-free form. For the
    pairs of one family also those that depend on the difference being taken seed by seed (see the docstring)."""
    def counts(pair, rows):
        intervals = {name: r["order_free"] for name, r in rows.items()}
        return K.count_changes(intervals) | ({"all_fits_independent_differs": N.independent_fits_change_side(intervals)} if pair in ONE_FAMILY else {})

    return {block: {pair: {kind: counts(pair, result[block][key][pair]) for kind, key in (("slices", "breakdown"), ("contrasts", "contrasts"))}
                    for pair in PAIRS} for block in ("test", "test_six_holdout_maps", "holdout")}


def check_docstring(counts: dict) -> None:
    """The rows that depend on the seed-by-seed rule must be those that the docstring describes."""
    rows = {(block, pair): counts[block][pair]["slices"]["all_fits_independent_differs"] for block in counts for pair in ONE_FAMILY}
    assert {k: len(v) for k, v in rows.items() if v} == {("test", ONE_FAMILY[1]): 4, ("test_six_holdout_maps", ONE_FAMILY[0]): 2,
                                                        ("test_six_holdout_maps", ONE_FAMILY[1]): 6}
    assert {"Time since freeze end|15-30 s", "Players alive (CT v T)|5v5", "Total players alive|10"} < set(rows["test", ONE_FAMILY[1]])
    assert all(side == "includes zero" for v in rows.values() for side in v.values())
    assert not any(counts[block][pair]["contrasts"]["all_fits_independent_differs"] for block in counts for pair in ONE_FAMILY)


def equipment_counts(columns: dict) -> dict:
    """States without usable freeze-end equipment, by the way the gap is stored."""
    zero = {m: zero_equipment(df) for m, df in columns.items()}
    pistol = {m: df.is_pistol.to_numpy() > 0.5 for m, df in columns.items()}
    absent = {m: (df.ct_equip.isna() | df.t_equip.isna()).to_numpy() for m, df in columns.items()}
    return {"states": sum(len(df) for df in columns.values()),
            "stored_as_zero": sum(int(z.sum()) for z in zero.values()),
            "stored_as_zero_outside_pistol_rounds": sum(int((zero[m] & ~pistol[m]).sum()) for m in columns),
            "no_economy_record": sum(int(a.sum()) for a in absent.values()),
            "no_economy_record_outside_pistol_rounds": sum(int((absent[m] & ~pistol[m]).sum()) for m in columns)}


def one_player_alive(split: str, columns: dict, masks: dict) -> dict:
    """What the states with a single living player are, and the loss of every model family in them."""
    n = sum(int(masks[m][ONE_ALIVE].sum()) for m in columns)
    loss = {fam: sum(float(A.L(split, m, 1.0, model)[masks[m][ONE_ALIVE]].mean(axis=1).sum()) for m in columns) / n
            for fam, model in (("xgboost", XGB), ("mlp", MLP), ("deepsets", "deepsets"), ("settransformer", "settransformer"))}
    lone = pd.concat([df[masks[m][ONE_ALIVE]] for m, df in columns.items()])
    return {"states": n, "ct_player_alive": int((lone.ct_alive == 1).sum()), "after_a_plant": int((lone.planted > 0.5).sum()),
            "win_share_ct": sum(float(A.D.y(split, m)[masks[m][ONE_ALIVE]].sum()) for m in columns) / n, "loss": loss}


def compare_with_v11(result: dict, columns: dict, masks: dict) -> dict:
    """Every slice that keeps its states must keep its version 1.1 record, and so must the contrasts."""
    ref = C.reported("test")
    for s in A.SETS:
        new, v11 = result["overall"][f"{s}-{s}_nospace"], ref["ablation"]["s1"][f"{s}: full minus no-space"]
        assert all(abs(new[f] - v11[f]) < 1e-9 for f in ("point", "lo", "hi")), s
    old = {m: A.slices(df) for m, df in columns.items()}
    names = list(ref["breakdown"])
    changed = [n for n in names if any((old[m][n] != masks[m][n]).any() for m in columns)]
    pairs = [(result["breakdown"]["selected"][n], ref["breakdown"][n]) for n in names if n not in changed]
    pairs += [(result["contrasts"]["selected"][n], ref["breakdown_contrasts"][n]) for n in CONTRASTS]
    largest = max(abs(new[f] - v11[f]) for new, v11 in pairs for f in v11 if f not in ("seed_points", "dof"))
    assert largest < 1e-9, largest
    out = {"slices": len(names), "unchanged_slices": len(names) - len(changed), "contrasts": len(CONTRASTS), "largest_difference": largest,
           "changed_slices": {n: {"states_v1_1": ref["breakdown"][n]["states"], "states": result["breakdown"]["selected"][n]["states"]} for n in changed}}
    # version 1.1 printed one of the changed slices. The other had 116 states and no interval.
    lines = [seed_losses("test", {m: old[m][WITHIN_3K] for m in columns}, PAIRS["selected"], by_family) for by_family in (True, False)]
    out["changed_slices"][WITHIN_3K]["order_free_v1_1"] = K.order_free_form(*lines, ref["breakdown"][WITHIN_3K])
    return out


def main():
    out = {"note": "Post hoc, added in version 1.2 after the holdout results were known. Gaps, contrasts and their intervals are log loss x 1e-3, and a "
                   "negative gap favours the first model of a pair. Fields named loss are log loss without that factor. "
                   "share_of_advantage is the slice's share of the pooled gap of the same pair. matches is the number of matches resampled, "
                   "and matches_with_states the number that supply states to the slice. The last two pairs are one set model with player space minus "
                   "the same model without it, so a negative value means that player space lowers the loss. Without player space, the test-period "
                   "predictions are those of version 1.0 and the holdout predictions are the refits of version 1.2. order_free is the interval with "
                   "one seed variance for every map and model family (contrasts.py). changes_side is true if it includes zero and the interval "
                   "of the row does not, or the reverse, and seed_order_free counts these rows. For the last two pairs order_free takes the "
                   "difference of the two fits seed by seed, and all_fits_independent is the interval with one variance for every fit instead. "
                   "all_fits_independent_differs in seed_order_free lists the rows where the two disagree about zero and says what "
                   "all_fits_independent does. Whether such a row excludes zero depends on taking the difference seed by seed."}
    for split in ("test", "holdout"):
        C.assert_baseline(split)
        maps = C.SPLIT_MAPS[split]
        columns = {m: state_columns(split, m) for m in maps}
        masks = {m: corrected_slices(df) for m, df in columns.items()}
        out[split] = breakdown(split, maps, masks)
        out[split]["missing_equipment"] = equipment_counts(columns)
        out[split]["one_player_alive"] = one_player_alive(split, columns, masks)
        if split == "test":
            out["test_six_holdout_maps"] = breakdown(split, C.HOLDOUT_MAPS, masks)
            out["check_against_v1_1"] = compare_with_v11(out[split], columns, masks)
        A._memo.clear()
    out["seed_order_free"] = seed_order_counts(out)
    check_docstring(out["seed_order_free"])
    print("written", C.write("breakdowns", out))


if __name__ == "__main__":
    main()
