"""CS2RB v1.1 analysis: every number in the revised paper comes from this script.

Usage
  python analyse_v11.py test     -> results_test.json     (all test-period results)
  python analyse_v11.py holdout  -> results_holdout.json  (confirmatory holdout results, run last)

Conventions: differences are test log loss x 1e-3; a gap is set model minus aggregate model
(negative favours the set model); a change is the gap at 100% minus the gap at 20%.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import score_v11 as S  # noqa: E402
from score_v11 import HOLDOUT_MAPS, MAPS, SEEDS, loss  # noqa: E402

import paths as P  # noqa: E402

OUT, RUNS, CACHE, REPO, STATES = P.FITS, P.RUNS, P.CACHE, P.ROOT, P.STATES
SCALES = [0.2, 0.5, 1.0]
SETS = ["deepsets", "settransformer"]
AGGS = ["xgboost", "mlp"]

D = S.Data(OUT, RUNS, CACHE, REPO)
_memo = {}


def L(split, m, scale, model):
    """Loss matrix [states, seeds] for a named model."""
    k = (split, m, scale, model)
    if k not in _memo:
        if model in SETS:
            v = D.setm(split, m, scale, model)
        elif model.endswith("_nospace"):
            v = D.setm(split, m, scale, model[:-8], nospace=True)
        elif model == "set_sel":
            v = L(split, m, scale, D.selected_set(m, scale))
        elif model == "agg_sel":                      # v1.1 selected aggregate: tuned, height features
            v = L(split, m, scale, D.selected_agg(m, scale) + ":tuned:height")
        elif model == "agg_v10":                      # v1.0 selected aggregate family, refitted here
            v = L(split, m, scale, D.v10_aggregate(m, scale) + ":published:base")
        elif model == "agg_v10_height":               # same family, published settings, plus height
            v = L(split, m, scale, D.v10_aggregate(m, scale) + ":published:height")
        else:
            fam, what, feats = model.split(":")
            v = D.agg(split, m, scale, fam, what, feats)[0]
        _memo[k] = v
    return _memo[k]


def gap(split, m, scale, a, b):
    return L(split, m, scale, a) - L(split, m, scale, b)


def run(split, specs, maps, weights=None, return_draws=False):
    """specs: list of (name, fn(m) -> matrix[states, seeds])."""
    parts = [(D.matches(split, m), np.stack([fn(m) for _, fn in specs], axis=1)) for m in maps]
    w = None if weights is None else [np.column_stack([weights[n](m) for n, _ in specs]) for m in maps]
    return S.estimate(parts, [n for n, _ in specs], weights=w, return_draws=return_draws)


def gaps_and_change(split, a, b, maps):
    specs = [(f"s{sc:g}", (lambda m, sc=sc: gap(split, m, sc, a, b))) for sc in SCALES]
    specs.append(("change", lambda m: gap(split, m, 1.0, a, b) - gap(split, m, 0.2, a, b)))
    return run(split, specs, maps)


def test_state_columns(m):
    cols = ["planted", "ct_alive", "t_alive", "elapsed_s", "is_pistol", "ct_equip", "t_equip"]
    df = pd.read_parquet(STATES / f"{m}.parquet", columns=S.KEY + cols)
    k = D.keys("test", m)[S.KEY]
    out = k.merge(df, on=S.KEY, how="left", validate="one_to_one")
    assert (out[S.KEY].to_numpy() == k.to_numpy()).all()
    return out


def slices(df):
    ct, t = df.ct_alive.to_numpy(), df.t_alive.to_numpy()
    tot, diff = ct + t, ct - t
    el = df.elapsed_s.to_numpy()
    pistol = df.is_pistol.to_numpy() > 0.5
    eq = (df.t_equip - df.ct_equip).to_numpy()
    unknown = np.isnan(eq) & ~pistol
    planted = df.planted.to_numpy() > 0.5
    return {
        "Bomb phase|pre-plant": ~planted, "Bomb phase|post-plant": planted,
        "Bomb phase|post-plant, at least two players alive": planted & (tot >= 2),
        "Players alive (CT v T)|5v5": (ct == 5) & (t == 5),
        "Players alive (CT v T)|even, below five": (diff == 0) & (ct < 5),
        "Players alive (CT v T)|CT +1": diff == 1, "Players alive (CT v T)|CT +2 or more": diff >= 2,
        "Players alive (CT v T)|T +1": diff == -1, "Players alive (CT v T)|T +2 or more": diff <= -2,
        "Total players alive|10": tot == 10, "Total players alive|8-9": (tot >= 8) & (tot <= 9),
        "Total players alive|6-7": (tot >= 6) & (tot <= 7), "Total players alive|4-5": (tot >= 4) & (tot <= 5),
        "Total players alive|2-3": (tot >= 2) & (tot <= 3), "Total players alive|1": tot == 1,
        "Time since freeze end|0-15 s": el < 15, "Time since freeze end|15-30 s": (el >= 15) & (el < 30),
        "Time since freeze end|30-45 s": (el >= 30) & (el < 45), "Time since freeze end|45-60 s": (el >= 45) & (el < 60),
        "Time since freeze end|60-90 s": (el >= 60) & (el < 90), "Time since freeze end|90+ s": el >= 90,
        "Economy (freeze-end equipment)|pistol round": pistol,
        "Economy (freeze-end equipment)|T richer by 10k+": ~pistol & (eq >= 10000),
        "Economy (freeze-end equipment)|T richer by 3-10k": ~pistol & (eq >= 3000) & (eq < 10000),
        "Economy (freeze-end equipment)|within 3k": ~pistol & (eq > -3000) & (eq < 3000),
        "Economy (freeze-end equipment)|CT richer by 3-10k": ~pistol & (eq <= -3000) & (eq > -10000),
        "Economy (freeze-end equipment)|CT richer by 10k+": ~pistol & (eq <= -10000),
        "Economy (freeze-end equipment)|unknown": unknown,
    }


def ensemble_families(split, maps):
    """Four-seed ensembles of every family at full scale, and two eight-member mixtures.
    Intervals are match-bootstrap only: an ensemble is a single object, so there is no seed component."""
    def agg_p(m, fam):
        return [S.load_fit(OUT, f"{m}__s1__{fam}__height__tuned__seed{sd}.npz")["p_test" if split == "test" else "p_holdout"].astype(np.float64) for sd in SEEDS]

    def set_p(m, fam):
        if split == "holdout":
            z = D._cache(f"holdout_{m}.npz", split, m)
            return [z[f"{m}__s1__seed{sd}__{fam}"].astype(np.float64) for sd in SEEDS]
        ref_keys = D.keys("test", m)[S.KEY].to_numpy()
        out_p = []
        for sd in SEEDS:
            f = pd.read_parquet(RUNS / "v1_full" / "jobs" / f"{m}__s1__seed{sd}__{fam}" / "test_predictions.parquet")
            if not (f[S.KEY].to_numpy() == ref_keys).all():
                raise ValueError(f"row order differs: {m}__s1__seed{sd}__{fam}")
            out_p.append(f.probability.to_numpy())
        return out_p

    order = ["xgboost", "mlp", "xgboost+mlp", "deepsets", "settransformer", "deepsets+settransformer"]
    diffs = [("settransformer", "xgboost"), ("settransformer", "mlp"), ("settransformer", "xgboost+mlp"),
             ("deepsets", "xgboost"), ("deepsets", "mlp"), ("deepsets", "xgboost+mlp"),
             ("deepsets+settransformer", "xgboost+mlp"), ("mlp", "xgboost")]
    total, n, parts, by_map = {k: 0.0 for k in order}, 0, [], {}
    for m in maps:
        y = D.y(split, m)
        px, pm, pds, pst = agg_p(m, "xgboost"), agg_p(m, "mlp"), set_p(m, "deepsets"), set_p(m, "settransformer")
        P = {"xgboost": np.mean(px, 0), "mlp": np.mean(pm, 0), "xgboost+mlp": np.mean(px + pm, 0),
             "deepsets": np.mean(pds, 0), "settransformer": np.mean(pst, 0), "deepsets+settransformer": np.mean(pds + pst, 0)}
        Ls = {k: loss(y, v) for k, v in P.items()}
        by_map[m] = {k: float(v.mean()) for k, v in Ls.items()}
        for k in order:
            total[k] += float(Ls[k].sum())
        n += len(y)
        parts.append((D.matches(split, m), np.stack([Ls[a] - Ls[b] for a, b in diffs], axis=1)[:, :, None]))
    return {"losses": {k: total[k] / n for k in order}, "by_map": by_map,
            "differences": S.estimate(parts, [f"{a} minus {b}" for a, b in diffs])}


def analyse_test():
    R = {}
    # ---------------------------------------------------------------- models and settings
    models = []
    for m in MAPS:
        for sc in SCALES:
            row = {"map": m, "scale": sc, "selected_set": D.selected_set(m, sc), "selected_aggregate": D.selected_agg(m, sc),
                   "v10_selected_aggregate": D.v10_aggregate(m, sc)}
            for fam in AGGS:
                mat, val, cfg = D.agg("test", m, sc, fam, "tuned", "height")
                row[fam] = {"test": float(mat.mean()), "seed_sd": float(mat.mean(axis=0).std(ddof=1)), "val": val, "cfg": cfg}
                for what, feats, key in (("published", "height", "published_height"), ("published", "base", "published_base")):
                    mat2, val2, _ = D.agg("test", m, sc, fam, what, feats)
                    row[f"{fam}_{key}"] = {"test": float(mat2.mean()), "seed_sd": float(mat2.mean(axis=0).std(ddof=1)), "val": val2}
            for fam in SETS:
                mat = L("test", m, sc, fam)
                row[fam] = {"test": float(mat.mean()), "seed_sd": float(mat.mean(axis=0).std(ddof=1))}
            row["n_test_states"] = int(len(D.y("test", m)))
            models.append(row)
    R["models"] = models

    # ---------------------------------------------------------------- headline gaps and scaling
    R["selected"] = gaps_and_change("test", "set_sel", "agg_sel", MAPS)
    R["selected_no_nuke"] = gaps_and_change("test", "set_sel", "agg_sel", [m for m in MAPS if m != "de_nuke"])
    R["selected_six_holdout_maps"] = gaps_and_change("test", "set_sel", "agg_sel", HOLDOUT_MAPS)
    R["v10_refit_selected"] = gaps_and_change("test", "set_sel", "agg_v10", MAPS)
    R["v10_height_selected"] = gaps_and_change("test", "set_sel", "agg_v10_height", MAPS)
    R["fixed"] = {f"{s}-{a}": gaps_and_change("test", s, f"{a}:tuned:height", MAPS) for s in SETS for a in AGGS}
    R["fixed_v10_refit"] = {f"{s}-{a}": gaps_and_change("test", s, f"{a}:published:base", MAPS) for s in SETS for a in AGGS}
    R["per_map_selected"] = {m: gaps_and_change("test", "set_sel", "agg_sel", [m]) for m in MAPS}
    R["per_map_v10_refit"] = {m: gaps_and_change("test", "set_sel", "agg_v10", [m]) for m in MAPS}
    R["per_map_fixed"] = {m: {f"{s}-{a}": gaps_and_change("test", s, f"{a}:tuned:height", [m]) for s in SETS for a in AGGS} for m in MAPS}

    # ---------------------------------------------------------------- what the two fixes did to the aggregate models
    dec = {}
    for sc in SCALES:
        specs = []
        for fam in AGGS:
            specs += [(f"{fam}: height", lambda m, fam=fam: gap("test", m, sc, f"{fam}:published:height", f"{fam}:published:base")),
                      (f"{fam}: tuning", lambda m, fam=fam: gap("test", m, sc, f"{fam}:tuned:height", f"{fam}:published:height")),
                      (f"{fam}: both", lambda m, fam=fam: gap("test", m, sc, f"{fam}:tuned:height", f"{fam}:published:base"))]
        specs += [("selected aggregate: v1.1 minus v1.0", lambda m: gap("test", m, sc, "agg_sel", "agg_v10")),
                  ("xgboost tuned minus mlp tuned", lambda m: gap("test", m, sc, "xgboost:tuned:height", "mlp:tuned:height"))]
        dec[f"s{sc:g}"] = run("test", specs, MAPS)
    R["aggregate_changes"] = dec
    R["height_effect_by_map"] = {m: run("test", [(f"{fam}", lambda mm, fam=fam: gap("test", mm, 1.0, f"{fam}:published:height", f"{fam}:published:base")) for fam in AGGS], [m]) for m in MAPS}
    R["nuke_steps"] = run("test", [("v1.0 selected aggregate", lambda m: gap("test", m, 1.0, "set_sel", "agg_v10")),
                                   ("same family plus height", lambda m: gap("test", m, 1.0, "set_sel", "agg_v10_height")),
                                   ("v1.1 selected aggregate", lambda m: gap("test", m, 1.0, "set_sel", "agg_sel"))], ["de_nuke"])

    # ---------------------------------------------------------------- player space at a fixed architecture
    abl = {}
    for sc in (0.2, 1.0):
        specs = []
        for s in SETS:
            specs += [(f"{s}: full minus no-space", lambda m, s=s: gap("test", m, sc, s, f"{s}_nospace")),
                      (f"{s} no-space minus selected aggregate", lambda m, s=s: gap("test", m, sc, f"{s}_nospace", "agg_sel")),
                      (f"{s} no-space minus xgboost", lambda m, s=s: gap("test", m, sc, f"{s}_nospace", "xgboost:tuned:height")),
                      (f"{s} no-space minus mlp", lambda m, s=s: gap("test", m, sc, f"{s}_nospace", "mlp:tuned:height")),
                      (f"{s} no-space minus v1.0 mlp", lambda m, s=s: gap("test", m, sc, f"{s}_nospace", "mlp:published:base"))]
        abl[f"s{sc:g}"] = run("test", specs, MAPS)
    R["ablation"] = abl
    R["ablation_by_map"] = {m: run("test", [(f"{s}: full minus no-space", lambda mm, s=s: gap("test", mm, 1.0, s, f"{s}_nospace")) for s in SETS], [m]) for m in MAPS}

    # ---------------------------------------------------------------- game situations (full scale, selected pair)
    cols = {m: test_state_columns(m) for m in MAPS}
    masks = {m: slices(cols[m]) for m in MAPS}
    names = list(masks[MAPS[0]])
    specs = [(n, lambda m: gap("test", m, 1.0, "set_sel", "agg_sel")) for n in names]
    w = {n: (lambda m, n=n: masks[m][n].astype(np.float64)) for n in names}
    rows, draws, seed_pts = run("test", specs, MAPS, weights=w, return_draws=True)
    total = R["selected"]["s1"]["point"]
    n_all = sum(len(D.y("test", m)) for m in MAPS)
    for n in names:
        rows[n]["share_of_states"] = rows[n]["states"] / n_all
        rows[n]["share_of_advantage"] = rows[n]["point"] * rows[n]["states"] / (total * n_all)
    R["breakdown"] = rows
    i_pre, i_post, i_post2 = names.index("Bomb phase|pre-plant"), names.index("Bomb phase|post-plant"), names.index("Bomb phase|post-plant, at least two players alive")
    R["breakdown_contrasts"] = {
        "pre-plant minus post-plant": S.combine(rows[names[i_pre]]["point"] / 1e3 - rows[names[i_post]]["point"] / 1e3,
                                                draws[:, i_pre] - draws[:, i_post], seed_pts[i_pre] - seed_pts[i_post]),
        "pre-plant minus post-plant with at least two players alive": S.combine(
            rows[names[i_pre]]["point"] / 1e3 - rows[names[i_post2]]["point"] / 1e3,
            draws[:, i_pre] - draws[:, i_post2], seed_pts[i_pre] - seed_pts[i_post2]),
    }

    # ---------------------------------------------------------------- sensitivity: round weighting, last 10 s removed
    def round_weight(m):
        k = D.keys("test", m)
        n = k.groupby(["demo_id", "round_num"]).tick.transform("size").to_numpy()
        return 1.0 / n

    def keep_before_last10(m):
        c = cols[m]
        last = c.groupby(["demo_id", "round_num"]).elapsed_s.transform("max").to_numpy()
        return (c.elapsed_s.to_numpy() <= last - 10).astype(np.float64)

    sens = {}
    for label, wf in (("round_weighted", round_weight), ("last_10s_removed", keep_before_last10)):
        specs = [("s0.2", lambda m: gap("test", m, 0.2, "set_sel", "agg_sel")), ("s1", lambda m: gap("test", m, 1.0, "set_sel", "agg_sel")),
                 ("change", lambda m: gap("test", m, 1.0, "set_sel", "agg_sel") - gap("test", m, 0.2, "set_sel", "agg_sel"))]
        sens[label] = run("test", specs, MAPS, weights={n: wf for n, _ in specs})
    sens["last_10s_removed_share"] = float(1 - sum(keep_before_last10(m).sum() for m in MAPS) / n_all)
    R["sensitivity"] = sens

    # ---------------------------------------------------------------- four-seed ensembles and practical size (full scale)
    ens, pooled = [], {"y": [], "ps": [], "pa": [], "ids": []}
    for m in MAPS:
        y = D.y("test", m)
        fa = D.selected_agg(m, 1.0)
        pa = np.mean([S.load_fit(OUT, f"{m}__s1__{fa}__height__tuned__seed{s}.npz")["p_test"] for s in SEEDS], axis=0).astype(np.float64)
        fs = D.selected_set(m, 1.0)
        ref_keys = D.keys("test", m)[S.KEY].to_numpy()
        ps_list = []
        for s in SEEDS:
            f = pd.read_parquet(RUNS / "v1_full" / "jobs" / f"{m}__s1__seed{s}__{fs}" / "test_predictions.parquet")
            if not (f[S.KEY].to_numpy() == ref_keys).all():
                raise ValueError(f"row order differs: {m}__s1__seed{s}__{fs}")
            ps_list.append(f.probability.to_numpy())
        ps = np.mean(ps_list, axis=0)
        for role, fam, p, ind in (("aggregate", fa, pa, L("test", m, 1.0, "agg_sel")), ("set", fs, ps, L("test", m, 1.0, "set_sel"))):
            ens.append({"map": m, "role": role, "family": fam, "ensemble_ll": float(loss(y, p).mean()), "individual_ll": float(ind.mean()),
                        "brier": float(np.mean((p - y) ** 2)), "ece": S.ece(y, p), "auc": S.auc(y, p),
                        "accuracy": float(np.mean((p > 0.5) == (y > 0.5)))})
        for k, v in (("y", y), ("ps", ps), ("pa", pa), ("ids", D.matches("test", m))):
            pooled[k].append(v)
    R["ensembles"] = ens
    y, ps, pa, ids = (np.concatenate(pooled[k]) for k in ("y", "ps", "pa", "ids"))
    dis = {}
    for thr in (0.05, 0.10, 0.20):
        mk = (np.abs(ps - pa) >= thr).astype(np.float64)
        closer = (np.abs(ps - y) < np.abs(pa - y)).astype(np.float64)
        cube = np.stack([loss(y, ps) - loss(y, pa), closer], axis=1)[:, :, None]
        r = S.estimate([(ids, cube)], ["ll_difference", "set_closer"], weights=[np.column_stack([mk, mk])], scale=1.0)
        dis[f"{thr:.2f}"] = {"states": int(mk.sum()), "share": float(mk.mean()), "set_ll": float(loss(y, ps)[mk > 0].mean()),
                             "aggregate_ll": float(loss(y, pa)[mk > 0].mean()), "ll_difference": r["ll_difference"], "set_closer": r["set_closer"]}
    R["disagreement"] = dis
    R["pooled_ensemble"] = {"auc_set": S.auc(y, ps), "auc_aggregate": S.auc(y, pa), "ll_set": float(loss(y, ps).mean()), "ll_aggregate": float(loss(y, pa).mean()),
                            "accuracy_set": float(np.mean((ps > .5) == (y > .5))), "accuracy_aggregate": float(np.mean((pa > .5) == (y > .5))),
                            "mean_abs_difference": float(np.mean(np.abs(ps - pa))), "n_states": int(len(y)),
                            "mean_individual_ll_set": float(np.concatenate([L("test", m, 1.0, "set_sel").mean(axis=1) for m in MAPS]).mean()),
                            "mean_individual_ll_aggregate": float(np.concatenate([L("test", m, 1.0, "agg_sel").mean(axis=1) for m in MAPS]).mean())}
    sel_cube = (loss(y, ps) - loss(y, pa))[:, None, None]
    R["pooled_ensemble"]["ll_difference"] = S.estimate([(ids, sel_cube)], ["d"])["d"]
    R["ensemble_families"] = ensemble_families("test", MAPS)
    R["ablation_no_nuke"] = run("test", [(f"{s}: full minus no-space", lambda m, s=s: gap("test", m, 1.0, s, f"{s}_nospace")) for s in SETS],
                                [m for m in MAPS if m != "de_nuke"])
    R["counts"] = {"test_states": int(n_all), "test_matches": int(len(np.unique(ids)))}
    return R


def analyse_holdout():
    R = {}
    H = HOLDOUT_MAPS
    R["C1_C2_selected"] = gaps_and_change("holdout", "set_sel", "agg_sel", H)
    R["fixed"] = {f"{s}-{a}": gaps_and_change("holdout", s, f"{a}:tuned:height", H) for s in SETS for a in AGGS}
    R["v10_refit_selected"] = gaps_and_change("holdout", "set_sel", "agg_v10", H)
    R["per_map_selected"] = {m: gaps_and_change("holdout", "set_sel", "agg_sel", [m]) for m in H}
    R["C3_nuke_height"] = run("holdout", [("xgboost published: height minus base", lambda m: gap("holdout", m, 1.0, "xgboost:published:height", "xgboost:published:base")),
                                          ("mlp published: height minus base", lambda m: gap("holdout", m, 1.0, "mlp:published:height", "mlp:published:base")),
                                          ("selected set minus v1.0 aggregate", lambda m: gap("holdout", m, 1.0, "set_sel", "agg_v10")),
                                          ("selected set minus v1.1 aggregate", lambda m: gap("holdout", m, 1.0, "set_sel", "agg_sel"))], ["de_nuke"])
    R["C4_tuning_at_20"] = run("holdout", [("xgboost: tuned minus published, height features", lambda m: gap("holdout", m, 0.2, "xgboost:tuned:height", "xgboost:published:height")),
                                           ("mlp: tuned minus published, height features", lambda m: gap("holdout", m, 0.2, "mlp:tuned:height", "mlp:published:height"))], H)
    R["aggregate_changes"] = {f"s{sc:g}": run("holdout", [(f"{fam}: both", lambda m, fam=fam: gap("holdout", m, sc, f"{fam}:tuned:height", f"{fam}:published:base")) for fam in AGGS]
                                                  + [("selected aggregate: v1.1 minus v1.0", lambda m: gap("holdout", m, sc, "agg_sel", "agg_v10"))], H) for sc in SCALES}
    abl = {}
    R["models"] = [{"map": m, "scale": sc, **{k: float(L("holdout", m, sc, v).mean()) for k, v in
                                               (("xgboost", "xgboost:tuned:height"), ("mlp", "mlp:tuned:height"), ("deepsets", "deepsets"), ("settransformer", "settransformer"),
                                                ("xgboost_published_base", "xgboost:published:base"), ("mlp_published_base", "mlp:published:base"))}}
                   for m in H for sc in SCALES]
    R["ensemble_families"] = ensemble_families("holdout", H)
    R["counts"] = {"holdout_states": int(sum(len(D.y("holdout", m)) for m in H)),
                   "holdout_matches": int(len(np.unique(np.concatenate([D.matches("holdout", m) for m in H]))))}
    return R


if __name__ == "__main__":
    which = sys.argv[1]
    res = analyse_test() if which == "test" else analyse_holdout()
    P.RESULTS.mkdir(parents=True, exist_ok=True)
    (P.RESULTS / f"results_{which}.json").write_text(json.dumps(res, indent=1))
    print("written", which)
