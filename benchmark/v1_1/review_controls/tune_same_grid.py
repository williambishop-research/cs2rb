"""Control 3, symmetric version: at 20%, restrict the search to the paper's own grid
(max_depth 5/7/9 x learning_rate 0.03/0.1 x min_child_weight 1/10), reusing the
search log written by tune.py, and refit the chosen settings with four seeds."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import fit as F

states, meta, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for m in sys.argv[4:]:
    log = json.loads((out / f"search_{m}__s0.2__tuned20.json").read_text())
    best = min([r for r in log if r["cfg"]["max_depth"] >= 5], key=lambda r: r["val_ll"])
    df, parts = F.load_map(states, meta, m)
    order = np.random.default_rng(F.SUBSET_SEED).permutation(parts[0])
    chosen = order[:min(len(order), max(10, int(round(0.2 * len(order)))))]
    tr = df.loc[df.match_id.isin(chosen)]
    va, te = [df.loc[df.match_id.isin(p)] for p in parts[1:]]
    Xtr, ytr, st = F.prep_xy(tr, F.VARIANTS["base"]); Xva, yva, _ = F.prep_xy(va, F.VARIANTS["base"], st); Xte, yte, _ = F.prep_xy(te, F.VARIANTS["base"], st)
    for seed in (7, 123, 2024, 31337):
        job = f"{m}__s0.2__seed{seed}__xgboost__base__tuned20same"
        t0 = time.monotonic()
        pv, pt, it = F.fit_xgb(best["cfg"], seed, 2, Xtr, ytr, Xva, yva, Xte)
        rec = dict(job=job, map=m, scale=0.2, seed=seed, model="xgboost", variant="base", cfg=best["cfg"], val_ll=F.log_loss(yva, pv),
                   test_ll=F.log_loss(yte, pt), iterations=it, n_train_states=int(len(tr)), n_train_matches=int(len(chosen)), seconds=round(time.monotonic() - t0, 1))
        np.savez_compressed(out / f"{job}.npz", p_test=np.asarray(pt, dtype=np.float64), meta=json.dumps(rec))
    print(json.dumps({"map": m, "chosen_in_paper_grid": best["cfg"], "val_ll": best["val_ll"]}), flush=True)
