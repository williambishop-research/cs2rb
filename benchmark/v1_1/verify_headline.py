"""Independent recomputation of the two headline numbers (selected gap at 100% on the test period and on the holdout)
straight from the prediction files, sharing no code with score_v11.py or analyse_v11.py. Expected: -0.98 and -0.61."""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import paths as P
OUT, RUNS, CACHE, HSTATES, REPO = P.FITS, P.RUNS / 'v1_full' / 'jobs', P.CACHE, P.HOLDOUT_STATES, P.ROOT


def fit(name):
    """Own reader, so that this check shares no code with score_v11.py."""
    f = OUT / name
    if f.exists():
        return np.load(f)
    with zipfile.ZipFile(OUT / ("__".join(name.split("__")[:3]) + ".zip")) as z:
        return np.load(io.BytesIO(z.read(name)))
MAPS = ["de_dust2","de_mirage","de_inferno","de_ancient","de_nuke","de_anubis","de_overpass"]; SEEDS = [7,123,2024,31337]
sel = json.loads((REPO/'results/evaluation/selection.json').read_text())['choices']
def ll(y, p):
    p = np.clip(p.astype(np.float64), 1e-6, 1-1e-6); return -(y*np.log(p) + (1-y)*np.log(1-p))
def agg_meta(m, sc, fam, seed): return json.loads(str(fit(f"{m}__s{sc}__{fam}__height__tuned__seed{seed}.npz")['meta']))
def pick_agg(m, sc):
    v = {f: np.mean([agg_meta(m, sc, f, s)['val_ll'] for s in SEEDS]) for f in ('xgboost','mlp')}
    return min(v, key=v.get)
res = {}
for split in ('test', 'holdout'):
    tot = {}; n = 0; rows = []
    for m in MAPS:
        if split == 'holdout' and m == 'de_overpass': continue
        if split == 'test':
            # labels and keys straight from the state table and the archived prediction file
            ref = pd.read_parquet(RUNS/f"{m}__s1__seed7__deepsets/test_predictions.parquet")
            ycol = [c for c in ref.columns if 'label' in c][0]
            y = ref[ycol].to_numpy(np.float64); mid = ref['match_id'].to_numpy()
        else:
            z = np.load(CACHE/f"holdout_{m}.npz"); keys = z['keys']
            st = pd.read_parquet(HSTATES/f"{m}.parquet", columns=['demo_id','match_id','round_num','tick','label_ct'])
            kk = pd.DataFrame(keys, columns=['demo_id','match_id','round_num','tick']).merge(st, on=['demo_id','match_id','round_num','tick'], how='left')
            y = kk.label_ct.to_numpy(np.float64); mid = keys[:,1]
        fs = sel[f"{m}__s1"]['tokens']; fa = pick_agg(m, '1')
        d = np.zeros(len(y)); per_seed = []
        for s in SEEDS:
            if split == 'test':
                ps = pd.read_parquet(RUNS/f"{m}__s1__seed{s}__{fs}/test_predictions.parquet").probability.to_numpy()
                pa = fit(f"{m}__s1__{fa}__height__tuned__seed{s}.npz")['p_test']
            else:
                ps = z[f"{m}__s1__seed{s}__{fs}"]; pa = fit(f"{m}__s1__{fa}__height__tuned__seed{s}.npz")['p_holdout']
            ds = ll(y, ps) - ll(y, pa); d += ds/4; per_seed.append(ds.sum())
        rows.append(pd.DataFrame({'match': mid, 'd': d})); n += len(y)
        print(split, m, fs, fa, f"gap {d.mean()*1e3:+.2f}", 'n', len(y))
    df = pd.concat(rows)
    point = df.d.mean()*1e3
    g = df.groupby('match').d.agg(['sum','size']).to_numpy()
    rng = np.random.default_rng(123); bs = []
    for _ in range(4000):
        ix = rng.integers(len(g), size=len(g)); bs.append(g[ix,0].sum()/g[ix,1].sum()*1e3)
    print(split, 'POOLED selected gap at 100%:', f"{point:+.3f}", 'bootstrap 95%', np.round(np.quantile(bs, [.025,.975]), 2), 'matches', len(g), 'states', n)
