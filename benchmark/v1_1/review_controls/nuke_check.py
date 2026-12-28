"""Control 1: height-aware aggregates on Nuke (XGBoost, published settings)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import Store, report

st = Store(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
m = 'de_nuke'
ids = st.key(m).match_id.to_numpy()
for scale in (1.0, 0.2):
    base, _ = st.new(m, scale, 'xgboost', 'base'); z, _ = st.new(m, scale, 'xgboost', 'z')
    hp, _ = st.new(m, scale, 'xgboost', 'hp'); hpz, _ = st.new(m, scale, 'xgboost', 'hpz')
    ds, _ = st.archived(m, scale, 'deepsets'); tr, _ = st.archived(m, scale, 'settransformer')
    ax, _ = st.archived(m, scale, 'xgboost'); mlp, _ = st.archived(m, scale, 'mlp')
    names = ['XGB(mine, base) - XGB(archived)', 'XGB+height - XGB base', 'XGB+health - XGB base', 'XGB+both - XGB base',
             'Set Transformer - XGB base', 'Set Transformer - XGB+height', 'Set Transformer - XGB+both',
             'Deep Sets - XGB base', 'Deep Sets - XGB+height', 'Deep Sets - XGB+both',
             'Set Transformer - MLP (archived)', 'Deep Sets - MLP (archived)']
    cube = np.stack([base - ax, z - base, hp - base, hpz - base, tr - base, tr - z, tr - hpz, ds - base, ds - z, ds - hpz,
                     tr - mlp, ds - mlp], axis=1)
    report(f'Nuke, {scale:.0%} of training matches (x1e-3 log loss)', names, [(ids, cube)])
    print('  mean test loss:', {k: round(float(v.mean()), 5) for k, v in dict(xgb_base=base, xgb_height=z, xgb_both=hpz, set_transformer=tr, deep_sets=ds, mlp=mlp).items()})
