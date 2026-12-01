"""Seed-level check (as stage6_seed_level.py) for the A3 contrasts with the protocol selection (factor 1 included).
Usage: python analysis/stage6_a3_factor1_seed_level.py results/five_seed/per_image results/additional_experiments/per_image results/p2_stage6 results/p2_stage6/stats
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(__file__), 'stage6_analysis.py')).read()
exec(src[:src.index("W_MODELS = ('g_q'")])
PAIRS = [('g_q_fast', 'g_cl'), ('g_q_fast', 'g_tr'), ('p_q', 'p_cl_fast10'), ('p_q', 'p_tr')]
ROWS = []
for key in ('cbis', 'frozen', 'dmid', 'csaws', 'cddcesm'):
    orig = read(f'{FIVE}/rev5_{key}_per_image*.csv.gz')
    add = pd.concat([x for x in (read(f'{ADD}/stage3_{key}_per_image*.csv.gz'), read(f'{ADD}/stage4_{key}_per_image*.csv.gz')) if x is not None], ignore_index=True)
    new = read(f'{S6}/stage6_{key}_per_image*.csv.gz')
    cols = ['roi_id', 'patient', 'dice', 'model', 'seed', 'fold']
    parts = [orig[orig.schedule == 'train'], add[add.schedule == 'train'], new[~new.model.isin(('g_q', 'g_cl', 'g_tr', 'g_id'))]]
    d = add_cluster(pd.concat([p[[c for c in cols if c in p]] for p in parts], ignore_index=True))
    M, codes = matrix(d)
    for a, b in PAIRS:
        sa, A = M[a]; sb, Bm = M[b]; common = sorted(set(sa) & set(sb))
        A = A[[sa.index(s) for s in common]]; Bm = Bm[[sb.index(s) for s in common]]
        ok = ~(np.isnan(A).any(0) | np.isnan(Bm).any(0)); per = (A[:, ok] - Bm[:, ok]).mean(1)
        n = len(per); m = per.mean(); se = per.std(ddof=1) / np.sqrt(n); tq = stats.t.ppf(0.975, n - 1)
        ROWS.append(dict(set=key, contrast=f'{a} - {b}', seeds=','.join(map(str, common)), per_seed=';'.join(f'{x:.4f}' for x in per),
                         mean=m, t_lo=m - tq * se, t_hi=m + tq * se, n_pos=int((per > 0).sum())))
R = pd.DataFrame(ROWS); R.to_csv(f'{OUT}/stage6_a3_factor1_seed_level.csv', index=False)
print(R.round(4).to_string(index=False))
