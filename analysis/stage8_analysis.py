"""Stage 8 (protocol: protocols/PROTOCOL_stage8_prespecified.txt, section C). Seeds 5-9 throughout; the A5 runs of stage 7
are the comparators. Crossed bootstrap over seeds and patients, B = 10,000, random numbers from [81, crc32(test set)];
p values by inverting the percentile interval (stage6_analysis.boot). Holm within each family and test set.
Verdicts: difference if the Holm-adjusted p < 0.05; equivalent if the 95% interval lies within +-0.02; else inconclusive.
Also: the difference detectable with 80% power (2.8 bootstrap standard errors) for the A5 and stage-8 contrasts.

Usage: python analysis/stage8_analysis.py results/five_seed/per_image results/additional_experiments/per_image \
       results/p2_stage6 results/p2_stage7 results/p2_stage8 results/p2_stage8/stats
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

FIVE, ADD, S6, S7, S8, OUT = sys.argv[1:7]
_OUT8 = OUT
sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(__file__), 'stage6_analysis.py')).read()
src = src[:src.index("W_MODELS = ('g_q'")]
exec(src)                                    # holm, matrix, boot, family, read, add_cluster, B, EQ
OUT = _OUT8          # the stage-6 source redefines OUT; restore the stage-8 output folder
os.makedirs(OUT, exist_ok=True)


def verdict8(r):
    if r['p_holm'] < 0.05:
        return 'difference within the margin' if (r['ci_lo'] > -EQ and r['ci_hi'] < EQ) else 'difference'
    return 'equivalent' if (r['ci_lo'] > -EQ and r['ci_hi'] < EQ) else 'inconclusive'


FAM = {'Q0': [('g_q_fast', 'g_q0_fast'), ('p_q', 'p_q0'), ('g_q0_fast', 'g_tr'), ('p_q0', 'p_tr')],
       'PC': [('g_mlp', 'g_cl'), ('g_clfrz', 'g_cl')],
       'RES': [('g_q_fast_res', 'g_cl_res'), ('g_q_fast_res', 'g_tr_res')],
       'RES descriptive': [('g_cl_res', 'g_cl'), ('g_q_fast_res', 'g_q_fast')],
       'A5 (detectability)': [('g_q_fast', 'g_cl'), ('g_q_fast', 'g_tr'), ('p_q', 'p_cl_fast10'), ('p_q', 'p_tr')]}
cols = ['roi_id', 'patient', 'dice', 'model', 'seed', 'fold']
ROWS, LEV = [], []
for key in ('cbis', 'frozen', 'dmid', 'csaws', 'cddcesm'):
    rng = np.random.default_rng([81, zlib.crc32(key.encode())])
    new = read(f'{S8}/stage8_{key}_per_image*.csv.gz')
    a5 = read(f'{S7}/stage7_{key}_per_image*.csv.gz')
    if new is None or a5 is None:
        print('skip', key); continue
    sel = lambda d: d[[c for c in cols if c in d]]
    a5 = a5[(a5.schedule == 'train') & a5.seed.between(5, 9) & (a5.model != 'g_trb')]
    both = add_cluster(pd.concat([sel(a5), sel(new[new.schedule == 'train'])], ignore_index=True))
    M, codes = matrix(both)
    for fam, pairs in FAM.items():
        rows = family(M, codes, pairs, rng, fam, seeds=[5, 6, 7, 8, 9])
        for r in rows:
            r['verdict'] = verdict8(r) if fam not in ('RES descriptive', 'A5 (detectability)') else 'descriptive'
            r['half_width95'] = (r['ci_hi'] - r['ci_lo']) / 2
            r['detectable_80'] = 2.8 * (r['ci_hi'] - r['ci_lo']) / 3.92
            ROWS.append(dict(set=key, **r))
    for m in sorted(M):
        LEV.append(dict(set=key, model=m, dice=float(np.nanmean(M[m][1])), seeds=','.join(map(str, M[m][0]))))
    print('done', key, flush=True)
R = pd.DataFrame(ROWS); R.to_csv(f'{OUT}/stage8_contrasts.csv', index=False)
pd.DataFrame(LEV).to_csv(f'{OUT}/stage8_levels.csv', index=False)
pd.set_option('display.width', 220)
print(R[['set', 'family', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'verdict', 'detectable_80']].round(4).to_string(index=False))
