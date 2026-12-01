"""Stage 7 (protocol: protocols/PROTOCOL_stage7_prespecified.txt, section C).

T   confirmatory family, seeds 5-9 (stage-7 runs only): g_q_fast - g_cl, g_q_fast - g_tr, p_q - p_cl_fast10, p_q - p_tr.
TB  secondary family, seeds 0-4: g_trb - g_tr and g_q - g_trb (g_tr and g_q from the five-seed main runs).
Sensitivity: T with seeds 0-9 pooled (seeds 0-4 from the A3 runs at the same factors).
Crossed bootstrap over seeds and clusters, B = 10,000, random numbers from [71, crc32(test set)], Holm within family and test set.
Verdicts (stage-7 protocol): difference if the 95% CI excludes zero and Holm p < 0.05; otherwise equivalent if the 90% CI lies
within +-0.02, else inconclusive; a difference whose 90% CI lies within the margin is a difference within the margin.

Usage: python analysis/stage7_analysis.py results/five_seed/per_image results/additional_experiments/per_image results/p2_stage6 \
       results/p2_stage7 results/p2_stage7/stats
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

FIVE, ADD, S6, S7, OUT = sys.argv[1:6]
sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(__file__), 'stage6_analysis.py')).read()
src = src[:src.index("W_MODELS = ('g_q'")]
exec(src)                                    # holm, matrix, boot, family, read, add_cluster, B, EQ
os.makedirs(OUT, exist_ok=True)


def verdict7(r):
    diff = (r['ci_lo'] > 0 or r['ci_hi'] < 0) and r['p_holm'] < 0.05
    eq = r['ci90_lo'] > -EQ and r['ci90_hi'] < EQ
    if diff:
        return 'difference within the margin' if eq else 'difference'
    return 'equivalent' if eq else 'inconclusive'


T = [('g_q_fast', 'g_cl'), ('g_q_fast', 'g_tr'), ('p_q', 'p_cl_fast10'), ('p_q', 'p_tr')]
TB = [('g_trb', 'g_tr'), ('g_q', 'g_trb')]
cols = ['roi_id', 'patient', 'dice', 'model', 'seed', 'fold']
ROWS, LEV = [], []
for key in ('cbis', 'frozen', 'dmid', 'csaws', 'cddcesm'):
    rng = np.random.default_rng([71, zlib.crc32(key.encode())])
    new = read(f'{S7}/stage7_{key}_per_image*.csv.gz')
    if new is None:
        print('skip', key); continue
    orig = read(f'{FIVE}/rev5_{key}_per_image*.csv.gz')
    add = pd.concat([x for x in (read(f'{ADD}/stage3_{key}_per_image*.csv.gz'), read(f'{ADD}/stage4_{key}_per_image*.csv.gz'),
                                 read(f'{S6}/stage6_{key}_per_image*.csv.gz')) if x is not None], ignore_index=True)
    sel = lambda d: d[[c for c in cols if c in d]]
    n7 = add_cluster(sel(new[new.schedule == 'train']).copy())
    M7, codes7 = matrix(n7)
    rows = family(M7, codes7, T, rng, 'T: fresh seeds 5-9 (confirmatory)', seeds=[5, 6, 7, 8, 9])
    base = sel(orig[(orig.schedule == 'train') & orig.model.isin(['g_q', 'g_tr'])])
    tb = add_cluster(pd.concat([base, sel(new[new.model == 'g_trb'])], ignore_index=True))
    Mt, ct = matrix(tb)
    rows_tb = family(Mt, ct, TB, rng, 'TB: trigonometric block with a constant term (secondary)', seeds=[0, 1, 2, 3, 4])
    old = pd.concat([sel(orig[(orig.schedule == 'train') & orig.model.isin(['g_cl', 'g_tr', 'p_q', 'p_tr'])]),
                     sel(add[(add.schedule == 'train') & add.model.isin(['g_q_fast', 'p_cl_fast10'])]) if 'schedule' in add else sel(add)],
                    ignore_index=True)
    pooled = add_cluster(pd.concat([old, sel(new[new.model.isin([m for p in T for m in p])])], ignore_index=True))
    Mp, cp = matrix(pooled)
    rows_p = family(Mp, cp, T, rng, 'T pooled seeds 0-9 (sensitivity)', seeds=list(range(10)))
    for r in rows + rows_tb + rows_p:
        r['verdict'] = verdict7(r)
        r['half_width95'] = (r['ci_hi'] - r['ci_lo']) / 2
        ROWS.append(dict(set=key, **r))
    for m in sorted({x for p in T + TB for x in p}):
        for lab, MM in (('seeds 5-9', M7), ('TB', Mt)):
            if m in MM:
                LEV.append(dict(set=key, analysis=lab, model=m, dice=float(np.nanmean(MM[m][1])), seeds=','.join(map(str, MM[m][0]))))
    print('done', key, flush=True)
R = pd.DataFrame(ROWS); R.to_csv(f'{OUT}/stage7_contrasts.csv', index=False)
pd.DataFrame(LEV).to_csv(f'{OUT}/stage7_levels.csv', index=False)
pd.set_option('display.width', 220)
print(R[['set', 'family', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'verdict', 'half_width95']].round(4).to_string(index=False))
