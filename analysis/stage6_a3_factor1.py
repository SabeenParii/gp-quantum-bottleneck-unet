"""Stage-6 protocol, section C, A3+: 'In A3 the shared rate (factor 1, main runs) is added as a candidate factor, selected by the
mean best validation loss at seed 0 as before.' This step was omitted when the stage-6 results were first computed; it is
done here (1 December 2026). Mean best validation loss over folds 0-4 at seed 0 (summary.json of each run):

            factor 1 (main runs)   10       30       100      selected
  g_q       0.8842                 0.8305   0.8695   0.8177   100 (unchanged)
  g_cl      0.7950                 0.9930   0.8814   0.8979   1   (was 30)
  g_tr      0.8131                 0.8177   0.8209   0.8174   1   (was 100)
  p_q       0.6421                 0.6471   0.6838   0.6531   1   (was 10)
  p_cl      0.7019                 0.6414   0.6540   0.6663   10  (unchanged)
  p_tr      0.6352                 0.6657   0.6773   0.6747   1   (was 10)
Factor-1 values: g_q, g_cl, p_q, p_cl from results/p2_jit_runs_train; g_tr, p_tr from results/p2_rev4_runs_train (the main
trigonometric runs). Factors 10, 30, 100: analysis/E3_selection.json.

A3 contrasts with every block at its protocol-selected factor, seeds 0-4, crossed bootstrap (B = 10,000), Holm within family
and test set, verdicts as in stage6_analysis.py. The earlier A3 result (factor 1 not a candidate) is kept as a sensitivity analysis.
Usage: python analysis/stage6_a3_factor1.py results/five_seed/per_image results/additional_experiments/per_image results/p2_stage6 results/p2_stage6/stats
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.argv = sys.argv[:5]
src = open(os.path.join(os.path.dirname(__file__), 'stage6_analysis.py')).read()
src = src[:src.index("W_MODELS = ('g_q'")]            # functions and settings only
exec(src)

PAIRS = [('g_q_fast', 'g_cl'), ('g_q_fast', 'g_tr'), ('p_q', 'p_cl_fast10'), ('p_q', 'p_tr')]
OLD = [('g_q_fast', 'g_cl_fast30'), ('g_q_fast', 'g_tr_fast'), ('p_q_fast10', 'p_cl_fast10'), ('p_q_fast10', 'p_tr_fast10')]
ROWS, LEV = [], []
for key in ('cbis', 'frozen', 'dmid', 'csaws', 'cddcesm'):
    rng = np.random.default_rng([61, zlib.crc32(key.encode())])
    orig = read(f'{FIVE}/rev5_{key}_per_image*.csv.gz')
    add = pd.concat([x for x in (read(f'{ADD}/stage3_{key}_per_image*.csv.gz'), read(f'{ADD}/stage4_{key}_per_image*.csv.gz')) if x is not None], ignore_index=True)
    new = read(f'{S6}/stage6_{key}_per_image*.csv.gz')
    if orig is None or new is None:
        print('skip', key); continue
    cols = ['roi_id', 'patient', 'dice', 'model', 'seed', 'fold']
    parts = [orig[orig.schedule == 'train'], add[add.schedule == 'train'], new[~new.model.isin(('g_q', 'g_cl', 'g_tr', 'g_id'))]]
    d = add_cluster(pd.concat([p[[c for c in cols if c in p]] for p in parts], ignore_index=True))
    M, codes = matrix(d)
    for m in sorted({x for p in PAIRS + OLD for x in p}):
        if m in M: LEV.append(dict(set=key, model=m, dice=float(np.nanmean(M[m][1])), seeds=','.join(map(str, M[m][0]))))
    ROWS += [dict(set=key, **r) for r in family(M, codes, PAIRS, rng, 'A3 protocol selection (factor 1 included)')]
    ROWS += [dict(set=key, **r) for r in family(M, codes, OLD, rng, 'A3 earlier selection (factor 1 omitted), sensitivity')]
    print('done', key, flush=True)
R = pd.DataFrame(ROWS); R.to_csv(f'{OUT}/stage6_a3_factor1.csv', index=False)
pd.DataFrame(LEV).to_csv(f'{OUT}/stage6_a3_factor1_levels.csv', index=False)
pd.set_option('display.width', 220)
print(R[['set', 'family', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'verdict', 'n_seeds']].round(4).to_string(index=False))
print(pd.DataFrame(LEV).round(4).to_string(index=False))
