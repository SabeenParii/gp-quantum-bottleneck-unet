"""Stage 6 (protocols: results/p2_stage6/PROTOCOL_stage6_prespecified.txt, section C).

W    new seed 0-2 runs of g_q, g_cl, g_tr, g_id (suffix _w): contrasts g_q-g_tr, g_q-g_cl, g_tr-g_cl with the new runs and with the
     original seed 0-2 runs; new minus original per model; five-seed contrasts with new seeds 0-2 and original seeds 3-4.
A4+  E4 contrasts with seeds 0-4 (stage-4 seeds 0-2 and stage-6 seeds 3-4 of the wide models).
A3+  E3 contrasts with seeds 0-4 (stage-3/4 seeds 0-2 and stage-6 seeds 3-4).
PC   g_z - g_id, g_z - g_cl, g_z - g_q and p_z - p_id, p_z - p_cl, p_z - p_q, original five-seed runs, margin 0.02.
Crossed bootstrap over seeds and clusters, B = 10,000, Holm within each family and test set, as in five_seed_statistics.py.

Usage: python analysis/stage6_analysis.py results/five_seed/per_image results/additional_experiments/per_image results/p2_stage6 results/p2_stage6/stats
"""
import glob
import os
import sys
import zlib

import numpy as np
import pandas as pd

FIVE, ADD, S6, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
B = 10_000
EQ = 0.02


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def matrix(df, col='dice'):
    g = df.groupby(['model', 'seed', 'roi_id', 'cluster'], as_index=False)[col].mean()
    items = g[['roi_id', 'cluster']].drop_duplicates('roi_id').sort_values('roi_id').reset_index(drop=True)
    pos = pd.Series(np.arange(len(items)), index=items.roi_id); codes = pd.factorize(items.cluster)[0]
    M = {}
    for (m, s), t in g.groupby(['model', 'seed']):
        a = np.full(len(items), np.nan); a[pos[t.roi_id].to_numpy()] = t[col].to_numpy(); M.setdefault(m, {})[s] = a
    return {m: (sorted(v), np.vstack([v[s] for s in sorted(v)])) for m, v in M.items()}, codes


def boot(a, b, codes, rng, joint=True):
    ok = ~(np.isnan(a).any(0) | np.isnan(b).any(0)); a, b, c = a[:, ok], b[:, ok], codes[ok]
    c = pd.factorize(c)[0]; n = c.max() + 1; cnt = np.bincount(c, minlength=n)
    A = np.vstack([np.bincount(c, r, n) for r in a]); Bm = np.vstack([np.bincount(c, r, n) for r in b])
    est = a.mean() - b.mean(); out = np.empty(B)
    for t in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n); den = w @ cnt
        sa = rng.integers(0, len(A), len(A))
        sb = sa if (joint and len(A) == len(Bm)) else rng.integers(0, len(Bm), len(Bm))
        out[t] = (w @ A[sa].mean(0) - w @ Bm[sb].mean(0)) / den
    p = max(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean())), 1 / B)
    lo, hi = np.percentile(out, [2.5, 97.5]); l9, h9 = np.percentile(out, [5, 95])
    return dict(diff=est, ci_lo=lo, ci_hi=hi, ci90_lo=l9, ci90_hi=h9, p=p, n_items=int(ok.sum()), n_clusters=int(n), n_seeds=len(A))


def verdict(r):
    v = 'equivalent' if (r['ci_lo'] >= -EQ and r['ci_hi'] <= EQ) else 'inconclusive'
    if r['ci_lo'] > 0 or r['ci_hi'] < 0:
        v = ('difference, ' + v) if v == 'equivalent' else 'difference'
    return v


def family(M, codes, pairs, rng, label, seeds=None, joint=True):
    rows = []
    for a, b in pairs:
        if a not in M or b not in M:
            print('  skip', label, a, b); continue
        sa, Ma = M[a]; sb, Mb = M[b]
        common = sorted(set(sa) & set(sb)) if seeds is None else [s for s in seeds if s in sa and s in sb]
        if joint:
            Ma = Ma[[sa.index(s) for s in common]]; Mb = Mb[[sb.index(s) for s in common]]
        r = boot(Ma, Mb, codes, rng, joint=joint)
        rows.append(dict(family=label, contrast=f'{a} - {b}', **r))
    if rows:
        for r, q in zip(rows, holm([r['p'] for r in rows])):
            r['p_holm'] = q; r['verdict'] = verdict(r)
    return rows


def read(pattern):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def add_cluster(d):
    d['cluster'] = d['patient'].astype(str) if 'patient' in d and d['patient'].notna().all() else d.roi_id.astype(str).str.split('_').str[0]
    return d


W_MODELS = ('g_q', 'g_cl', 'g_tr', 'g_id')
rng = np.random.default_rng(6)
ROWS, LEVELS = [], []
for key in ('cbis', 'frozen', 'dmid', 'csaws', 'cddcesm'):
    if os.environ.get('QSEG_RNG_PER_SET'):   # audit fix: draws of a test set no longer depend on which other sets are present
        rng = np.random.default_rng([6, zlib.crc32(key.encode())])
    orig = read(f'{FIVE}/rev5_{key}_per_image*.csv.gz')
    add = pd.concat([x for x in (read(f'{ADD}/stage3_{key}_per_image*.csv.gz'), read(f'{ADD}/stage4_{key}_per_image*.csv.gz')) if x is not None],
                    ignore_index=True) if glob.glob(f'{ADD}/stage*_{key}_per_image*.csv.gz') else None
    new = read(f'{S6}/stage6_{key}_per_image*.csv.gz')
    if orig is None or new is None:
        print('skip set', key, 'orig' if orig is None else 'stage6', 'missing'); continue
    orig = orig[orig.schedule == 'train']
    new = new.copy()
    new.loc[new.model.isin(W_MODELS), 'model'] = new.loc[new.model.isin(W_MODELS), 'model'] + '_w'
    cols = ['roi_id', 'patient', 'dice', 'model', 'seed', 'fold']
    parts = [orig[[c for c in cols if c in orig]], new[[c for c in cols if c in new]]]
    if add is not None:
        parts.append(add[add.schedule == 'train'][[c for c in cols if c in add]])
    d = add_cluster(pd.concat(parts, ignore_index=True))
    # five-seed W models: new seeds 0-2 + original seeds 3-4
    w5 = pd.concat([d[d.model.isin([m + '_w' for m in W_MODELS])].assign(model=lambda x: x.model.str.replace('_w', '_w5')),
                    d[d.model.isin(W_MODELS) & d.seed.isin([3, 4])].assign(model=lambda x: x.model + '_w5')], ignore_index=True)
    d = pd.concat([d, w5], ignore_index=True)
    M, codes = matrix(d)
    W3 = [('g_q', 'g_tr'), ('g_q', 'g_cl'), ('g_tr', 'g_cl')]
    tag = lambda rows: [dict(set=key, **r) for r in rows]
    ROWS += tag(family(M, codes, [(a + '_w', b + '_w') for a, b in W3], rng, 'W new seeds 0-2'))
    ROWS += tag(family(M, codes, W3, rng, 'W original seeds 0-2', seeds=[0, 1, 2]))
    ROWS += tag(family(M, codes, [(m + '_w', m) for m in W_MODELS], rng, 'W reproducibility (new - original)', seeds=[0, 1, 2]))
    ROWS += tag(family(M, codes, [(a + '_w5', b + '_w5') for a, b in W3], rng, 'W five seeds (new 0-2, original 3-4)'))
    ROWS += tag(family(M, codes, W3, rng, 'W original seeds 3-4', seeds=[3, 4]))
    ROWS += tag(family(M, codes, [('g_q_wide', 'g_cl_fast'), ('g_q_wide', 'g_tr_wide'), ('p_q_wide', 'p_cl_fast'), ('p_q_wide', 'p_tr_wide')],
                       rng, 'A4 five seeds'))
    ROWS += tag(family(M, codes, [('g_q_fast', 'g_cl_fast30'), ('g_q_fast', 'g_tr_fast'), ('p_q_fast10', 'p_cl_fast10'), ('p_q_fast10', 'p_tr_fast10')],
                       rng, 'A3 five seeds'))
    ROWS += tag(family(M, codes, [('g_z', 'g_id'), ('g_z', 'g_cl'), ('g_z', 'g_q'), ('g_z', 'g_tr')], rng, 'PC global'))
    ROWS += tag(family(M, codes, [('p_z', 'p_id'), ('p_z', 'p_cl'), ('p_z', 'p_q'), ('p_z', 'p_tr')], rng, 'PC patch'))
    ROWS += tag(family(M, codes, [('g_tr_wide', 'g_cl_fast'), ('g_z', 'full'), ('p_z', 'full')], rng, 'Descriptive (not prespecified)'))
    for m, (ss, X) in M.items():
        LEVELS.append(dict(set=key, model=m, dice=float(np.nanmean(X)), n_seeds=len(ss), seeds=','.join(map(str, ss))))
    print('done', key, flush=True)

R = pd.DataFrame(ROWS); R.to_csv(f'{OUT}/stage6_contrasts.csv', index=False)
L = pd.DataFrame(LEVELS); L.to_csv(f'{OUT}/stage6_levels.csv', index=False)
pd.set_option('display.width', 220)
print(R[['set', 'family', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'verdict', 'n_seeds']].round(4).to_string(index=False))
