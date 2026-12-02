"""Post hoc subgroup analysis (written after the main results; exploratory).
Main runs, primary schedule 'train', CBIS-DDSM test folds, five seeds. Contrasts of the circuit with the dense and
trigonometric blocks at both placements (g_q - g_cl, g_q - g_tr, p_q - p_cl, p_q - p_tr) within subgroups:
pathology (malignant; benign, including benign without callback), lesion size (mask fraction of the crop below or at
least the median 0.109) and subtlety (1-3; 4-5). Crossed bootstrap over patients and seeds, B = 10,000, as in
stage6_analysis.py; Holm over the four contrasts within each subgroup; random numbers from [72, crc32(subgroup)].
Equivalence: 95% interval within +-0.02 (the rule of the main text). Also the interaction: the contrast in one level minus the contrast in the other, bootstrapped jointly (same patient and
seed draws), with a 95% percentile interval.
Usage: python analysis/subgroup_analysis.py results/five_seed/per_image data results/subgroups"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

FIVE, DATA, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
B = 10_000
PAIRS = [('g_q', 'g_cl'), ('g_q', 'g_tr'), ('p_q', 'p_cl'), ('p_q', 'p_tr')]

d = pd.read_csv(os.path.join(FIVE, 'rev5_cbis_per_image.csv.gz'))
d = d[d.schedule == 'train']
desc = pd.read_csv(os.path.join(DATA, 'cbis_case_descriptors.csv'))
crops = pd.read_csv(os.path.join(DATA, 'cbis_folds_randomized_crops.csv'))[['roi_id', 'mask_frac']]
info = desc[['roi_id', 'pathology', 'subtlety']].merge(crops, on='roi_id')
med = info.mask_frac.median()
info['pathology_g'] = np.where(info.pathology == 'MALIGNANT', 'malignant', 'benign')
info['size_g'] = np.where(info.mask_frac < med, 'small', 'large')
info['subtlety_g'] = np.where(info.subtlety <= 3, 'subtle (1-3)', 'obvious (4-5)')
d = d.merge(info, on='roi_id', how='left')
assert d.pathology.notna().all()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cube(sub, a, b):
    """images x seeds matrices of the paired difference and the patient codes."""
    x = sub[sub.model.isin([a, b])].pivot_table(index=['roi_id', 'patient', 'seed'], columns='model', values='dice')
    x = (x[a] - x[b]).unstack('seed').dropna()
    return x.values, pd.factorize(x.index.get_level_values('patient'))[0]


def draws(D, codes, rng_p, rng_s):
    n = codes.max() + 1; cnt = np.bincount(codes, minlength=n)
    S = np.vstack([np.bincount(codes, D[:, j], n) for j in range(D.shape[1])])   # seeds x patients sums
    out = np.empty(B)
    for t in range(B):
        w = np.bincount(rng_p.integers(0, n, n), minlength=n); s = rng_s.integers(0, D.shape[1], D.shape[1])
        out[t] = (S[s] @ w).mean() / (w @ cnt)
    return out


rows, inter = [], []
for var in ('pathology_g', 'size_g', 'subtlety_g'):
    levels = sorted(d[var].unique())
    store = {}
    for lev in levels:
        sub = d[d[var] == lev]
        res = []
        for a, b in PAIRS:
            D, codes = cube(sub, a, b)
            g = np.random.default_rng([72, zlib.crc32(f'{var}={lev}|{a}-{b}'.encode())])
            out = draws(D, codes, g, g)
            store[(lev, a, b)] = (D, codes)
            p = min(1.0, 2 * min(((out <= 0).sum() + 1) / (B + 1), ((out >= 0).sum() + 1) / (B + 1)))
            lo, hi = np.percentile(out, [2.5, 97.5]); l9, h9 = np.percentile(out, [5, 95])
            res.append(dict(variable=var, level=lev, contrast=f'{a} - {b}', n_images=len(D), n_patients=codes.max() + 1,
                            diff=float(D.mean()), ci_lo=lo, ci_hi=hi, ci90_lo=l9, ci90_hi=h9, p=p))
        for r, h in zip(res, holm([r['p'] for r in res])):
            exc = r['ci_lo'] > 0 or r['ci_hi'] < 0
            r['p_holm'] = h
            r['protocol_rule'] = ('higher' if r['diff'] > 0 else 'lower') if exc else 'inconclusive'
            r['holm'] = ('higher' if r['diff'] > 0 else 'lower') if h < 0.05 else 'inconclusive'
            r['equivalent'] = bool(r['ci_lo'] > -0.02 and r['ci_hi'] < 0.02)
        rows += res
    # interaction: level 1 minus level 0, independent bootstrap of the two disjoint image sets
    for a, b in PAIRS:
        (D1, c1), (D0, c0) = store[(levels[1], a, b)], store[(levels[0], a, b)]
        g = np.random.default_rng([73, zlib.crc32(f'{var}|{a}-{b}'.encode())])
        o = draws(D1, c1, g, g) - draws(D0, c0, g, g)
        lo, hi = np.percentile(o, [2.5, 97.5])
        inter.append(dict(variable=var, contrast=f'{a} - {b}', levels=f'{levels[1]} minus {levels[0]}',
                          diff=float(D1.mean() - D0.mean()), ci_lo=lo, ci_hi=hi))
R = pd.DataFrame(rows); I = pd.DataFrame(inter)
R.to_csv(os.path.join(OUT, 'subgroup_contrasts.csv'), index=False); I.to_csv(os.path.join(OUT, 'subgroup_interactions.csv'), index=False)
pd.set_option('display.width', 250)
print(R[['variable', 'level', 'contrast', 'n_images', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'protocol_rule', 'holm', 'equivalent']].round(4).to_string(index=False))
print(I.round(4).to_string(index=False))
