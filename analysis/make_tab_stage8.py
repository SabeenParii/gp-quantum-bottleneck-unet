"""Writes the stage-8 table of the manuscript from results/p2_stage8/stats/stage8_contrasts.csv.
Usage: python analysis/make_tab_stage8.py results/p2_stage8/stats/stage8_contrasts.csv tab_stage8.tex"""
import sys
import pandas as pd
R = pd.read_csv(sys.argv[1])
SETS = ['cbis', 'frozen', 'dmid', 'csaws', 'cddcesm']
ROWS = [('Q0', 'g_q_fast - g_q0_fast', 'G: Q vs Q0'), ('', 'p_q - p_q0', 'P: Q vs Q0'),
        ('', 'g_q0_fast - g_tr', 'G: Q0 vs Tr'), ('', 'p_q0 - p_tr', 'P: Q0 vs Tr'),
        ('PC', 'g_mlp - g_cl', 'G: MLP vs D'), ('', 'g_clfrz - g_cl', 'G: frozen D vs D'),
        ('RES', 'g_q_fast_res - g_cl_res', 'G-res: Q vs D'), ('', 'g_q_fast_res - g_tr_res', 'G-res: Q vs Tr'),
        ('Path', 'g_cl_res - g_cl', 'D: residual vs replaced'), ('', 'g_q_fast_res - g_q_fast', 'Q: residual vs replaced')]
f = lambda x: '0.000' if abs(x) < 5e-4 else ('$-$' if x < 0 else '$+$') + f'{abs(x):.3f}'
def cell(r, ci):
    m = ''
    if r.verdict.startswith('difference'): m = '*'
    if r.verdict == 'equivalent' or r.verdict == 'difference within the margin': m += '$^\\dagger$'
    s = f(r['diff']) + m
    if ci: s += f" ({f(r.ci_lo)}, {f(r.ci_hi)})".replace('$+$', '')
    return s
lines = []
for fam, c, lab in ROWS:
    if fam and lines: lines.append('\\addlinespace')
    cells = []
    for k in SETS:
        r = R[(R.set == k) & (R.contrast == c)].iloc[0]
        cells.append(cell(r, k in ('cbis', 'frozen')))
    lines.append(f'{fam} & {lab} & ' + ' & '.join(cells) + ' \\\\')
det = R[(R.set == 'cbis') & R.family.isin(['Q0', 'PC', 'RES'])].detectable_80
out = r'''\begin{table*}[!t]
\caption{Stage-eight contrasts, seeds 5 to 9, training-loss schedule: the circuit without its CNOT ring (Q0), the positive and handicapped controls (PC), the residual slot (RES) and the effect of the residual path (Path, descriptive).}\label{tab:stage8}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Family & Contrast & CBIS-DDSM folds & Second cohort & DMID & CSAW-S & CDD-CESM \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}
\tabnote{Mean difference in Dice; 95\% CI for the CBIS-DDSM folds and the second cohort. Holm correction within each family and test set: four contrasts in Q0, two in PC and two in RES. * Holm-adjusted $p<0.05$. $^\dagger$ 95\% CI within $\pm0.02$. MLP, a classical block 4 to 64 to 4 with tanh; frozen D, the dense block kept at its initial weights; G-res, global block added to the bottleneck map instead of replacing it. Q0, the A5 comparators Q, D and Tr, and the RES blocks used the learning-rate factors of A5. On the CBIS-DDSM folds, the differences detectable with 80\% power for these contrasts were ''' + f'{det.min():.3f} to {det.max():.3f}' + r'''. Supplementary Material 2, Table K1, gives every interval.}
\end{table*}
'''
open(sys.argv[2], 'w').write(out)
print(out)
