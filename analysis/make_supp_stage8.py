"""Section K of Supplementary Material 2 (stage eight). Usage:
python analysis/make_supp_stage8.py results/p2_stage8/stats results/p2_stage8/stage8_weight_change.csv out.tex"""
import sys
import pandas as pd
S, W, OUT = sys.argv[1:4]
R = pd.read_csv(f'{S}/stage8_contrasts.csv'); L = pd.read_csv(f'{S}/stage8_levels.csv'); A = pd.read_csv(W)
SETS = [('cbis', 'CBIS folds'), ('frozen', 'Cohort 2'), ('dmid', 'DMID'), ('csaws', 'CSAW-S'), ('cddcesm', 'CDD-CESM')]
NAME = {'g_q_fast': 'G:Q, factor 100', 'g_q0_fast': 'G:Q0, factor 100', 'p_q': 'P:Q, factor 1', 'p_q0': 'P:Q0, factor 1',
        'g_tr': 'G:Tr, factor 1', 'p_tr': 'P:Tr, factor 1', 'g_cl': 'G:D, factor 1', 'p_cl_fast10': 'P:D, factor 10',
        'g_mlp': 'G:MLP, factor 1', 'g_clfrz': 'G:D frozen', 'g_q_fast_res': 'G-res:Q, factor 100',
        'g_cl_res': 'G-res:D, factor 1', 'g_tr_res': 'G-res:Tr, factor 1'}
FAM = [('Q0', 'Q0, circuit without the CNOT ring (Holm over four)'), ('PC', 'PC, positive and handicapped controls (Holm over two)'),
       ('RES', 'RES, residual slot (Holm over two)'), ('RES descriptive', 'Effect of the residual path (descriptive)'),
       ('A5 (detectability)', 'A5 contrasts, seeds 5--9 (for the detectable difference)')]
f = lambda x: '0.000' if abs(x) < 5e-4 else ('$-$' if x < 0 else '$+$') + f'{abs(x):.3f}'
lab = lambda c: ' $-$ '.join(NAME[m].split(',')[0] for m in c.split(' - '))
VER = {'difference': 'difference', 'difference within the margin': 'diff., within margin', 'equivalent': 'equivalent', 'inconclusive': '', 'descriptive': ''}
o = [r'\section*{Section K. Stage eight: circuit without CNOTs, positive controls and a residual slot}', '',
     r'The stage-eight protocol was written before any stage-eight run and saved on Google Drive at 16:29:43 UTC on 2 December 2026; the first run folder was created at 16:42:25 UTC. All 175 runs used seeds 5 to 9, folds 0 to 4 and the training-loss schedule, and started from the initial weights of the circuit model of the same seed in every common layer, which an audit confirmed for all runs. The A5 runs of stage seven are the comparators. Intervals come from the crossed bootstrap over patients and seeds (B = 10,000). A contrast is a difference when its Holm-adjusted $p$ is below 0.05, equivalent when its 95\% CI lies within $\pm0.02$, and inconclusive otherwise (left blank). The detectable difference is 2.8 bootstrap standard errors, the difference detectable with 80\% power. Table K1 gives every contrast, Table K2 the mean Dice and Table K3 the weight audit.', '',
     r'{\footnotesize\setlength{\tabcolsep}{3pt}\begin{longtable}{@{}>{\raggedright\arraybackslash}p{3.0cm}lrrrrl@{}}',
     r'\multicolumn{7}{@{}l}{\normalsize\textbf{Table K1.} Stage-eight contrasts (mean difference in Dice).}\\ \hline',
     r'Contrast & Test set & Diff. & 95\% CI & Holm $p$ & Detectable & Verdict\\ \hline\endfirsthead',
     r'\multicolumn{7}{l}{\normalsize\textbf{Table K1} (continued)}\\ \hline Contrast & Test set & Diff. & 95\% CI & Holm $p$ & Detectable & Verdict\\ \hline\endhead']
for fam, title in FAM:
    o.append(r'\multicolumn{7}{l}{\emph{' + title + r'}}\\')
    for c in R[R.family == fam].contrast.unique():
        for i, (k, n) in enumerate(SETS):
            r = R[(R.set == k) & (R.contrast == c)].iloc[0]
            hp = f'{r.p_holm:.3f}' if fam in ('Q0', 'PC', 'RES') else '--'
            o.append(f"{lab(c) if i == 0 else ''} & {n} & {f(r['diff'])} & ({f(r.ci_lo)}, {f(r.ci_hi)}) & {hp} & {r.detectable_80:.3f} & {VER[r.verdict]}\\\\")
o += [r'\hline\end{longtable}}', '',
      r'{\footnotesize\setlength{\tabcolsep}{4pt}\begin{longtable}{@{}lrrrrr@{}}',
      r'\multicolumn{6}{@{}l}{\normalsize\textbf{Table K2.} Mean Dice per image of the stage-eight models and their A5 comparators, seeds 5--9.}\\ \hline',
      r'Model & CBIS folds & Cohort 2 & DMID & CSAW-S & CDD-CESM\\ \hline\endfirsthead']
P = L.pivot(index='model', columns='set', values='dice')
for m in ['g_q_fast', 'g_q0_fast', 'g_tr', 'g_cl', 'g_mlp', 'g_clfrz', 'g_q_fast_res', 'g_cl_res', 'g_tr_res', 'p_q', 'p_q0', 'p_tr', 'p_cl_fast10']:
    o.append(NAME[m] + ' & ' + ' & '.join(f'{P.loc[m, k]:.3f}' for k, _ in SETS) + r'\\')
o += [r'\hline\end{longtable}}', '',
      r'{\footnotesize\setlength{\tabcolsep}{4pt}\begin{longtable}{@{}llrrl@{}}',
      r'\multicolumn{5}{@{}l}{\normalsize\textbf{Table K3.} Change of the block weights from their initial values (relative change in Frobenius norm, \%).}\\ \hline',
      r'Model & Block & Runs & Median & Range\\ \hline\endfirsthead']
B = A[A.layer.isin(['classical_replacement', 'quantum_circuit', 'trig_replacement'])]
BN = {'classical_replacement': 'dense', 'quantum_circuit': 'circuit', 'trig_replacement': 'trigonometric'}
for m in ['g_q0_fast', 'p_q0', 'g_mlp', 'g_q_fast_res', 'g_cl_res', 'g_tr_res']:
    b = B[B.model == m]; v = 100 * b.rel_change
    blk = 'MLP' if m == 'g_mlp' else BN[b.layer.iloc[0]]
    o.append(f'{NAME[m]} & {blk} & {len(b)} & {v.median():.2f} & {v.min():.2f} to {v.max():.2f}\\\\')
o += [r'\hline\end{longtable}}', '',
      r'The frozen dense block G:D frozen has no trainable block weights. In all 150 audited runs, the shared layers started from the initial weights of the circuit model of the same seed.', '']
open(OUT, 'w').write('\n'.join(o))
print('\n'.join(o[-12:]))
