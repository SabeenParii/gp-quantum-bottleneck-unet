"""Checks the claims of the abstract, highlights, contributions, Section 4.6 and conclusion of the
manuscript against the result files. Usage: python analysis/claim_check_p2.py  (from the repository root)"""
import pandas as pd
S7 = pd.read_csv('results/p2_stage7/stats/stage7_contrasts.csv')
S8 = pd.read_csv('results/p2_stage8/stats/stage8_contrasts.csv')
L8 = pd.read_csv('results/p2_stage8/stats/stage8_levels.csv').pivot(index='model', columns='set', values='dice')
W8 = pd.read_csv('results/p2_stage8/stage8_weight_change.csv')
W7 = pd.read_csv('results/p2_stage7/stage7_weight_change.csv')
rows = []
def claim(where, text, value, crit, ok): rows.append(dict(where=where, claim=text, value=value, criterion=crit, holds=bool(ok)))
g8 = lambda s, c: S8[(S8.set == s) & (S8.contrast == c)].iloc[0]
a5 = S7[(S7.set == 'cbis') & S7.family.str.startswith('T:')]
claim('abstract, conclusion, highlights', 'A5: circuit did not differ significantly from D or Tr on the CBIS-DDSM folds', ', '.join(f'{p:.3f}' for p in a5.p_holm), 'every Holm p >= 0.05', (a5.p_holm >= 0.05).all() and len(a5) == 4)
pc = S8[(S8.set == 'cbis') & (S8.family == 'PC')]
claim('abstract, conclusion, highlights, 4.6', 'positive control not detected on the CBIS-DDSM folds (MLP and frozen D vs D)', ', '.join(f'{p:.3f}' for p in pc.p_holm), 'both Holm p >= 0.05', (pc.p_holm >= 0.05).all() and len(pc) == 2)
m, f = g8('cbis', 'g_mlp - g_cl'), g8('cbis', 'g_clfrz - g_cl')
claim('4.6', 'MLP vs D +0.001 (-0.034, 0.032); frozen vs D +0.028 (-0.003, 0.067)', f"{m['diff']:.4f} ({m.ci_lo:.4f}, {m.ci_hi:.4f}); {f['diff']:.4f} ({f.ci_lo:.4f}, {f.ci_hi:.4f})", 'round',
      [round(x, 3) for x in (m['diff'], m.ci_lo, m.ci_hi, f['diff'], f.ci_lo, f.ci_hi)] == [0.001, -0.034, 0.032, 0.028, -0.003, 0.067])
pf = S8[(S8.set == 'frozen') & (S8.family == 'PC')]
claim('4.6', 'second cohort agreed (PC inconclusive)', ', '.join(pf.verdict), 'both inconclusive', (pf.verdict == 'inconclusive').all())
d = g8('dmid', 'g_clfrz - g_cl')
claim('4.6', 'DMID: frozen D above trained D by 0.027 (0.008, 0.051), a difference', f"{d['diff']:.4f} ({d.ci_lo:.4f}, {d.ci_hi:.4f}) {d.verdict}", 'round; difference',
      [round(x, 3) for x in (d['diff'], d.ci_lo, d.ci_hi)] == [0.027, 0.008, 0.051] and d.verdict == 'difference')
other = S8[(S8.family == 'PC') & ~((S8.set == 'dmid') & (S8.contrast == 'g_clfrz - g_cl'))]
claim('4.6', 'only that PC contrast was a difference', ', '.join(other.verdict.unique()), 'no other difference', not other.verdict.str.startswith('difference').any())
q0 = S8[S8.family == 'Q0']
claim('abstract, conclusion, highlights, 4.6', 'removing the CNOT ring changed no result significantly', f'min Holm p {q0.p_holm.min():.3f}', 'no Q0 contrast a difference on any set', not q0.verdict.str.startswith('difference').any())
eq = q0[q0.verdict == 'equivalent']
claim('4.6', 'Q0 contrasts inconclusive except P: Q vs Q0 on CSAW-S (equivalent)', ', '.join(eq.set + ':' + eq.contrast), 'exactly that one', len(eq) == 1 and eq.iloc[0].set == 'csaws' and eq.iloc[0].contrast == 'p_q - p_q0')
a, b = g8('cbis', 'g_q_fast - g_q0_fast'), g8('cbis', 'p_q - p_q0')
claim('4.6', 'G: Q vs Q0 +0.006 (-0.016, 0.027); P: +0.011 (-0.003, 0.028)', f"{a['diff']:.4f} ({a.ci_lo:.4f}, {a.ci_hi:.4f}); {b['diff']:.4f} ({b.ci_lo:.4f}, {b.ci_hi:.4f})", 'round',
      [round(x, 3) for x in (a['diff'], a.ci_lo, a.ci_hi, b['diff'], b.ci_lo, b.ci_hi)] == [0.006, -0.016, 0.027, 0.011, -0.003, 0.028])
res = S8[S8.family == 'RES']
rc = res[res.set == 'cbis']
claim('4.6', 'residual slot: circuit did not differ from D or Tr on the CBIS-DDSM folds', ', '.join(rc.verdict), 'no difference', not rc.verdict.str.startswith('difference').any())
r2 = g8('frozen', 'g_q_fast_res - g_cl_res')
claim('4.6', 'second cohort: residual Q 0.008 below D (-0.019, -0.001), difference within the margin', f"{r2['diff']:.4f} ({r2.ci_lo:.4f}, {r2.ci_hi:.4f}) {r2.verdict}", 'round; verdict',
      [round(x, 3) for x in (r2['diff'], r2.ci_lo, r2.ci_hi)] == [-0.008, -0.019, -0.001] and r2.verdict == 'difference within the margin')
claim('4.6', 'residual Q equivalent to Tr on the second cohort and to D on CSAW-S and CDD-CESM',
      ' '.join(g8(s, c).verdict for s, c in [('frozen', 'g_q_fast_res - g_tr_res'), ('csaws', 'g_q_fast_res - g_cl_res'), ('cddcesm', 'g_q_fast_res - g_cl_res')]), 'all equivalent',
      all(g8(s, c).verdict == 'equivalent' for s, c in [('frozen', 'g_q_fast_res - g_tr_res'), ('csaws', 'g_q_fast_res - g_cl_res'), ('cddcesm', 'g_q_fast_res - g_cl_res')]))
p1, p2 = g8('cbis', 'g_cl_res - g_cl'), g8('cbis', 'g_q_fast_res - g_q_fast')
claim('abstract, conclusion, 4.6', 'residual path raised CBIS Dice by 0.109 (0.066, 0.162) and 0.077 (0.047, 0.108), i.e. 0.08 to 0.11', f"{p1['diff']:.4f} ({p1.ci_lo:.4f}, {p1.ci_hi:.4f}); {p2['diff']:.4f} ({p2.ci_lo:.4f}, {p2.ci_hi:.4f})", 'round',
      [round(x, 3) for x in (p1['diff'], p1.ci_lo, p1.ci_hi, p2['diff'], p2.ci_lo, p2.ci_hi)] == [0.109, 0.066, 0.162, 0.077, 0.047, 0.108])
claim('4.6', 'residual models reached 0.71 to 0.72 on the CBIS-DDSM folds', f"{L8.loc['g_cl_res','cbis']:.4f}, {L8.loc['g_q_fast_res','cbis']:.4f}, {L8.loc['g_tr_res','cbis']:.4f}", 'round to 0.71-0.72',
      all(0.705 <= L8.loc[m_, 'cbis'] < 0.725 for m_ in ('g_cl_res', 'g_q_fast_res')))
d1, d2 = g8('dmid', 'g_cl_res - g_cl'), g8('dmid', 'g_q_fast_res - g_q_fast')
claim('abstract, 4.6', 'residual path lowered DMID Dice by 0.064 and 0.084 (0.06 to 0.08)', f"{d1['diff']:.4f}, {d2['diff']:.4f}", 'round', [round(d1['diff'], 3), round(d2['diff'], 3)] == [-0.064, -0.084])
blk = W8[(W8.model == 'g_mlp') & (W8.layer == 'classical_replacement')].rel_change.median()
dn = W7[(W7.model == 'g_cl') & (W7.layer == 'classical_replacement')].rel_change.median() if 'model' in W7 else float('nan')
claim('4.6', 'audit: wider block changed by a median of 1.9%, A5 dense block by 0.64%', f'{100 * blk:.2f}%; {100 * dn:.2f}%', 'round', round(100 * blk, 1) == 1.9 and round(100 * dn, 2) == 0.64)
det = S8[(S8.set == 'cbis') & S8.family.isin(['Q0', 'PC', 'RES'])].detectable_80
claim('4.6, Table 8', 'detectable differences with 80% power on the CBIS-DDSM folds 0.020 to 0.051', f'{det.min():.4f} to {det.max():.4f}', 'round', round(det.min(), 3) == 0.020 and round(det.max(), 3) == 0.051)
a5d = S8[(S8.set == 'cbis') & (S8.family == 'A5 (detectability)')].detectable_80
claim('4.6', 'A5 detectable differences 0.017 to 0.049', f'{a5d.min():.4f} to {a5d.max():.4f}', 'round', round(a5d.min(), 3) == 0.017 and round(a5d.max(), 3) == 0.049)
u = g8('cddcesm', 'g_q0_fast - g_tr')
claim('4.6', 'G: Q0 vs Tr on CDD-CESM: unadjusted CI 0.002 to 0.036, not significant after Holm', f'({u.ci_lo:.4f}, {u.ci_hi:.4f}) Holm {u.p_holm:.3f}', 'round; Holm p >= 0.05', round(u.ci_lo, 3) == 0.002 and round(u.ci_hi, 3) == 0.036 and u.p_holm >= 0.05)
T = pd.DataFrame(rows); T.to_csv('results/p2_stage8/claim_table_p2.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(T[['where', 'claim', 'value', 'holds']].to_string(index=False))
print('ALL CLAIMS HOLD' if T.holds.all() else 'SOME CLAIMS FAIL')
