"""Post hoc Benjamini-Hochberg control across all circuit-versus-classical contrasts (existing results only)."""
import sys, pandas as pd, numpy as np
R=sys.argv[1]; O=sys.argv[2]
def ld(f): return pd.read_csv(f'{R}/{f}')
parts=[]
rv=ld('five_seed/stats/rev5_contrasts.csv'); rv=rv[(rv.analysis=='main')&(rv.reference=='consensus')]
for s,lab in [('train','Main, training-loss schedule'),('val','Main, validation-loss schedule')]:
    x=rv[(rv.schedule==s)&rv.contrast.isin(['g_q - g_cl','g_q - g_tr','g_q - g_id','p_q - p_cl','p_q - p_tr','p_q - p_id'])].copy(); x['exp']=lab; parts.append(x)
def add(f,fam,lab,ref=True):
    x=ld(f); 
    if ref and 'reference' in x: x=x[x.reference=='consensus']
    x=x[x.family==fam].copy(); x['exp']=lab; parts.append(x)
add('additional_experiments/stats/stage4_contrasts.csv','E1+ main','A1')
add('additional_experiments/stats/stage3_contrasts.csv','E2 main','A2')
add('p2_stage6/stats/stage6_a3_factor1.csv','A3 protocol selection (factor 1 included)','A3')
add('p2_stage6/stats/stage6_contrasts.csv','A4 five seeds','A4')
add('p2_stage7/stats/stage7_contrasts.csv','T: fresh seeds 5-9 (confirmatory)','A5')
x=ld('p2_stage7/stats/stage7_contrasts.csv'); x=x[x.contrast=='g_q - g_trb'].copy(); x['exp']='Tr+b'; parts.append(x)
add('p2_stage8/stats/stage8_contrasts.csv','RES','Residual slot')
x=ld('p2_stage9/stats/stage9_contrasts.csv'); x=x[x.contrast=='g_q_fast - g_cl_fast'].copy(); x['exp']='PC2 runs'; parts.append(x)
d=pd.concat(parts,ignore_index=True)[['exp','set','contrast','diff','ci_lo','ci_hi','p','p_holm']]
m=len(d); o=np.argsort(d.p.values); q=np.empty(m); pr=d.p.values[o]*m/np.arange(1,m+1)
q[o]=np.minimum.accumulate(pr[::-1])[::-1].clip(max=1); d['q_bh']=q
d.to_csv(f'{O}/fdr_circuit_contrasts.csv',index=False)
print('m',m); print(d.groupby('exp').size()); print(d.groupby('set').size())
print(d.sort_values('p').head(15).to_string())

# LaTeX table
SET={'cbis':'CBIS-DDSM folds','frozen':'Second cohort','dmid':'DMID','csaws':'CSAW-S','cddcesm':'CDD-CESM'}
ORD=['Main, training-loss schedule','Main, validation-loss schedule','A1','A2','A3','A4','A5','Tr+b','Residual slot','PC2 runs']
def lab(c):
    a,b=[t.strip() for t in c.split(' - ')]
    nm=lambda t:{'q':'Q','cl':'D','tr':'Tr','id':'Id','trb':'Tr+b'}[t.split('_')[1]]
    return ('G' if a.startswith('g') else 'P')+': '+nm(a)+' vs '+nm(b)
f=lambda v:('$-$' if v<0 else '$+$' if v>0 else '')+f'{abs(v):.3f}'
L=[r'\begin{table}[!ht]',r'\caption{Benjamini--Hochberg control of the false discovery rate across all 180 circuit contrasts with a classical block, post hoc}\label{tab:fdr}',
   r'\centering\footnotesize\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}lccc@{}}',r'\toprule',r'Experiment & Contrasts & $q<0.05$, circuit higher & $q<0.05$, circuit lower \\',r'\midrule']
for e in ORD:
    x=d[d.exp==e]; L.append(f'{e} & {len(x)} & {((x.q_bh<0.05)&(x["diff"]>0)).sum()} & {((x.q_bh<0.05)&(x["diff"]<0)).sum()} \\\\')
x=d; L.append(r'\midrule'); L.append(f'All & {len(x)} & {((x.q_bh<0.05)&(x["diff"]>0)).sum()} & {((x.q_bh<0.05)&(x["diff"]<0)).sum()} \\\\')
L+= [r'\bottomrule',r'\end{tabular}',r'\par\vspace{6pt}',r'\begin{tabular}{@{}lllcc@{}}',r'\toprule',r'Experiment & Test set & Contrast & Difference (95\% CI) & $q$ \\',r'\midrule']
for _,r in d[d.q_bh<0.05].sort_values(['exp','set']).iterrows():
    L.append(f'{r.exp} & {SET[r.set]} & {lab(r.contrast)} & {f(r["diff"])} ({f(r.ci_lo)}, {f(r.ci_hi)}) & {r.q_bh:.3f} \\\\')
L+=[r'\bottomrule',r'\end{tabular}',
 r'\tabnote{Post hoc analysis of the existing bootstrap $p$-values, written on 9 December 2026. The family holds every contrast of a circuit with a dense, trigonometric or identity block in the main runs under both schedules, in A1 to A5, with the trigonometric block with a constant term (Tr+b), in the residual slot and in the PC2 runs, on all five test sets. Contrasts of a circuit with another circuit, the positive controls and descriptive contrasts are not included. The lower part lists every contrast with $q<0.05$. The $p$-values have a floor of $10^{-4}$ from 10,000 bootstrap replicates. In A4 the dense comparator is the A1 dense block, whose weakening did not replicate. Source: \texttt{fdr\_circuit\_contrasts.csv}.}',r'\end{table}']
open(f'{O}/tab_fdr.tex','w').write('\n'.join(L)+'\n')
print(d[d.q_bh<0.05].shape)
