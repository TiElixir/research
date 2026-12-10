import pickle, numpy as np
r=pickle.load(open('res.pkl','rb'));DIFF=pickle.load(open('diff.pkl','rb'))
N=r['N'];R=r['R'];CI=r['CI'];MC=r['MC'];CV=r['CV'];HC=r['HC'];SP=r['SP'];AG=r['AG'];LB=r['LB']
M=['0.5B','1.5B','3B','7B','14B'];C=['EN','HI','HINGLISH','ROMAN']
cn={'EN':'English','HI':'Hindi','HINGLISH':'Hinglish','ROMAN':'Roman.'}
g=lambda m,c,q:R[(R.m==m)&(R.c==c)][q].iloc[0]
def pf(p): return '$<$0.001' if p<0.001 else f'{p:.3f}'
# Table 1 main
o=[r'\begin{table*}[t]\centering\caption{Main results on '+str(N)+r' MMLU questions (accuracy, mean confidence, ECE with 10 equal-width bins, Brier score, NLL, AUROC of confidence for separating correct from incorrect answers). Brackets give 95\% bootstrap intervals (2{,}000 resamples over questions). Chance accuracy is 0.25. Models are Qwen2.5-Instruct; 7B and 14B are 4-bit NF4 quantized.}\label{tab:main}',
r'\small\setlength{\tabcolsep}{4pt}\begin{tabular}{llccccccc}\toprule Model & Input & Acc. & Conf. & ECE & Brier & NLL & AUROC & Acc.$-$chance $p$ \\\midrule']
for m in M:
    for i,c in enumerate(C):
        a=g(m,c,'acc');ca=CI[(m,c,'acc')];e=g(m,c,'ece');ce=CI[(m,c,'ece')];au=g(m,c,'auroc');cau=CI[(m,c,'auroc')]
        pc=r['CH'][(m,c)]
        lead=f'Qwen2.5-{m}' if i==0 else ''
        o.append(f"{lead} & {cn[c]} & {a:.3f} [{ca[0]:.3f}, {ca[1]:.3f}] & {g(m,c,'conf'):.3f} & {e:.3f} [{ce[0]:.3f}, {ce[1]:.3f}] & {g(m,c,'brier'):.3f} & {g(m,c,'nll'):.2f} & {au:.3f} [{cau[0]:.3f}, {cau[1]:.3f}] & {pf(pc)} \\\\")
    if m!='14B':o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\end{table*}')
open('t_main.tex','w').write('\n'.join(o))
# Table 2 diffs vs EN
o=[r'\begin{table*}[t]\centering\caption{Paired differences from English (condition minus English) with 95\% bootstrap intervals resampling questions jointly across conditions. Intervals excluding zero are in bold.}\label{tab:diff}\small\setlength{\tabcolsep}{3pt}',
r'\begin{tabular}{llccc}\toprule Model & Input & $\Delta$Acc. (pp) & $\Delta$ECE & $\Delta$AUROC \\\midrule']
def fm(v,lo,hi,s=1,d=3):
    t=f'{v*s:+.{d}f} [{lo*s:+.{d}f}, {hi*s:+.{d}f}]' if True else ''
    return (r'\textbf{'+t+'}') if (lo>0 or hi<0) else t
for m in M:
    for i,c in enumerate(['HI','HINGLISH','ROMAN']):
        a=DIFF[(m,c,'acc')];e=DIFF[(m,c,'ece')];u=DIFF[(m,c,'auroc')]
        lead=m if i==0 else ''
        o.append(f"{lead} & {cn[c]} & {fm(*a,s=100,d=1)} & {fm(*e)} & {fm(*u)} \\\\")
    if m!='14B':o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\end{table*}')
open('t_diff.tex','w').write('\n'.join(o))
# Table 3 McNemar
pairs=[('EN','HI'),('EN','HINGLISH'),('EN','ROMAN'),('HI','HINGLISH'),('HI','ROMAN'),('HINGLISH','ROMAN')]
o=[r'\begin{table*}[t]\centering\caption{Exact McNemar tests on paired correctness (two-sided $p$). Each cell shows the counts $(n_{10}, n_{01})$: questions answered correctly only in the first, respectively only in the second, input form, followed by $p$. With 30 tests, a Bonferroni-corrected threshold is $0.05/30\approx0.0017$.}\label{tab:mcn}\small',
r'\begin{tabular}{lcccccc}\toprule Model & EN vs HI & EN vs Hing. & EN vs Roman. & HI vs Hing. & HI vs Roman. & Hing. vs Roman. \\\midrule']
for m in M:
    cells=[]
    for a,b in pairs:
        n10,n01,p=MC[(m,a,b)];cells.append(f'({n10},{n01}), {pf(p)}')
    o.append(f"{m} & "+' & '.join(cells)+r' \\')
o.append(r'\bottomrule\end{tabular}\end{table*}')
open('t_mcn.tex','w').write('\n'.join(o))
# Table 4 temperature scaling CV
o=[r'\begin{table}[t]\centering\caption{Effect of a single temperature $T$ fitted on a random half of the English questions and evaluated on the other half, for every input form (mean of 200 random splits). The fitted $T$ is the same for all input forms of a model.}\label{tab:ts}\footnotesize\setlength{\tabcolsep}{3pt}',
r'\begin{tabular}{llcccc}\toprule Model ($T$) & Input & ECE raw & ECE scaled & NLL raw & NLL scaled \\\midrule']
def cv(m,c,t,q):
    return CV[(CV.m==m)&(CV.c==c)&(CV.tag==t)][q].iloc[0]
for m in M:
    T=cv(m,'EN','cv','T')
    for i,c in enumerate(C):
        lead=f'{m} ({T:.2f})' if i==0 else ''
        o.append(f"{lead} & {cn[c]} & {cv(m,c,'raw','ece'):.3f} & {cv(m,c,'cv','ece'):.3f} & {cv(m,c,'raw','nll'):.2f} & {cv(m,c,'cv','nll'):.2f} \\\\")
    if m!='14B':o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\end{table}')
open('t_ts.tex','w').write('\n'.join(o))
# Table 5 high-confidence & selective
o=[r'\begin{table}[t]\centering\caption{Practical reliability of confidence. \emph{$\geq$0.9 share} is the fraction of questions on which the model reports confidence $\ge 0.9$, and \emph{Acc.@$\geq$0.9} is accuracy on those questions. \emph{Top-50\%} is accuracy on the 50\% most confident answers, and AURC is the area under the risk--coverage curve (lower is better).}\label{tab:hc}\footnotesize\setlength{\tabcolsep}{2.5pt}',
r'\begin{tabular}{llcccc}\toprule Model & Input & $\geq$0.9 share & Acc.@$\geq$0.9 & Top-50\% & AURC \\\midrule']
for m in M:
    for i,c in enumerate(C):
        h=HC[(m,c)];s=SP[(m,c)];lead=m if i==0 else ''
        acc='--' if h['n']==0 else f"{h['acc']:.3f}"
        if 0<h['n']<20: acc+=f"$^\\dagger$"
        o.append(f"{lead} & {cn[c]} & {h['share']:.3f} & {acc} & {s['top50']:.3f} & {s['aurc']:.3f} \\\\")
    if m!='14B':o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\\[2pt]{\footnotesize $^\dagger$ fewer than 20 questions.}\end{table}')
open('t_hc.tex','w').write('\n'.join(o))
# Table 6 flips
o=[r'\begin{table}[t]\centering\caption{Questions answered correctly in English but incorrectly in another input form (\emph{flips}). Conf.\ EN and Conf.\ other are mean confidences on those questions; Spearman $\rho$ is the rank correlation between English and other-form confidence over all '+str(N)+r' questions.}\label{tab:flip}\footnotesize\setlength{\tabcolsep}{2.5pt}',
r'\begin{tabular}{llcccc}\toprule Model & Input & Flips & Conf.\ EN & Conf.\ other & $\rho$ \\\midrule']
for m in M:
    for i,c in enumerate(['HI','HINGLISH','ROMAN']):
        a=AG[(m,c)];lead=m if i==0 else ''
        o.append(f"{lead} & {cn[c]} & {a['flip_n']} & {a['flip_conf_en']:.3f} & {a['flip_conf']:.3f} & {a['rho']:.2f} \\\\")
    if m!='14B':o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\end{table}')
open('t_flip.tex','w').write('\n'.join(o))
print('ok')

# Appendix: oracle per-form temperatures (in-sample)
TS=r['TS']
o=[r'\begin{table}[h]\centering\caption{Oracle temperature fitted separately on each input form (in-sample, so an optimistic bound). $T=20$ is the upper limit of the search range: the fit prefers a nearly uniform distribution, so the resulting ECE is trivially close to zero and uninformative (marked $^*$).}\label{tab:oracle}\footnotesize\setlength{\tabcolsep}{4pt}',
r'\begin{tabular}{lcccc}\toprule Model & English & Hindi & Hinglish & Roman. \\\midrule']
for m in M:
    cells=[]
    for c in C:
        t=TS[(m,c,'self')];star='$^*$' if t['T']>19.99 else ''
        cells.append(f"{t['T']:.2f}{star} ({t['ece']:.3f})")
    o.append(f"{m} & "+' & '.join(cells)+r' \\')
o.append(r'\bottomrule\end{tabular}\\[2pt]{\footnotesize Entries: $T$ (in-sample ECE after scaling).}\end{table}')
open('t_oracle.tex','w').write('\n'.join(o))
print('oracle ok')
