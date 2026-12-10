"""Compare the main run (system message in the same language as the question) with the
English-system-message run on the same questions, models and conditions.

Usage: python compare_system.py MAIN.csv ENGLISH_SYSTEM.csv
Writes t_sys.tex and prints the checks used in the paper."""
import sys, pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

M = ['0.5B', '1.5B', '3B', '7B', '14B']
LANG = {'english': 'EN', 'hindi': 'HI', 'hinglish': 'HINGLISH', 'romanized_hindi': 'ROMAN'}
CN = {'HI': 'Hindi', 'HINGLISH': 'Hinglish', 'ROMAN': 'Roman.'}

def load(path):
    d = pd.read_csv(path)
    d = d[d.error_status.isna() | (d.error_status == '')]
    d = d[d.permutation_id == 0]
    d['m'] = d.model_id.str.extract(r'Qwen2\.5-([0-9.]+B)')[0]
    d['c'] = d.language.map(LANG)
    d['ok'] = d.correct.astype(str).str.lower() == 'true'
    return d.set_index(['m', 'c', 'question_id']).sort_index()

def ece(conf, corr, bins=10):
    conf = np.asarray(conf); corr = np.asarray(corr, float)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return sum((b == k).mean() * abs(corr[b == k].mean() - conf[b == k].mean()) for k in range(bins) if (b == k).any())

def auroc(conf, corr):
    corr = np.asarray(corr, bool)
    return np.nan if corr.all() or (~corr).all() else roc_auc_score(corr, conf)

A = load(sys.argv[1]); B = load(sys.argv[2])
common = A.index.intersection(B.index)
A = A.loc[common]; B = B.loc[common]
qs = sorted(common.get_level_values('question_id').unique())
print('common questions', len(qs))

# English prompts are identical in both runs, so English predictions must agree.
en = common[common.get_level_values('c') == 'EN']
same_prompt = (A.loc[en, 'prompt'] == B.loc[en, 'prompt']).all()
same_pred = (A.loc[en, 'predicted_label'] == B.loc[en, 'predicted_label']).mean()
max_dconf = (A.loc[en, 'confidence'] - B.loc[en, 'confidence']).abs().max()
print(f'English: identical prompts={same_prompt}, same prediction share={same_pred:.4f}, max |dconf|={max_dconf:.2e}')

rng = np.random.default_rng(2); NB = 2000; n = len(qs); idx = rng.integers(0, n, (NB, n))
rows = []
for m in M:
    for c in ['HI', 'HINGLISH', 'ROMAN']:
        a = A.loc[(m, c)].loc[qs]; b = B.loc[(m, c)].loc[qs]
        ca, cb = a.ok.values, b.ok.values; fa, fb = a.confidence.values, b.confidence.values
        n10 = int((ca & ~cb).sum()); n01 = int((~ca & cb).sum())
        p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        dacc = ca.mean() - cb.mean(); dece = ece(fa, ca) - ece(fb, cb)
        bd = np.array([ece(fa[i], ca[i]) - ece(fb[i], cb[i]) for i in idx])
        lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append(dict(m=m, c=c, acc_tr=ca.mean(), acc_en=cb.mean(), dacc=dacc, n10=n10, n01=n01, p=p,
                         ece_tr=ece(fa, ca), ece_en=ece(fb, cb), dece=dece, dece_lo=lo, dece_hi=hi,
                         auc_tr=auroc(fa, ca), auc_en=auroc(fb, cb), agree=(a.predicted_label.values == b.predicted_label.values).mean()))
S = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(S.round(3).to_string())
pickle.dump(dict(S=S, n=n, same_prompt=same_prompt, same_pred=same_pred, max_dconf=max_dconf), open('sys.pkl', 'wb'))

def pf(p): return '$<$0.001' if p < 0.001 else f'{p:.3f}'
o = [r'\begin{table*}[t]\centering\caption{Effect of the system-message language on the '+str(n)+r' questions. \emph{Own} is the main setup (system message in the same language as the question); \emph{Eng.} keeps the default English system message of Qwen2.5. $\Delta$ is own minus English; the McNemar test compares paired correctness. ECE intervals are 95\% paired bootstrap intervals.}\label{tab:sys}\small\setlength{\tabcolsep}{5pt}',
     r'\begin{tabular}{llccccc}\toprule Model & Input & Acc.\ own / Eng. & $p$ & ECE own / Eng. & $\Delta$ECE [95\% CI] & Same pred. \\\midrule']
for m in M:
    for i, c in enumerate(['HI', 'HINGLISH', 'ROMAN']):
        r = S[(S.m == m) & (S.c == c)].iloc[0]; lead = m if i == 0 else ''
        o.append(f"{lead} & {CN[c]} & {r.acc_tr:.3f} / {r.acc_en:.3f} & {pf(r.p)} & {r.ece_tr:.3f} / {r.ece_en:.3f} & {r.dece:+.3f} [{r.dece_lo:+.3f}, {r.dece_hi:+.3f}] & {r.agree:.2f} \\\\")
    if m != '14B': o.append(r'\midrule')
o.append(r'\bottomrule\end{tabular}\end{table*}')
open('t_sys.tex', 'w').write('\n'.join(o))
print('t_sys ok')
