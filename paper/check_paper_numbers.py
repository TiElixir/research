"""Recompute every number quoted in the prose of paper.tex and compare it with
the value written there. Run from this folder after all.py and compare_system.py.
Each line: OK/FAIL, the claim, the value in the paper, the value from the data."""
import pickle, json, sys
import numpy as np, pandas as pd

r = pickle.load(open('res.pkl', 'rb')); D = pickle.load(open('diff.pkl', 'rb')); S = pickle.load(open('sys.pkl', 'rb'))['S']
R = r['R'].set_index(['m', 'c']); M = ['0.5B', '1.5B', '3B', '7B', '14B']; NE = ['HI', 'HINGLISH', 'ROMAN']; BIG = M[1:]
g = lambda m, c, q: R.loc[(m, c), q]
CV = r['CV'].set_index(['m', 'c', 'tag'])
fails = 0
def chk(name, paper, value, nd):
    global fails
    ok = all(round(float(v), nd) == float(p) for p, v in zip(np.atleast_1d(paper), np.atleast_1d(value)))
    fails += not ok
    print(('OK  ' if ok else 'FAIL'), name, list(np.atleast_1d(paper)), [round(float(v), nd + 2) for v in np.atleast_1d(value)])
rng = lambda xs, nd: (round(min(xs), nd), round(max(xs), nd))

chk('N questions', 600, r['N'], 0)
# abstract / accuracy
chk('Hinglish acc drop pp min-max', [7, 19], rng([-100 * D[(m, 'HINGLISH', 'acc')][0] for m in M], 0), 0)
chk('Hindi acc drop pp', [15, 27], rng([-100 * D[(m, 'HI', 'acc')][0] for m in M], 0), 0)
chk('Roman acc drop pp', [15, 31], rng([-100 * D[(m, 'ROMAN', 'acc')][0] for m in M], 0), 0)
for c, p in [('EN', [0.21, 0.29]), ('HI', [0.40, 0.48]), ('ROMAN', [0.48, 0.64]), ('HINGLISH', [0.29, 0.41])]:
    chk(f'ECE range 1.5B+ {c}', p, rng([g(m, c, 'ece') for m in BIG], 2), 2)
chk('14B HI share>=0.9 %', 80.8, 100 * r['HC'][('14B', 'HI')]['share'], 1)
chk('14B HI acc@0.9 %', 54.8, 100 * r['HC'][('14B', 'HI')]['acc'], 1)
chk('14B AUROC EN/HI/HING (2dp)', [0.81, 0.68, 0.79], [g('14B', 'EN', 'auroc'), g('14B', 'HI', 'auroc'), g('14B', 'HINGLISH', 'auroc')], 2)
chk('1.5B ROMAN top letter %', 99.8, 100 * r['LB'][('1.5B', 'ROMAN')][0], 1)
chk('ECE within 0.005 of overconf', 0.005, (R.ece - R.over).max(), 3)
chk('ECE vs equal-mass within 0.012', 0.012, (R.ece - R.aece).abs().max(), 3)
# setup
chk('acc EN 0.5B/14B', [0.423, 0.753], [g('0.5B', 'EN', 'acc'), g('14B', 'EN', 'acc')], 3)
chk('0.5B EN-HING McNemar p', 0.001, r['MC'][('0.5B', 'EN', 'HINGLISH')][2], 3)
chk('max p of other 14 EN-vs-X', 0.000, max(v[2] for k, v in r['MC'].items() if k[1] == 'EN' and k != ('0.5B', 'EN', 'HINGLISH')), 3)
chk('HI-HING p 0.5B,1.5B', [0.002, 0.006], [r['MC'][('0.5B', 'HI', 'HINGLISH')][2], r['MC'][('1.5B', 'HI', 'HINGLISH')][2]], 3)
chk('HI-HING p 3B+ <0.001', 0.000, max(r['MC'][(m, 'HI', 'HINGLISH')][2] for m in ['3B', '7B', '14B']), 3)
chk('HI-ROM p min/max 0.5B-7B', [0.09, 1.0], rng([r['MC'][(m, 'HI', 'ROMAN')][2] for m in M[:4]], 2), 2)
chk('HI-ROM 14B p', 0.005, r['MC'][('14B', 'HI', 'ROMAN')][2], 3)
chk('chance acc 0.5B HI/ROM, 1.5B ROM/HI', [0.272, 0.270, 0.272, 0.308], [g('0.5B', 'HI', 'acc'), g('0.5B', 'ROMAN', 'acc'), g('1.5B', 'ROMAN', 'acc'), g('1.5B', 'HI', 'acc')], 3)
chk('chance p', [0.12, 0.14, 0.12], [r['CH'][('0.5B', 'HI')], r['CH'][('0.5B', 'ROMAN')], r['CH'][('1.5B', 'ROMAN')]], 2)
chk('1.5B HI chance p <0.001', 0.001, r['CH'][('1.5B', 'HI')], 3)
chk('all four right', [20, 28, 51, 131, 184], [r['PAT'][m][4] for m in M], 0)
chk('all four wrong', [167, 153, 92, 104, 96], [r['PAT'][m][0] for m in M], 0)
# calibration
chk('EN ECE range', [0.17, 0.29], rng([g(m, 'EN', 'ece') for m in M], 2), 2)
chk('EN overconf', [0.17, 0.21, 0.29, 0.25, 0.22], [g(m, 'EN', 'over') for m in M], 2)
chk('Hinglish ECE 1.5B..14B', [0.40, 0.41, 0.34, 0.29], [g(m, 'HINGLISH', 'ece') for m in BIG], 2)
for c, p in [('HI', [0.18, 0.23]), ('ROMAN', [0.20, 0.43]), ('HINGLISH', [0.07, 0.18])]:
    chk(f'dECE range 1.5B+ {c}', p, rng([D[(m, c, 'ece')][0] for m in BIG], 2), 2)
chk('all 1.5B+ dECE lo > 0', 1, all(D[(m, c, 'ece')][1] > 0 for m in BIG for c in NE), 0)
chk('0.5B ECE HI/HING/ROM/EN', [0.11, 0.12, 0.14, 0.17], [g('0.5B', c, 'ece') for c in ['HI', 'HINGLISH', 'ROMAN', 'EN']], 2)
chk('0.5B HI dECE and CI', [-0.062, -0.111, -0.010], D[('0.5B', 'HI', 'ece')], 3)
chk('0.5B conf EN, non-EN min/max', [0.59, 0.38, 0.47], [g('0.5B', 'EN', 'conf'), *rng([g('0.5B', c, 'conf') for c in NE], 2)], 2)
chk('no underconfident cell', 1, (R.over > 0).all(), 0)
chk('14B acc EN->HI, conf', [0.753, 0.508, 0.970, 0.938], [g('14B', 'EN', 'acc'), g('14B', 'HI', 'acc'), g('14B', 'EN', 'conf'), g('14B', 'HI', 'conf')], 3)
# discrimination
chk('EN AUROC 0.5B,14B', [0.672, 0.813], [g('0.5B', 'EN', 'auroc'), g('14B', 'EN', 'auroc')], 3)
chk('EN AUROC monotone', 1, all(np.diff([g(m, 'EN', 'auroc') for m in M]) > 0), 0)
for (m, c), (v, lo, hi) in {('0.5B', 'HI'): (0.543, 0.491, 0.593), ('0.5B', 'ROMAN'): (0.532, 0.478, 0.584), ('1.5B', 'HI'): (0.539, 0.487, 0.588), ('1.5B', 'ROMAN'): (0.555, 0.501, 0.607)}.items():
    chk(f'AUROC CI {m} {c}', [v, lo, hi], [g(m, c, 'auroc'), *r['CI'][(m, c, 'auroc')]], 3)
chk('14B AUROC HI/ROM/HING', [0.678, 0.680, 0.794], [g('14B', c, 'auroc') for c in ['HI', 'ROMAN', 'HINGLISH']], 3)
chk('14B HING dAUROC CI', [-0.019, -0.062, 0.023], D[('14B', 'HINGLISH', 'auroc')], 3)
chk('7B HING AUROC vs EN', [0.762, 0.811], [g('7B', 'HINGLISH', 'auroc'), g('7B', 'EN', 'auroc')], 3)
chk('7B HING dAUROC hi<0', 1, D[('7B', 'HINGLISH', 'auroc')][2] < 0, 0)
chk('HI/ROM AUROC 7B,14B range', [0.65, 0.68], rng([g(m, c, 'auroc') for m in ['7B', '14B'] for c in ['HI', 'ROMAN']], 2), 2)
chk('14B top50 EN/HING/HI/ROM %', [92.3, 88.3, 65.3, 57.7], [100 * r['SP'][('14B', c)]['top50'] for c in ['EN', 'HINGLISH', 'HI', 'ROMAN']], 1)
chk('14B AURC', [0.094, 0.144, 0.335, 0.393], [r['SP'][('14B', c)]['aurc'] for c in ['EN', 'HINGLISH', 'HI', 'ROMAN']], 3)
# flips
A = r['AG']
chk('14B flips HI/ROM/HING', [169, 208, 68], [A[('14B', c)]['flip_n'] for c in ['HI', 'ROMAN', 'HINGLISH']], 0)
chk('14B flip conf EN HI/ROM', [0.976, 0.982], [A[('14B', c)]['flip_conf_en'] for c in ['HI', 'ROMAN']], 3)
chk('14B flip conf other HI/ROM', [0.928, 0.915], [A[('14B', c)]['flip_conf'] for c in ['HI', 'ROMAN']], 3)
chk('7B flip conf other HI/ROM', [0.896, 0.900], [A[('7B', c)]['flip_conf'] for c in ['HI', 'ROMAN']], 3)
chk('1.5B ROM flips, conf other/EN', [239, 0.917, 0.830], [A[('1.5B', 'ROMAN')]['flip_n'], A[('1.5B', 'ROMAN')]['flip_conf'], A[('1.5B', 'ROMAN')]['flip_conf_en']], 3)
chk('rho HING 3B/7B/14B', [0.53, 0.66, 0.70], [A[(m, 'HINGLISH')]['rho'] for m in ['3B', '7B', '14B']], 2)
chk('rho HI 3B/7B/14B', [0.28, 0.23, 0.43], [A[(m, 'HI')]['rho'] for m in ['3B', '7B', '14B']], 2)
chk('rho ROM 3B/7B/14B', [0.17, 0.27, 0.40], [A[(m, 'ROMAN')]['rho'] for m in ['3B', '7B', '14B']], 2)
chk('rho small models range', [-0.09, 0.33], rng([A[(m, c)]['rho'] for m in ['0.5B', '1.5B'] for c in NE], 2), 2)
H = r['HC']
chk('14B >=0.9 share/acc EN', [91.3, 79.2], [100 * H[('14B', 'EN')]['share'], 100 * H[('14B', 'EN')]['acc']], 1)
chk('14B >=0.9 share/acc HING', [90.7, 71.3], [100 * H[('14B', 'HINGLISH')]['share'], 100 * H[('14B', 'HINGLISH')]['acc']], 1)
chk('14B >=0.9 share/acc ROM', [75.8, 49.7], [100 * H[('14B', 'ROMAN')]['share'], 100 * H[('14B', 'ROMAN')]['acc']], 1)
chk('14B wrong at 0.9 HI/ROM %', [45, 50], [100 - 100 * H[('14B', 'HI')]['acc'], 100 - 100 * H[('14B', 'ROMAN')]['acc']], 0)
# letters
L = r['LB']
chk('EN top letter range %', [30.5, 42.5], rng([100 * L[(m, 'EN')][0] for m in M], 1), 1)
chk('top letter 0.5B HI/HING/ROM, 1.5B HING %', [49, 45.5, 72, 75], [100 * L[('0.5B', 'HI')][0], 100 * L[('0.5B', 'HINGLISH')][0], round(100 * L[('0.5B', 'ROMAN')][0]), round(100 * L[('1.5B', 'HINGLISH')][0])], 1)
chk('letters D,D,B,D,D', 1, [L[k][1] for k in [('0.5B', 'HI'), ('0.5B', 'HINGLISH'), ('0.5B', 'ROMAN'), ('1.5B', 'HINGLISH'), ('1.5B', 'ROMAN')]] == list('DDBDD'), 0)
chk('3B+ max top letter <= 47%', 47, round(100 * max(L[(m, c)][0] for m in ['3B', '7B', '14B'] for c in ['EN', *NE])), 0)
chk('1.5B ROM conf, ECE', [0.911, 0.639], [g('1.5B', 'ROMAN', 'conf'), g('1.5B', 'ROMAN', 'ece')], 3)
chk('1.5B ROM share>=0.9, acc@0.9 %', [75.2, 28.2], [100 * H[('1.5B', 'ROMAN')]['share'], 100 * H[('1.5B', 'ROMAN')]['acc']], 1)
chk('1.5B ROM ECE is max', 1, R.ece.idxmax() == ('1.5B', 'ROMAN'), 0)
# size
chk('EN ECE by size', [0.171, 0.214, 0.292, 0.254, 0.219], [g(m, 'EN', 'ece') for m in M], 3)
chk('HI ECE by size', [0.109, 0.403, 0.471, 0.484, 0.430], [g(m, 'HI', 'ece') for m in M], 3)
chk('HI spearman', 0.7, r['sc']['HI'][0], 1)
chk('ROM ECE by size', [0.143, 0.639, 0.494, 0.496, 0.479], [g(m, 'ROMAN', 'ece') for m in M], 3)
chk('HING dECE 3B/7B/14B', [0.115, 0.091, 0.072], [D[(m, 'HINGLISH', 'ece')][0] for m in ['3B', '7B', '14B']], 3)
chk('HING AUROC 0.5B/14B', [0.572, 0.794], [g('0.5B', 'HINGLISH', 'auroc'), g('14B', 'HINGLISH', 'auroc')], 3)
# temperature
T = r['TS']
chk('EN T full fit', [2.3, 2.6, 6.0, 6.0, 6.0], [T[(m, 'EN', 'en')]['T'] for m in M], 1)
cv = lambda m, c, t='cv': CV.loc[(m, c, t), 'ece']
chk('14B raw->scaled HI/ROM/HING, EN scaled', [0.431, 0.182, 0.479, 0.162, 0.293, 0.109, 0.060], [cv('14B', 'HI', 'raw'), cv('14B', 'HI'), cv('14B', 'ROMAN', 'raw'), cv('14B', 'ROMAN'), cv('14B', 'HINGLISH', 'raw'), cv('14B', 'HINGLISH'), cv('14B', 'EN')], 3)
chk('7B scaled EN/HING/HI/ROM', [0.065, 0.107, 0.150, 0.173], [cv('7B', c) for c in ['EN', 'HINGLISH', 'HI', 'ROMAN']], 3)
chk('3B scaled EN, others range', [0.065, 0.075, 0.099], [cv('3B', 'EN'), *rng([cv('3B', c) for c in NE], 3)], 3)
chk('1.5B ROM scaled', 0.312, cv('1.5B', 'ROMAN'), 3)
chk('14B NLL scaled HI/EN', [1.30, 0.69], [CV.loc[('14B', 'HI', 'cv'), 'nll'], CV.loc[('14B', 'EN', 'cv'), 'nll']], 2)
chk('oracle T HI 3B+', [10.1, 11.4], rng([T[(m, 'HI', 'self')]['T'] for m in ['3B', '7B', '14B']], 1), 1)
chk('oracle T ROM 3B+', [10.5, 11.7], rng([T[(m, 'ROMAN', 'self')]['T'] for m in ['3B', '7B', '14B']], 1), 1)
chk('oracle T HING 3B+', [7.4, 8.0], rng([T[(m, 'HINGLISH', 'self')]['T'] for m in ['3B', '7B', '14B']], 1), 1)
chk('oracle T EN 3B+', [6.0, 6.0], rng([T[(m, 'EN', 'self')]['T'] for m in ['3B', '7B', '14B']], 1), 1)
# discussion
chk('HING ECE gap 1.5B-14B range', [0.07, 0.18], rng([D[(m, 'HINGLISH', 'ece')][0] for m in BIG], 2), 2)
# system-message comparison
s = S.set_index(['m', 'c'])
big3 = s.loc[['3B', '7B', '14B']]
chk('3B+ min McNemar p', 0.085, big3.p.min(), 3)
chk('3B+ max |dECE| <= 0.02', 0.02, big3.dece.abs().max(), 2)
chk('3B+ intervals excluding zero', 1, ((big3.dece_lo > 0) | (big3.dece_hi < 0)).sum(), 0)
chk('14B HING dECE CI', [0.019, 0.003, 0.038], s.loc[('14B', 'HINGLISH'), ['dece', 'dece_lo', 'dece_hi']].values, 3)
chk('3B+ agreement range %', [63, 92], rng([100 * x for x in big3.agree], 0), 0)
small = s.loc[['0.5B', '1.5B']]
chk('small min McNemar p', 0.076, small.p.min(), 3)
chk('0.5B dECE range (abs)', [0.05, 0.08], rng([-x for x in s.loc['0.5B'].dece], 2), 2)
chk('0.5B all exclude zero', 1, (s.loc['0.5B'].dece_hi < 0).all(), 0)
chk('0.5B ECE with English system HI/HING/ROM', [0.19, 0.17, 0.22], [s.loc[('0.5B', c), 'ece_en'] for c in NE], 2)
chk('1.5B dECE HING/ROM', [0.068, 0.116], [s.loc[('1.5B', 'HINGLISH'), 'dece'], s.loc[('1.5B', 'ROMAN'), 'dece']], 3)
chk('1.5B ROM agreement %', 99.3, 100 * s.loc[('1.5B', 'ROMAN'), 'agree'], 1)
# raw-file facts
df = pd.read_csv(sys.argv[1])
s0 = df[(df.language == 'english') & (df.model_id == df.model_id.iloc[0])]
gd = s0.gold_canonical_answer.value_counts(normalize=True)
chk('gold D/B/C/A %', [27.2, 25.7, 24.2, 23.0], [100 * gd[k] for k in 'DBCA'], 1)
sub = s0.question_id.str.replace('MMLU-', '').str.rsplit('-', n=1).str[0].value_counts()
chk('subjects, min, max per subject', [57, 10, 15], [len(sub), sub.min(), sub.max()], 0)
chk('rows, errors', [12000, 0], [len(df), df.error_status.notna().sum()], 0)
pt = df[df.model_id == df.model_id.iloc[0]].groupby('language').prompt_tokens
chk('mean prompt tokens EN/HING/ROM/HI', [147, 178, 236, 486], [pt.mean()[l] for l in ['english', 'hinglish', 'romanized_hindi', 'hindi']], 0)
cand = df.prompt.str.len()  # placeholder to keep df alive
lens = [max(json.loads(x)) for x in []]
chk('longest prompt tokens', 2570, df.prompt_tokens.max(), 0)
cs = np.array(df.candidate_scores.map(json.loads).tolist()); lm = np.log(np.exp(cs).sum(1))
chk('log mass median / 95th', [-17, -12], np.percentile(lm, [50, 95]), 0)
print('\nFAILED:', fails)
