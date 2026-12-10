import pandas as pd, numpy as np, pickle, json
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------- load ----------
import sys
# Reads the raw prediction CSV written by `python -m calibration run`.
CSV=sys.argv[1] if len(sys.argv)>1 else '../results/predictions/bd0b7f5fd66a.csv'
C=['EN','HI','HINGLISH','ROMAN']
M=['0.5B','1.5B','3B','7B','14B'];L=list('ABCD')
raw=pd.read_csv(CSV)
raw=raw[raw.error_status.isna()|(raw.error_status=='')]
raw=raw[raw.permutation_id==0]
df=pd.DataFrame(dict(m=raw.model_id.str.extract(r'Qwen2\.5-([0-9.]+B)')[0],qid=raw.question_id,gold=raw.gold_canonical_answer,
    cond=raw.language.map({'english':'EN','hindi':'HI','hinglish':'HINGLISH','romanized_hindi':'ROMAN'}),pred=raw.predicted_canonical_answer,
    correct=raw.correct.astype(str).str.lower()=='true',conf=raw.confidence,pA=raw.p_a,pB=raw.p_b,pC=raw.p_c,pD=raw.p_d))
# keep only questions scored for every model and condition
full=df.groupby('qid').size();df=df[df.qid.isin(full[full==len(M)*len(C)].index)].reset_index(drop=True)
N=df.qid.nunique();H=N//2
print('questions',N)
df['gold_i']=df.gold.map({l:i for i,l in enumerate(L)});df['subject']=df.qid.str.replace('MMLU-','').str.rsplit('-',n=1).str[0]
D={(m,c):df[(df.m==m)&(df.cond==c)].sort_values('qid').reset_index(drop=True) for m in M for c in C}
PC=['pA','pB','pC','pD']
# ---------- metrics ----------
def ece(conf,corr,bins=10,adaptive=False):
    conf=np.asarray(conf);corr=np.asarray(corr,float);n=len(conf)
    if adaptive:
        return sum(len(e)/n*abs(corr[e].mean()-conf[e].mean()) for e in np.array_split(np.argsort(conf),bins) if len(e))
    b=np.minimum((conf*bins).astype(int),bins-1)
    return sum((b==k).sum()/n*abs(corr[b==k].mean()-conf[b==k].mean()) for k in range(bins) if (b==k).any())
def brier(P,gi):return ((P-np.eye(4)[gi])**2).sum(1).mean()
def nll(P,gi):return -np.log(np.clip(P[np.arange(len(gi)),gi],1e-15,1)).mean()
def auroc(conf,corr):
    corr=np.asarray(corr,bool)
    return np.nan if corr.all() or (~corr).all() else roc_auc_score(corr,conf)
def tscale(P,T):
    Z=np.log(np.clip(P,1e-15,1))/T;Z-=Z.max(1,keepdims=True);E=np.exp(Z);return E/E.sum(1,keepdims=True)
def fitT(P,gi):return minimize_scalar(lambda t:nll(tscale(P,t),gi),bounds=(0.05,20),method='bounded').x
rows=[]
for m in M:
    for c in C:
        d=D[(m,c)];P=d[PC].values;gi=d.gold_i.values
        rows.append(dict(m=m,c=c,acc=d.correct.mean(),conf=d.conf.mean(),conf_c=d.conf[d.correct].mean(),conf_w=d.conf[~d.correct].mean(),
            ece=ece(d.conf,d.correct),aece=ece(d.conf,d.correct,adaptive=True),brier=brier(P,gi),nll=nll(P,gi),auroc=auroc(d.conf,d.correct),
            ent=-(P*np.log(np.clip(P,1e-15,1))).sum(1).mean()))
R=pd.DataFrame(rows);R['over']=R.conf-R.acc
# bootstrap
rng=np.random.default_rng(0);B=2000;n=N;idxs=rng.integers(0,n,(B,n));boot={}
for m in M:
    for c in C:
        d=D[(m,c)];corr=d.correct.values;conf=d.conf.values;P=d[PC].values;gi=d.gold_i.values
        boot[(m,c)]=dict(acc=np.array([corr[i].mean() for i in idxs]),ece=np.array([ece(conf[i],corr[i]) for i in idxs]),
            auroc=np.array([auroc(conf[i],corr[i]) for i in idxs]),brier=np.array([brier(P[i],gi[i]) for i in idxs]),
            over=np.array([conf[i].mean()-corr[i].mean() for i in idxs]))
CI={}
for k,b in boot.items():
    for q in b:CI[k+(q,)]=tuple(np.nanpercentile(b[q],[2.5,97.5]))
def diffci(m,c,q,ref='EN'):
    x=boot[(m,c)][q]-boot[(m,ref)][q];return np.nanpercentile(x,[2.5,97.5])
# McNemar
def mcn(a,b):
    n10=int((a&~b).sum());n01=int((~a&b).sum());return n10,n01,stats.binomtest(n10,n10+n01,0.5).pvalue
MC={}
for m in M:
    for c1,c2 in [('EN','HI'),('EN','HINGLISH'),('EN','ROMAN'),('HI','HINGLISH'),('HI','ROMAN'),('HINGLISH','ROMAN')]:
        MC[(m,c1,c2)]=mcn(D[(m,c1)].correct.values,D[(m,c2)].correct.values)
# chance test
CH={(m,c):stats.binomtest(int(D[(m,c)].correct.sum()),N,0.25,alternative='greater').pvalue for m in M for c in C}
# TS (full EN fit) and cross-validated
TS={}
for m in M:
    Ten=fitT(D[(m,'EN')][PC].values,D[(m,'EN')].gold_i.values)
    for c in C:
        d=D[(m,c)];P=d[PC].values;gi=d.gold_i.values;Tc=fitT(P,gi)
        for tag,T in [('raw',1.0),('en',Ten),('self',Tc)]:
            Q=tscale(P,T);TS[(m,c,tag)]=dict(T=T,ece=ece(Q.max(1),Q.argmax(1)==gi),nll=nll(Q,gi),brier=brier(Q,gi))
rng=np.random.default_rng(1);cvr=[]
for m in M:
    Pen=D[(m,'EN')][PC].values;ge=D[(m,'EN')].gold_i.values
    for rep in range(200):
        pm=rng.permutation(n);tr,te=pm[:H],pm[H:];T=fitT(Pen[tr],ge[tr])
        for c in C:
            P=D[(m,c)][PC].values;gi=D[(m,c)].gold_i.values
            for tag,TT in [('raw',1.0),('cv',T)]:
                Q=tscale(P[te],TT);cvr.append(dict(m=m,c=c,tag=tag,ece=ece(Q.max(1),Q.argmax(1)==gi[te]),nll=nll(Q,gi[te]),T=TT))
CV=pd.DataFrame(cvr).groupby(['m','c','tag']).mean().reset_index()
# letter bias
LB={}
for m in M:
    for c in C:
        vc=D[(m,c)].pred.value_counts(normalize=True);LB[(m,c)]=(vc.max(),vc.idxmax(),{l:vc.get(l,0) for l in L})
# cross-lingual agreement
AG={}
for m in M:
    for c in ['HI','HINGLISH','ROMAN']:
        a=D[(m,'EN')];b=D[(m,c)];fl=a.correct.values&~b.correct.values
        AG[(m,c)]=dict(agree=(a.pred.values==b.pred.values).mean(),rho=stats.spearmanr(a.conf.values,b.conf.values)[0],flip_n=int(fl.sum()),flip_conf=b.conf.values[fl].mean(),flip_conf_en=a.conf.values[fl].mean())
# selective prediction
SP={}
for m in M:
    for c in C:
        d=D[(m,c)].sort_values('conf',ascending=False);cr=d.correct.values;cum=np.cumsum(cr)/np.arange(1,len(cr)+1)
        SP[(m,c)]=dict(top50=cr[:H].mean(),aurc=(1-cum).mean())
# high-confidence
HC={}
for m in M:
    for c in C:
        d=D[(m,c)];h=d[d.conf>=0.9];HC[(m,c)]=dict(share=len(h)/len(d),acc=h.correct.mean() if len(h) else np.nan,n=len(h))
# pattern counts
PAT={}
for m in M:
    k=sum(D[(m,c)].correct.values.astype(int) for c in C)
    PAT[m]=[int((k==j).sum()) for j in range(5)]
# lang-agnostic oracle: acc EN-correct subset
# scaling
sc={}
for c in C:
    x=np.log([0.5,1.5,3,7,14]);y=R[R.c==c].set_index('m').loc[M].ece.values;sc[c]=(stats.spearmanr(x,y)[0],np.polyfit(x,y,1)[0])
pickle.dump(dict(N=N,R=R,CI=CI,MC=MC,CH=CH,TS=TS,CV=CV,LB=LB,AG=AG,SP=SP,HC=HC,PAT=PAT,sc=sc),open('res.pkl','wb'))
# diffs
DIFF={}
for m in M:
    for c in ['HI','HINGLISH','ROMAN']:
        for q in ['acc','ece','auroc','brier']:
            v=R[(R.m==m)&(R.c==c)][q].iloc[0]-R[(R.m==m)&(R.c=='EN')][q].iloc[0];lo,hi=diffci(m,c,q);DIFF[(m,c,q)]=(v,lo,hi)
pickle.dump(DIFF,open('diff.pkl','wb'))
# ---------- figures ----------
plt.rcParams.update({'font.size':8,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False})
col={'EN':'#4c72b0','HI':'#dd8452','HINGLISH':'#55a868','ROMAN':'#c44e52'}
lab={'EN':'English','HI':'Hindi (Devanagari)','HINGLISH':'Hinglish','ROMAN':'Romanized Hindi'}
def bars(q,fn,yl,hl=None):
    fig,ax=plt.subplots(figsize=(3.45,2.5));w=0.2
    for j,c in enumerate(C):
        y=np.array([R[(R.m==m)&(R.c==c)][q].iloc[0] for m in M]);lo=np.array([CI[(m,c,q)][0] for m in M]);hi=np.array([CI[(m,c,q)][1] for m in M])
        ax.bar(np.arange(5)+(j-1.5)*w,y,w,color=col[c],label=lab[c],yerr=[y-lo,hi-y],capsize=1.5,error_kw={'lw':0.6})
    if hl is not None:ax.axhline(hl,color='k',ls='--',lw=0.7)
    ax.set_xticks(range(5));ax.set_xticklabels(M);ax.set_xlabel('Qwen2.5-Instruct size');ax.set_ylabel(yl)
    ax.legend(ncol=2,frameon=False,fontsize=6,loc='upper center',bbox_to_anchor=(0.5,1.28));fig.tight_layout();fig.savefig(fn);plt.close(fig)
bars('acc','fig_acc.pdf','Accuracy',0.25);bars('ece','fig_ece.pdf','ECE (10 bins)');bars('auroc','fig_auroc.pdf','AUROC',0.5)
fig,axs=plt.subplots(4,5,figsize=(7.0,5.6),sharex=True,sharey=True)
for i,c in enumerate(C):
    for j,m in enumerate(M):
        d=D[(m,c)];ax=axs[i,j];b=np.minimum((d.conf.values*10).astype(int),9);xs=[];ys=[];ns=[]
        for k in range(10):
            s=b==k
            if s.sum()>0:xs.append(d.conf.values[s].mean());ys.append(d.correct.values[s].mean());ns.append(s.sum())
        ax.plot([0,1],[0,1],'k--',lw=0.6);ax.plot(xs,ys,color=col[c],lw=0.7);ax.scatter(xs,ys,s=[5+x*0.5 for x in ns],color=col[c])
        ax.set_xlim(0.2,1);ax.set_ylim(0,1)
        if i==0:ax.set_title('Qwen2.5-'+m,fontsize=7)
        if j==0:ax.set_ylabel({'EN':'English','HI':'Hindi','HINGLISH':'Hinglish','ROMAN':'Roman.'}[c],fontsize=7)
        ax.text(0.04,0.86,f"ECE {R[(R.m==m)&(R.c==c)].ece.iloc[0]:.2f}",transform=ax.transAxes,fontsize=6)
fig.supxlabel('Confidence',fontsize=8);fig.supylabel('Accuracy',fontsize=8);fig.tight_layout();fig.savefig('fig_reliability.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,3.2));mk={'0.5B':'o','1.5B':'s','3B':'^','7B':'D','14B':'P'}
for _,r in R.iterrows():ax.scatter(r.acc,r.conf,color=col[r.c],marker=mk[r.m],s=26)
ax.plot([0.2,1],[0.2,1],'k--',lw=0.6);ax.set_xlabel('Accuracy');ax.set_ylabel('Mean confidence');ax.set_xlim(0.2,0.8);ax.set_ylim(0.4,1.0)
h=[Line2D([],[],color=col[c],marker='o',ls='',label=lab[c]) for c in C]+[Line2D([],[],color='gray',marker=mk[m],ls='',label=m) for m in M]
ax.legend(handles=h,fontsize=5.5,frameon=False,ncol=2,loc='lower right');fig.tight_layout();fig.savefig('fig_accconf.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,2.3));Z=np.array([[LB[(m,c)][0] for c in C] for m in M])
im=ax.imshow(Z,cmap='Reds',vmin=0.25,vmax=1);ax.set_xticks(range(4));ax.set_xticklabels(['EN','HI','HING','ROM']);ax.set_yticks(range(5));ax.set_yticklabels(M)
for i in range(5):
    for j in range(4):ax.text(j,i,f"{Z[i,j]:.2f} ({LB[(M[i],C[j])][1]})",ha='center',va='center',fontsize=5.5,color='w' if Z[i,j]>0.6 else 'k')
fig.colorbar(im,ax=ax,fraction=0.04);fig.tight_layout();fig.savefig('fig_letterbias.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.45,2.5));w=0.2
for j,c in enumerate(C):
    y=[CV[(CV.m==m)&(CV.c==c)&(CV.tag=='cv')].ece.iloc[0] for m in M];ax.bar(np.arange(5)+(j-1.5)*w,y,w,color=col[c],label=lab[c])
ax.set_xticks(range(5));ax.set_xticklabels(M);ax.set_xlabel('Qwen2.5-Instruct size');ax.set_ylabel('ECE after English-fit $T$')
ax.legend(ncol=2,frameon=False,fontsize=6,loc='upper center',bbox_to_anchor=(0.5,1.28));fig.tight_layout();fig.savefig('fig_ts.pdf');plt.close(fig)
print('done')

for k in [('0.5B','HI'),('0.5B','ROMAN'),('1.5B','ROMAN'),('1.5B','HI'),('0.5B','HINGLISH')]:print(k,CI[k+('auroc',)],CI[k+('acc',)])
