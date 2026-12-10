"""Classification and calibration metrics for four-way choice probabilities."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score

def evaluate(probabilities, gold_indices, bins=10, adaptive_bins=10):
    p=np.asarray(probabilities,dtype=float); y=np.asarray(gold_indices,dtype=int)
    if p.ndim!=2 or p.shape[1]!=4 or len(p)!=len(y): raise ValueError("probabilities must be N x 4 and align with labels")
    if len(y)==0: raise ValueError("no predictions")
    if np.any(y<0) or np.any(y>3) or np.any(p<0) or not np.all(np.isfinite(p)): raise ValueError("invalid labels/probabilities")
    p=p/np.maximum(p.sum(axis=1,keepdims=True),1e-15); pred=p.argmax(axis=1); correct=pred==y; conf=p.max(axis=1)
    def ece(edges):
        value=0.
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
            if mask.any(): value+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
        return float(value)
    order=np.sort(conf); adaptive=np.r_[0.,np.quantile(order,np.linspace(0,1,adaptive_bins+1)[1:-1]),1.00000001]
    one=np.eye(4)[y]
    try: auc=float(roc_auc_score(correct.astype(int),conf)) if len(np.unique(correct))==2 else None
    except ValueError: auc=None
    return {"n":len(y),"accuracy":float(correct.mean()),"ece":ece(np.linspace(0,1,bins+1)),"adaptive_ece":ece(adaptive),"brier":float(np.mean(np.sum((p-one)**2,axis=1))),"nll":float(-np.mean(np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)))),"auroc_correctness":auc,"correct_count":int(correct.sum()),"incorrect_count":int((~correct).sum())}

def mcnemar_paired(correct_a,correct_b):
    from scipy.stats import binomtest
    a=np.asarray(correct_a,dtype=bool); b=np.asarray(correct_b,dtype=bool)
    if a.shape!=b.shape: raise ValueError("paired arrays must have same shape")
    n10=int(np.sum(a&~b)); n01=int(np.sum(~a&b)); n=n10+n01
    return {"discordant_a_only":n10,"discordant_b_only":n01,"p_value":float(binomtest(min(n10,n01),n,p=.5).pvalue) if n else 1.0}
