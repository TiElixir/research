"""Scalar temperature scaling fitted only on declared calibration logits."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

def fit_temperature(logits, labels, split_name="calibration"):
    x=np.asarray(logits,float); y=np.asarray(labels,int)
    if x.ndim!=2 or x.shape[1]!=4 or len(x)!=len(y): raise ValueError("calibration logits must be N x 4")
    if split_name.lower() in {"evaluation","eval","test","test_split"}: raise ValueError("temperature must be fitted on a designated calibration split")
    def nll(log_t):
        z=x/np.exp(log_t); return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y]))
    result=minimize_scalar(nll,bounds=(-5,5),method="bounded")
    return {"temperature":float(np.exp(result.x)),"calibration_split":split_name,"nll":float(result.fun),"success":bool(result.success),"method":"bounded scalar NLL minimization"}

def apply_temperature(logits, temperature):
    x=np.asarray(logits,float)/float(temperature); x-=x.max(axis=1,keepdims=True); p=np.exp(x); return p/p.sum(axis=1,keepdims=True)
