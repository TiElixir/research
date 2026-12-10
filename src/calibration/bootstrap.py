"""Question-level bootstrap, keeping repeated observations grouped."""
import numpy as np

def grouped_bootstrap(question_ids, values, statistic, iterations=2000, seed=1729):
    ids=np.asarray(question_ids); vals=np.asarray(values); unique=np.unique(ids)
    if len(unique)==0: raise ValueError("no questions")
    groups={q:np.flatnonzero(ids==q) for q in unique}; rng=np.random.default_rng(seed); draws=[]
    for _ in range(iterations):
        sampled=rng.choice(unique,size=len(unique),replace=True)
        idx=np.concatenate([groups[q] for q in sampled]); draws.append(statistic(vals[idx]))
    return {"estimate":float(statistic(vals)),"ci95":[float(np.quantile(draws,.025)),float(np.quantile(draws,.975))],"iterations":iterations,"seed":seed,"unit":"question"}
