"""Research summaries, plots, and Markdown reporting."""
import json
from pathlib import Path
import numpy as np
from .metrics import evaluate

def analyze_csv(rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True); groups={}
    for r in rows:
        try:
            key=(r["model_id"],r["language"]); groups.setdefault(key,[]).append(r)
        except KeyError: continue
    results={}
    for (model,lang),rs in groups.items():
        p=np.array([[float(r[f"p_{x}"]) for x in "abcd"] for r in rs]); gold=["ABCD".index(r["displayed_gold_label"]) for r in rs]
        results[f"{model}|{lang}"]=evaluate(p,gold)
    (out/"summary.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    for metric in ("accuracy","ece","brier","nll"):
        fig,ax=plt.subplots(figsize=(10,5)); keys=list(results); ax.bar(range(len(keys)),[results[k][metric] for k in keys]); ax.set_xticks(range(len(keys)),keys,rotation=70,ha="right"); ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(out/f"{metric}.png"); fig.savefig(out/f"{metric}.pdf"); plt.close(fig)
    (out/"report.md").write_text("# Experiment analysis\n\nMetrics computed on non-failed stored predictions. Conditional choice probabilities are not unconstrained generation probabilities. See summary.json for full values.\n\n"+"\n".join(f"- {k}: n={v['n']}, accuracy={v['accuracy']:.4f}, ECE={v['ece']:.4f}, Brier={v['brier']:.4f}, NLL={v['nll']:.4f}" for k,v in results.items()),encoding="utf8")
    return results
