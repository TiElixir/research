"""Append-safe CSV predictions and experiment metadata."""
import csv, hashlib, json
from pathlib import Path

FIELDS=["experiment_id","question_id","model_id","model_revision","tokenizer_id","tokenizer_version","backend","precision","compute_dtype","quantization","quantization_config","transformers_version","torch_version","gpu_name","device_map","context_limit","language","permutation_id","gold_canonical_answer","displayed_gold_label","predicted_label","predicted_canonical_answer","correct","p_a","p_b","p_c","p_d","confidence","candidate_scores","inference_seconds","prompt_tokens","completion_tokens","dataset_version","prompt_version","error_status","prompt"]
def config_hash(config): return hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode()).hexdigest()[:12]
def append_prediction(path,row):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); exists=p.exists()
    with p.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore")
        if not exists: w.writeheader()
        w.writerow(row)
def read_predictions(path):
    with Path(path).open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
