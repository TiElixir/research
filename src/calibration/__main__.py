"""CLI entry point: python -m calibration COMMAND."""
import argparse, csv, hashlib, json, logging, random, sys
from pathlib import Path
import yaml
from .dataset import load_dataset, validation_report, CONDITIONS, LABELS
from .permutations import make_permutations, permute_options
from .storage import append_prediction, read_predictions, config_hash

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
def main():
    parser=argparse.ArgumentParser(prog="calibration"); sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("validate-env")
    d=sub.add_parser("validate-data"); d.add_argument("--input",required=True)
    dl=sub.add_parser("download-model"); dl.add_argument("--model",required=True); dl.add_argument("--models-config",default="configs/models.yaml"); dl.add_argument("--revision"); dl.add_argument("--models-dir",default="models")
    r=sub.add_parser("run"); r.add_argument("--config",required=True); r.add_argument("--limit",type=int); r.add_argument("--model",action="append",help="select model key (repeat for multiple; overrides config models)"); r.add_argument("--download",action="store_true",help="explicitly allow fetching missing model files")
    for cmd in ("evaluate","analyze"):
        x=sub.add_parser(cmd); x.add_argument("--experiment-id",required=True)
    args=parser.parse_args()
    if args.command=="validate-env":
        from .models import hardware_info
        print(json.dumps(hardware_info(),indent=2)); return
    if args.command=="validate-data":
        try: print(json.dumps(validation_report(args.input),indent=2))
        except Exception as e: raise SystemExit(str(e))
        return
    if args.command=="download-model":
        models=yaml.safe_load(Path(args.models_config).read_text(encoding="utf8"))["models"]
        if args.model not in models: raise SystemExit(f"Unknown configured model {args.model!r}; edit {args.models_config} to select an alternative.")
        try:
            from huggingface_hub import snapshot_download
            model=models[args.model]; configured=Path(model.get("local_path") or (Path(args.models_dir)/args.model))
            destination=configured if configured.is_absolute() else Path(args.models_dir)/configured.name
            destination.parent.mkdir(parents=True,exist_ok=True)
            snapshot_download(repo_id=model["id"],revision=args.revision or model.get("revision","main"),local_dir=str(destination))
            print(destination.resolve())
        except Exception as e: raise SystemExit(f"Could not download requested model; gated access may require license approval and `hf auth login`. No substitute was selected.\n{e}")
        return
    if args.command=="run":
        from .inference import HuggingFaceAdapter
        conf=yaml.safe_load(Path(args.config).read_text(encoding="utf8")); models=yaml.safe_load(Path(conf.get("models_config","configs/models.yaml")).read_text(encoding="utf8"))["models"]
        if args.model: conf["models"]=args.model
        try: rows=load_dataset(conf["dataset"])
        except Exception as e: raise SystemExit(str(e))
        limit=args.limit or conf.get("pilot_size"); rows=rows[:limit] if limit else rows
        selected_specs={key:models.get(key) for key in conf.get("models",[])}
        exp=config_hash({"experiment":conf,"selected_models":selected_specs}); rng=random.Random(conf.get("seed",1729)); conditions=conf.get("conditions",list(CONDITIONS)); perms=make_permutations(conf.get("permutations",1),conf.get("permutation_seed",1730))
        unavailable=[lang for lang in conditions if any(lang not in row or not row[lang]["question"].strip() for row in rows)]
        if unavailable: raise SystemExit(f"Dataset lacks requested conditions {unavailable}. Set conditions in experiment YAML to available variants; translations are not generated automatically.")
        out=Path("results/predictions")/f"{exp}.csv"; completed={(r["question_id"],r["model_id"],r["language"],r["permutation_id"]) for r in read_predictions(out) if r.get("error_status")==""} if out.exists() else set()
        # Filter against the tightest context among configured models before
        # inference, using each model's own chat template/tokenizer. This does
        # not interrupt an existing run: retained items continue, excluded IDs
        # are listed for traceability.
        candidate_models=[]
        for key in conf["models"]:
            if key not in models: raise SystemExit(f"Unknown model key {key!r}; configure an explicit model in models.yaml")
            cfg=models[key]; configured=Path(cfg.get("local_path") or key); local_path=configured if configured.is_absolute() else Path("models")/configured.name
            if not local_path.is_dir(): raise SystemExit(f"Local model directory not found for {key}: {local_path}. Download explicitly with `python -m calibration download-model --model {key}`.")
            try:
                from transformers import AutoTokenizer
                tok=AutoTokenizer.from_pretrained(str(local_path),local_files_only=True,trust_remote_code=conf.get("trust_remote_code",False))
            except Exception as e: raise SystemExit(f"Could not load tokenizer for context-length preflight ({key}, {local_path}): {e}")
            context=int(cfg.get("max_context_length",conf.get("max_length",2048)))
            candidate_models.append((key,cfg,local_path,tok,context))
        from .inference import candidate_sequence_lengths
        accepted=[]; rejected=[]
        for row in rows:
            too_long=[]
            for key,cfg,local_path,tok,context in candidate_models:
                for lang in conditions:
                    for order in perms:
                        view=permute_options(row,lang,order)
                        templates=conf.get("prompt_templates",{})
                        template=templates.get(lang,conf.get("prompt_template"))
                        if not template: raise SystemExit(f"No prompt template configured for language {lang}")
                        prompt=template.format(question=view["question"],**view["options"])
                        longest=max(candidate_sequence_lengths(tok,prompt,system=conf.get("system_prompts",{}).get(lang)))
                        if longest>context:
                            too_long.append({"model":key,"language":lang,"tokens":longest,"limit":context})
                            break
                    if too_long: break
                if too_long: break
            if too_long: rejected.append({"question_id":row["question_id"],"reason":too_long[0]})
            else: accepted.append(row)
        rows=accepted
        if rejected:
            reject_path=Path("results/metrics")/f"{exp}_context_excluded.json"; reject_path.parent.mkdir(parents=True,exist_ok=True); reject_path.write_text(json.dumps({"experiment_id":exp,"dataset":conf["dataset"],"max_length":conf.get("max_length",2048),"dropped_questions":rejected},indent=2),encoding="utf8")
            logging.warning("Excluded %d question(s) exceeding the context of at least one configured model; details: %s",len(rejected),reject_path)
        logging.info("Context preflight retained %d question(s); excluded %d",len(rows),len(rejected))
        # Experiments only load local directories; network fetch is confined to the explicit download command.
        for key,cfg,local_path,_tok,_context in candidate_models:
            backend=cfg.get("backend","transformers")
            if backend!="transformers": raise SystemExit(f"Unsupported backend {backend!r} for {key}; only Transformers scoring is implemented in this project revision.")
            quant=cfg.get("quantization",conf.get("quantization","none")); compute=cfg.get("compute_dtype",conf.get("precision","fp16"))
            adapter=HuggingFaceAdapter(str(local_path),cfg.get("revision","main"),compute,quant,True,conf.get("trust_remote_code",False),double_quant=cfg.get("double_quant",True),device_map=cfg.get("device_map","auto"),allow_cpu_offload=cfg.get("allow_cpu_offload",False))
            try:
                adapter.load()
                for row in rows:
                    for lang in conditions:
                        for pi,order in enumerate(perms):
                            ident=(row["question_id"],cfg["id"],lang,str(pi))
                            if ident in completed: continue
                            base=permute_options(row,lang,order)
                            templates=conf.get("prompt_templates",{})
                            template=templates.get(lang,conf.get("prompt_template"))
                            if not template: raise SystemExit(f"No prompt template configured for language {lang}")
                            prompt=template.format(question=base["question"],**base["options"])
                            try:
                                import torch, transformers, tokenizers
                                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
                                versions={"transformers_version":transformers.__version__,"torch_version":torch.__version__,"tokenizer_version":tokenizers.__version__,"gpu_name":gpu}
                            except ImportError: versions={"transformers_version":"unknown","torch_version":"unknown","gpu_name":"unknown"}
                            qconfig={"load_in_4bit":quant in ("nf4","4bit"),"bnb_4bit_quant_type":"nf4" if quant in ("nf4","4bit") else None,"bnb_4bit_use_double_quant":cfg.get("double_quant",True) if quant in ("nf4","4bit") else None,"bnb_4bit_compute_dtype":compute if quant in ("nf4","4bit") else None,"llm_int8_enable_fp32_cpu_offload":cfg.get("allow_cpu_offload",False)}
                            common={"experiment_id":exp,"question_id":row["question_id"],"model_id":cfg["id"],"model_revision":cfg.get("revision","main"),"tokenizer_id":str(local_path),"backend":backend,"precision":compute,"compute_dtype":compute,"quantization":quant,"quantization_config":json.dumps(qconfig),**versions,"device_map":cfg.get("device_map","auto"),"context_limit":context,"language":lang,"permutation_id":pi,"gold_canonical_answer":base["gold_identity"],"displayed_gold_label":base["gold_label"],"dataset_version":row.get("dataset_version",conf.get("dataset_version")),"prompt_version":conf.get("prompt_version"),"error_status":""}
                            try:
                                pred=adapter.predict(prompt,conf.get("max_length",2048),system=conf.get("system_prompts",{}).get(lang)); canonical=base["answer_identities"][pred["predicted_label"]]
                                append_prediction(out,{**common,"predicted_label":pred["predicted_label"],"predicted_canonical_answer":canonical,"correct":canonical==base["gold_identity"],"p_a":pred["probabilities"][0],"p_b":pred["probabilities"][1],"p_c":pred["probabilities"][2],"p_d":pred["probabilities"][3],"confidence":pred["confidence"],"candidate_scores":json.dumps(pred["scores"]),"inference_seconds":pred["inference_seconds"],"prompt_tokens":pred["prompt_tokens"],"completion_tokens":pred["completion_tokens"],"prompt":pred["prompt"]})
                            except Exception as e:
                                logging.exception("Sample failure: %s/%s",row["question_id"],lang); append_prediction(out,{**common,"error_status":str(e)})
            except Exception as e:
                logging.exception("Could not load model %s; retaining any earlier predictions and continuing to the next configured model",key)
                for row in rows:
                    for lang in conditions:
                        for pi,order in enumerate(perms):
                            ident=(row["question_id"],cfg["id"],lang,str(pi))
                            if ident in completed: continue
                            base=permute_options(row,lang,order)
                            failure={"experiment_id":exp,"question_id":row["question_id"],"model_id":cfg["id"],"model_revision":cfg.get("revision","main"),"tokenizer_id":str(local_path),"backend":backend,"precision":compute,"compute_dtype":compute,"quantization":quant,"quantization_config":json.dumps({"load_in_4bit":quant in ("nf4","4bit"),"bnb_4bit_quant_type":"nf4" if quant in ("nf4","4bit") else None,"bnb_4bit_use_double_quant":cfg.get("double_quant",True) if quant in ("nf4","4bit") else None,"bnb_4bit_compute_dtype":compute if quant in ("nf4","4bit") else None}),"device_map":str(cfg.get("device_map","auto")),"context_limit":_context,"language":lang,"permutation_id":pi,"gold_canonical_answer":base["gold_identity"],"displayed_gold_label":base["gold_label"],"dataset_version":row.get("dataset_version",conf.get("dataset_version")),"prompt_version":conf.get("prompt_version"),"error_status":f"model_load_failed: {e}"}
                            append_prediction(out,failure)
            finally: adapter.close()
        print(json.dumps({"experiment_id":exp,"prediction_file":str(out),"questions":len(rows)})); return
    path=Path("results/predictions")/f"{args.experiment_id}.csv"
    if not path.exists(): raise SystemExit(f"No predictions for experiment {args.experiment_id}: {path}")
    rows=[r for r in read_predictions(path) if not r.get("error_status")]
    if args.command=="evaluate":
        from .metrics import evaluate
        from collections import defaultdict
        groups=defaultdict(list)
        for r in rows: groups[(r["model_id"],r["language"])].append(r)
        results={f"{m}|{l}":evaluate([[float(x[f"p_{c}"]) for c in "abcd"] for x in rs],[LABELS.index(x["displayed_gold_label"]) for x in rs]) for (m,l),rs in groups.items()}
        out=Path("results/metrics"); out.mkdir(parents=True,exist_ok=True); (out/f"{args.experiment_id}.json").write_text(json.dumps({"results":results,"failed_predictions":sum(bool(r.get("error_status")) for r in read_predictions(path)),"included_predictions":len(rows)},indent=2)); print(json.dumps(results,indent=2)); return
    from .reporting import analyze_csv
    print(json.dumps(analyze_csv(rows,Path("results/figures")/args.experiment_id),indent=2))
if __name__=="__main__": main()
