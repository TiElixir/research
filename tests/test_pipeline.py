import pytest
import numpy as np
from calibration.dataset import validate_record, DatasetError, load_dataset
from calibration.permutations import permute_options
from calibration.inference import normalize_scores, candidate_token_ids, candidate_sequence_lengths, quantization_settings
from calibration.metrics import evaluate, mcnemar_paired
from calibration.bootstrap import grouped_bootstrap
from calibration.temperature_scaling import fit_temperature, apply_temperature

def record():
    langs={k:{"question":"Q?","options":dict(zip("ABCD",["one","two","three","four"]))} for k in ("english","hindi","romanized_hindi","hinglish")}
    return {"question_id":"x","subject":"test",**langs,"gold_answer":"A","answer_identities":{"A":"one","B":"two","C":"three","D":"four"}}

def test_dataset_valid_and_invalid():
    assert validate_record(record())==[]
    bad=record(); bad["hindi"]["options"].pop("A"); assert validate_record(bad)

def test_permutation_maps_identity():
    result=permute_options(record(),"english",list("BCDA"))
    assert result["gold_label"]=="D" and result["answer_identities"]["D"]=="one"

def test_normalize():
    p=normalize_scores([0,0,0,0]); assert np.allclose(p,[.25]*4)
    with pytest.raises(ValueError,match="NaN/Inf"):
        normalize_scores([0,float("nan"),-1,-2])

def test_token_boundary_multitoken():
    class Tok:
        def __call__(self,s,**kw): return {"input_ids":[1,2,3] if s.endswith("multi") else [1,2]}
    assert candidate_token_ids(Tok(),"p","multi")==([1,2],[3])

def test_metrics_known_and_edge():
    assert evaluate([[.9,.03,.03,.04]],[0])["accuracy"]==1
    assert evaluate([[.25]*4],[2])["brier"]==.75
    assert evaluate([[.1,.8,.05,.05]],[0])["accuracy"]==0
    assert evaluate([[1,0,0,0]],[0])["auroc_correctness"] is None

def test_bootstrap_groups():
    result=grouped_bootstrap([1,1,2,2],[1,1,0,0],np.mean,iterations=30,seed=1)
    assert result["unit"]=="question" and result["estimate"]==.5

def test_temperature_split_and_application():
    x=np.array([[4,0,0,0],[0,4,0,0],[3,0,0,0],[0,3,0,0]],float); y=[0,1,1,0]
    fitted=fit_temperature(x,y,"calibration"); assert fitted["temperature"]>0
    assert apply_temperature(x,fitted["temperature"]).shape==(4,4)
    with pytest.raises(ValueError): fit_temperature(x,y,"evaluation")

def test_missing_dataset():
    with pytest.raises(FileNotFoundError): load_dataset("does-not-exist.jsonl")

def test_supplied_json_schema_normalizes_and_does_not_fabricate(tmp_path):
    import json
    source={"question_id":"source-1","source_dataset":"mmlu","subject":"algebra","question_en":"Q","options_en":dict(zip("ABCD",["a","b","c","d"])),"correct_option":"B","question_hi":"प्रश्न","options_hi":dict(zip("ABCD",["क","ख","ग","घ"])),"translation_metadata":{"human_review_status":"pending"}}
    path=tmp_path/"questions.json"; path.write_text(json.dumps([source]),encoding="utf8")
    row=load_dataset(path)[0]
    assert row["english"]["question"]=="Q" and row["hindi"]["question"]=="प्रश्न"
    assert "hinglish" not in row and "romanized_hindi" not in row
    assert row["gold_answer"]=="B" and row["translation_verified"] is False

def test_complete_four_language_dataset_is_supported():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    rows=load_dataset(root/"data"/"complete_questions.json")
    assert len(rows)==600
    assert all(all(lang in row for lang in ("english","hindi","romanized_hindi","hinglish")) for row in rows)
    assert all(row["translation_verified"] is False for row in rows)

def test_model_directory_is_required_before_experiment():
    from pathlib import Path
    # The configured model directory should be used rather than a Hub cache alias.
    models=__import__("yaml").safe_load(Path("configs/models.yaml").read_text(encoding="utf8"))["models"]
    assert Path(models["qwen-0.5b"]["local_path"]).name=="Qwen2.5-0.5B-Instruct"

def test_nonfinite_logits_fail_at_scoring_source():
    torch=pytest.importorskip("torch")
    from calibration.inference import score_sequences
    class Tok:
        def __call__(self,text,**kwargs): return {"input_ids":[1,2] if text=="p" else [1,2,3]}
    class Model:
        def __call__(self,**kwargs):
            class Output: pass
            out=Output(); out.logits=torch.full((1,3,5),float("nan")); return out
    with pytest.raises(FloatingPointError,match="NaN/Inf"):
        score_sequences(Model(),Tok(),"p",[" x"],"cpu")

def test_candidate_length_includes_rendered_chat_prompt_and_answer():
    class Tok:
        chat_template="template"
        def apply_chat_template(self,messages,**kwargs): return "SYSTEM:"+messages[0]["content"]+"ASSISTANT:"
        def __call__(self,text,**kwargs):
            ids=list(range(len(text)))
            return {"input_ids":ids}
    lens=candidate_sequence_lengths(Tok(),"question prompt")
    assert len(lens)==4 and all(n>=5 for n in lens)

def test_nf4_quantization_settings_explicit():
    assert quantization_settings("nf4","fp16")=={"load_in_4bit":True,"bnb_4bit_quant_type":"nf4","bnb_4bit_use_double_quant":True,"bnb_4bit_compute_dtype":"float16"}
    assert quantization_settings("nf4","bf16",False)["bnb_4bit_compute_dtype"]=="bfloat16"
    assert quantization_settings("none","fp16") is None
    with pytest.raises(ValueError): quantization_settings("nf4","fp32")

def test_nf4_cpu_offload_rejected_clearly():
    from calibration.inference import HuggingFaceAdapter
    adapter=HuggingFaceAdapter("missing-local-model",quantization="nf4",allow_cpu_offload=True)
    with pytest.raises(RuntimeError,match="CPU/disk offload is not supported"):
        adapter.load()

def test_config_selects_qwen_models():
    import yaml
    from pathlib import Path
    models=yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf8"))["models"]
    assert {"qwen-0.5b","qwen-1.5b","qwen-3b","qwen-7b-nf4","qwen-14b-nf4"}.issubset(models)
    for key in ("qwen-7b-nf4","qwen-14b-nf4"):
        assert models[key]["quantization"]=="nf4" and models[key]["backend"]=="transformers"
        assert models[key]["double_quant"] is True

def test_previous_prediction_files_preserved():
    from pathlib import Path
    results=Path("results/predictions")
    assert results.is_dir()
    assert any(results.glob("*.csv"))
