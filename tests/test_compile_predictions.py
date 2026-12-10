import csv
import pytest
from openpyxl import load_workbook
from scripts.compile_predictions import (LANGS, PAIRS, load_predictions, language_metrics,
    pair_metrics, aggregate_metrics, build_workbook)

FIELDS=["experiment_id","question_id","model_id","language","permutation_id","predicted_label","predicted_canonical_answer","gold_canonical_answer","displayed_gold_label","confidence","error_status","p_a","p_b","p_c","p_d","model_revision","precision","quantization","dataset_version"]
def pred(q,l,canon,correct,gold="gold",confidence=.8, probs=None, error=""):
    p=probs or ([.7,.1,.1,.1] if correct else [.1,.7,.1,.1])
    return {"experiment_id":"e1","question_id":q,"model_id":"org/Qwen2.5-0.5B-Instruct","language":l,"permutation_id":"0","predicted_label":"A","predicted_canonical_answer":canon if not error else "","gold_canonical_answer":gold,"displayed_gold_label":"A","confidence":confidence if not error else "","error_status":error,"p_a":p[0],"p_b":p[1],"p_c":p[2],"p_d":p[3],"model_revision":"main","precision":"fp16","quantization":"none","dataset_version":"v"}
def write(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

def test_pairwise_all_six_transitions_and_agreement():
    data={}
    for l in LANGS: data[(l,"q")]={"correct":True,"error_status":None,"predicted_canonical_answer":"same"}
    for a,b in PAIRS:
        p=pair_metrics(data,a,b,["q"])
        assert p["both_correct"]==1 and p["correctness_agreement"]==1 and p["canonical_agreement"]==1
    data[("english","q")]["correct"]=False
    data[("hindi","q")]["correct"]=True
    assert pair_metrics(data,"english","hindi",["q"])["left_only"]==0
    assert pair_metrics(data,"english","hindi",["q"])["right_only"]==1

def test_four_language_patterns_or_and_pooled():
    data={}
    qstates=[[1,1,1,1],[0,0,0,0],[1,0,0,0],[1,1,0,0],[1,1,1,0]]
    for i,state in enumerate(qstates):
        for lang,correct in zip(LANGS,state): data[(lang,str(i))]={"correct":bool(correct),"error_status":None,"predicted_canonical_answer":"x"}
    m=aggregate_metrics(data,[str(i) for i in range(5)])
    assert m["eligible"]==5 and m["all_correct"]==1 and m["all_wrong"]==1
    assert (m["exactly_1"],m["exactly_2"],m["exactly_3"])==(1,1,1)
    assert m["total_accuracy_or"]==.8 and m["pooled_accuracy"]==.5

def test_language_metrics_calibration_known_scores():
    data={("english","1"):{"correct":True,"confidence":.7,"error_status":None,"probabilities":[.7,.1,.1,.1],"displayed_gold_label":"A"},
          ("english","2"):{"correct":False,"confidence":.6,"error_status":None,"probabilities":[.2,.6,.1,.1],"displayed_gold_label":"A"}}
    m=language_metrics(data,"english",["1","2"],bins=2)
    assert m["accuracy"]==.5 and m["mean_confidence"]==pytest.approx(.65)
    assert m["mean_confidence_correct"]==.7 and m["mean_confidence_incorrect"]==.6
    assert m["ece"]==pytest.approx(.15)
    assert m["brier"]==pytest.approx((.12+1.02)/2)
    assert m["nll"]==pytest.approx((-__import__("math").log(.7)-__import__("math").log(.2))/2)

def test_missing_failed_and_historical_probabilities():
    data={("english","1"):{"correct":True,"confidence":.8,"error_status":None,"probabilities":None},("english","2"):{"correct":None,"error_status":"OOM"}}
    m=language_metrics(data,"english",["1","2"])
    assert (m["valid"],m["failed"],m["missing"],m["incorrect"],m["coverage"])==(1,1,0,0,.5)
    assert m["brier"] is None and m["nll"] is None
    agg=aggregate_metrics(data,["1","2"]); assert agg["excluded"]==2 and agg["eligible"]==0

def test_workbook_language_columns_pairs_and_missing(tmp_path):
    path=tmp_path/"pred.csv"; out=tmp_path/"out.xlsx"
    rows=[]
    states=[[True,True,True,True],[False,False,False,False],[True,False,False,False]]
    for q,state in enumerate(states):
        for lang,ok in zip(LANGS,state): rows.append(pred(str(q),lang,"gold" if ok else "wrong",ok))
    write(path,rows); records,keys,source,dups=load_predictions([path]); result=build_workbook(records,keys,source,dups,out)
    wb=load_workbook(out,data_only=True)
    assert "Dashboard" in wb.sheetnames and "Language_Comparisons" in wb.sheetnames and "Charts" in wb.sheetnames
    ws=wb[[s for s in wb.sheetnames if s.startswith("Predictions_")][0]]
    assert ws["A3"].value=="0" and ws["D1"].value=="English" and ws["N1"].value=="Hindi"
    assert ws["AR3"].value=="All Correct"
    assert result["model_experiment_sheets"]==1 and result["language_comparisons"]==6
    assert "Charts" in wb.sheetnames and len(wb["Charts"]._charts)>=2

def test_duplicate_conflict_and_idempotent_read(tmp_path):
    path=tmp_path/"same.csv"; rows=[pred("q","english","gold",True)]
    write(path,rows+rows); data,keys,source,dups=load_predictions([path]); assert dups==1 and len(data[keys[0]])==1
    write(path,rows+[pred("q","english","wrong",False)])
    with pytest.raises(ValueError,match="Conflicting duplicate"): load_predictions([path])
