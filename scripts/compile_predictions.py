"""Compile stored predictions into a four-language research workbook."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

LANGS=("english","hindi","hinglish","romanized_hindi")
NAMES={"english":"English","hindi":"Hindi","hinglish":"Hinglish","romanized_hindi":"Romanized Hindi"}
CODES={"english":"EN","hindi":"HI","hinglish":"HINGLISH","romanized_hindi":"ROMAN"}
DETAILS=("Predicted label","Predicted canonical answer","Correct","Confidence","Gold canonical","Error status","P(A)","P(B)","P(C)","P(D)")
PAIRS=tuple((a,b) for i,a in enumerate(LANGS) for b in LANGS[i+1:])
PAIR_FILLS={("english","hindi"):"5B9BD5",("english","hinglish"):"FFD966",("english","romanized_hindi"):"A78BFA",("hindi","hinglish"):"F4B183",("hindi","romanized_hindi"):"76D9E8",("hinglish","romanized_hindi"):"D9D9D9"}
EPS=1e-15

def load_predictions(files, experiment_ids=None, permutation_id=None):
    records=defaultdict(dict); source=[]; seen={}; dup=0
    for path in files:
        count=0
        with Path(path).open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            required={"experiment_id","question_id","model_id","language","predicted_canonical_answer","gold_canonical_answer","error_status"}
            if not required.issubset(reader.fieldnames or []): raise ValueError(f"{path} lacks required fields: {sorted(required-set(reader.fieldnames or []))}")
            for raw in reader:
                count+=1; exp=raw["experiment_id"].strip()
                if experiment_ids and exp not in experiment_ids: continue
                perm=raw.get("permutation_id","")
                if permutation_id is not None and perm!=str(permutation_id): continue
                qid=raw["question_id"].strip(); model=raw["model_id"].strip(); lang=raw["language"].strip()
                if not qid or not model or lang not in LANGS: raise ValueError(f"{path} row {count+1}: invalid question/model/language key")
                error=raw.get("error_status","") or ""; pred=raw.get("predicted_canonical_answer","") or ""; gold=raw.get("gold_canonical_answer","") or ""
                probs=None
                try:
                    vals=[raw.get(f"p_{x}") for x in "abcd"]
                    if all(v not in (None,"") for v in vals):
                        probs=[float(v) for v in vals]
                        if any(not math.isfinite(x) or x<0 for x in probs) or abs(sum(probs)-1)>1e-4: raise ValueError("probabilities must be finite, nonnegative, and sum to 1")
                except ValueError as e: raise ValueError(f"{path} row {count+1}: {e}")
                conf=None
                try:
                    if raw.get("confidence") not in (None,""): conf=float(raw["confidence"])
                except ValueError: pass
                correct=(pred==gold) if pred and gold and not error else None
                item={"predicted_label":raw.get("predicted_label") or None,"predicted_canonical_answer":pred or None,"gold_canonical_answer":gold or None,"displayed_gold_label":raw.get("displayed_gold_label") or None,"correct":correct,"confidence":conf,"probabilities":probs,"error_status":error or None,"subject":raw.get("subject"),"model_revision":raw.get("model_revision"),"quantization":raw.get("quantization"),"precision":raw.get("compute_dtype") or raw.get("precision"),"dataset_version":raw.get("dataset_version"),"experiment_id":exp,"permutation_id":perm}
                key=(exp,model,lang,qid,perm)
                if key in seen:
                    dup+=1
                    if seen[key]==item: continue
                    if seen[key].get("error_status") and not item.get("error_status"): seen[key]=item
                    elif item.get("error_status") and not seen[key].get("error_status"): continue
                    else: raise ValueError(f"Conflicting duplicate records for {key}")
                else: seen[key]=item
        source.append({"path":str(path),"rows":count})
    for (exp,model,lang,qid,perm),item in seen.items():
        data=records[(model,exp)]
        if (lang,qid) in data: raise ValueError(f"Multiple permutations for {model}/{exp}/{qid}/{lang}; select --permutation-id")
        data[(lang,qid)]=item
    for (model,exp),data in records.items():
        gold_by_q={}
        for (_lang,qid),item in data.items():
            gold=item.get("gold_canonical_answer")
            if gold is None: continue
            if qid in gold_by_q and gold_by_q[qid]!=gold:
                raise ValueError(f"Gold canonical mismatch across languages for {model}/{exp}/{qid}: {gold_by_q[qid]!r} vs {gold!r}")
            gold_by_q[qid]=gold
    return records,sorted(records),source,dup

def valid(item): return bool(item and not item.get("error_status") and item.get("correct") is not None)

def language_metrics(data,lang,qids,bins=10):
    all_rows=[data.get((lang,q)) for q in qids]; rows=[r for r in all_rows if valid(r)]
    conf_rows=[r for r in rows if isinstance(r.get("confidence"),(float,int)) and math.isfinite(r["confidence"])]
    correct=sum(r["correct"] is True for r in rows); wrong=len(rows)-correct
    ece=None
    if conf_rows:
        ece=0.0
        for i in range(bins):
            lo=i/bins; hi=(i+1)/bins
            bucket=[r for r in conf_rows if lo<=r["confidence"]<(hi if i<bins-1 else hi+1e-12)]
            if bucket: ece+=len(bucket)/len(conf_rows)*abs(sum(r["correct"] for r in bucket)/len(bucket)-sum(r["confidence"] for r in bucket)/len(bucket))
    brier=[]; nll=[]
    for r in rows:
        p=r.get("probabilities"); gold=r.get("displayed_gold_label")
        if p is None or not isinstance(gold,str) or gold not in "ABCD": continue
        yi="ABCD".index(gold)
        brier.append(sum((p[k]-(k==yi))**2 for k in range(4)))
        nll.append(-math.log(max(p[yi],EPS)))
    return {"eligible":len(qids),"valid":len(rows),"failed":sum(bool(r and r.get("error_status")) for r in all_rows),"missing":sum(r is None for r in all_rows),"correct":correct,"incorrect":wrong,"accuracy":correct/len(rows) if rows else None,"coverage":len(rows)/len(qids) if qids else None,"mean_confidence":sum(r["confidence"] for r in conf_rows)/len(conf_rows) if conf_rows else None,"mean_confidence_correct":sum(r["confidence"] for r in conf_rows if r["correct"])/sum(r["correct"] is True for r in conf_rows) if any(r["correct"] is True for r in conf_rows) else None,"mean_confidence_incorrect":sum(r["confidence"] for r in conf_rows if not r["correct"])/sum(r["correct"] is False for r in conf_rows) if any(r["correct"] is False for r in conf_rows) else None,"confidence_n":len(conf_rows),"ece":ece,"ece_n":len(conf_rows),"brier":sum(brier)/len(brier) if brier else None,"brier_n":len(brier),"nll":sum(nll)/len(nll) if nll else None,"nll_n":len(nll),"bins":bins}

def pair_metrics(data,left,right,qids):
    pairs=[]
    for q in qids:
        a=data.get((left,q)); b=data.get((right,q))
        if valid(a) and valid(b) and a.get("predicted_canonical_answer") and b.get("predicted_canonical_answer"): pairs.append((a,b))
    bc=sum(a["correct"] and b["correct"] for a,b in pairs); bw=sum(not a["correct"] and not b["correct"] for a,b in pairs)
    lo=sum(a["correct"] and not b["correct"] for a,b in pairs); ro=sum(not a["correct"] and b["correct"] for a,b in pairs)
    agree=sum(a["predicted_canonical_answer"]==b["predicted_canonical_answer"] for a,b in pairs)
    return {"both_correct":bc,"both_wrong":bw,"left_only":lo,"right_only":ro,"paired_n":len(pairs),"missing_failed":len(qids)-len(pairs),"correctness_agreement":(bc+bw)/len(pairs) if pairs else None,"canonical_agreement":agree/len(pairs) if pairs else None,"accuracy_difference_pp":(lo-ro)/len(pairs)*100 if pairs else None}

def aggregate_metrics(data,qids):
    counts={"all_correct":0,"all_wrong":0,"exactly_1":0,"exactly_2":0,"exactly_3":0,"at_least_one":0,"eligible":0,"excluded":0,"pooled_correct":0,"pooled_valid":0}
    for q in qids:
        rs=[data.get((l,q)) for l in LANGS]; vs=[r for r in rs if valid(r)]
        counts["pooled_valid"]+=len(vs); counts["pooled_correct"]+=sum(r["correct"] is True for r in vs)
        if len(vs)!=4: counts["excluded"]+=1; continue
        n=sum(r["correct"] is True for r in vs); counts["eligible"]+=1
        if n==4: counts["all_correct"]+=1
        if n==0: counts["all_wrong"]+=1
        if n in (1,2,3): counts[f"exactly_{n}"]+=1
        if n>0: counts["at_least_one"]+=1
    counts["total_accuracy_or"]=counts["at_least_one"]/counts["eligible"] if counts["eligible"] else None
    counts["pooled_accuracy"]=counts["pooled_correct"]/counts["pooled_valid"] if counts["pooled_valid"] else None
    return counts

def question_pattern(data,qid):
    rs=[data.get((l,qid)) for l in LANGS]
    if not all(valid(r) for r in rs): return "Incomplete / failed"
    n=sum(r["correct"] is True for r in rs)
    return {0:"All Wrong",1:"Exactly 1 Correct",2:"Exactly 2 Correct",3:"Correct in All but One",4:"All Correct"}[n]

def family_size(model):
    name=model.rsplit("/",1)[-1]; family=name.split("-",1)[0]
    m=re.search(r"(\d+(?:\.\d+)?)\s*([BM])",name,re.I)
    return family,(m.group(1)+m.group(2).upper()) if m else None

def build_workbook(records,model_keys,source,duplicate_count,out:Path,bins=10):
    from openpyxl import Workbook,load_workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.chart import BarChart,Reference
    from openpyxl.utils import get_column_letter
    wb=Workbook(); wb.remove(wb.active); outputs=[]; pairs_out=[]
    header_fill=PatternFill("solid",fgColor="D9EAF7"); green=PatternFill("solid",fgColor="C6EFCE"); red=PatternFill("solid",fgColor="FFC7CE")
    for model,exp in model_keys:
        data=records[(model,exp)]; qids=sorted({q for _,q in data}); name=("Predictions_"+model.rsplit("/",1)[-1]+"_"+exp[:6])[:31]
        ws=wb.create_sheet(name); ws.append(["Question ID","Subject","Gold canonical"])
        ws.cell(1,1,"Question ID"); ws.cell(1,2,"Subject"); ws.cell(1,3,"Gold canonical")
        col=4
        for lang in LANGS:
            if not any((lang,q) in data for q in qids): continue
            ws.cell(1,col,NAMES[lang]); ws.merge_cells(start_row=1,start_column=col,end_row=1,end_column=col+9)
            for j,label in enumerate(DETAILS): ws.cell(2,col+j,label)
            col+=10
        pattern_col=col; ws.cell(1,pattern_col,"4-language pattern"); pair_start=pattern_col+1
        for j,(left,right) in enumerate(PAIRS): ws.cell(1,pair_start+j,f"{CODES[left]}-{CODES[right]}"); ws.cell(2,pair_start+j,"Correctness transition")
        ws.cell(2,1,"Question ID"); ws.cell(2,2,"Subject"); ws.cell(2,3,"Gold canonical")
        for rownum,qid in enumerate(qids,start=3):
            ws.cell(rownum,1,qid); first=next((data[(l,qid)] for l in LANGS if (l,qid) in data),{})
            ws.cell(rownum,2,first.get("subject")); ws.cell(rownum,3,first.get("gold_canonical_answer")); correctness={}
            active=[l for l in LANGS if any((l,q) in data for q in qids)]
            for li,lang in enumerate(active):
                base=4+10*li; r=data.get((lang,qid))
                if not r: continue
                correctness[lang]=r.get("correct")
                vals=[r.get("predicted_label"),r.get("predicted_canonical_answer"),r.get("correct"),r.get("confidence"),r.get("gold_canonical_answer"),r.get("error_status"),*(r.get("probabilities") or [None]*4)]
                for j,v in enumerate(vals): ws.cell(rownum,base+j,v)
                ws.cell(rownum,base+3).number_format="0.0000"
            pat=question_pattern(data,qid); ws.cell(rownum,pattern_col,pat)
            if pat=="All Correct":
                for cell in ws[rownum][:pattern_col]: cell.fill=green
            elif pat=="All Wrong":
                for cell in ws[rownum][:pattern_col]: cell.fill=red
            for j,(left,right) in enumerate(PAIRS):
                a=correctness.get(left); b=correctness.get(right); text="N/A" if not isinstance(a,bool) or not isinstance(b,bool) else ("Both Correct" if a and b else "Both Wrong" if not a and not b else f"{CODES[left]} only" if a else f"{CODES[right]} only")
                c=ws.cell(rownum,pair_start+j,text)
                if isinstance(a,bool) and isinstance(b,bool): c.fill=PatternFill("solid",fgColor=PAIR_FILLS[(left,right)])
        legend=pair_start+len(PAIRS)+2; ws.cell(1,legend,"Color Legend"); ws.cell(2,legend,"All Correct").fill=green; ws.cell(3,legend,"All Wrong").fill=red
        for i,(a,b) in enumerate(PAIRS,start=4): ws.cell(i,legend,f"{CODES[a]}-{CODES[b]}").fill=PatternFill("solid",fgColor=PAIR_FILLS[(a,b)])
        for row in ws.iter_rows(min_row=1,max_row=2):
            for cell in row: cell.font=Font(bold=True); cell.fill=header_fill; cell.alignment=Alignment(wrap_text=True,vertical="center")
        ws.freeze_panes="D3"; ws.auto_filter.ref=f"A2:{get_column_letter(pair_start+len(PAIRS)-1)}{ws.max_row}"
        for c in range(1,ws.max_column+1): ws.column_dimensions[get_column_letter(c)].width=20
        stats={l:language_metrics(data,l,qids,bins) for l in LANGS}; pairs={p:pair_metrics(data,*p,qids) for p in PAIRS}; agg=aggregate_metrics(data,qids)
        outputs.append({"model":model,"exp":exp,"sheet":name,"data":data,"qids":qids,"stats":stats,"pairs":pairs,"agg":agg})
        for (a,b),m in pairs.items(): pairs_out.append([model,exp,f"{CODES[a]}-{CODES[b]}",m["both_correct"],m["both_wrong"],m["left_only"],m["right_only"],m["correctness_agreement"],m["canonical_agreement"],m["accuracy_difference_pp"],m["paired_n"],m["missing_failed"]])
    dash=wb.create_sheet("Dashboard")
    headers=["Model ID","Family","Size","Experiment ID","Quantization","Precision","Total Accuracy (OR)","OR Eligible N","OR Excluded N","Pooled Accuracy","Pooled Valid N","All Correct","All Wrong","Exactly 1 Correct","Exactly 2 Correct","Exactly 3 Correct"]
    for l in LANGS: headers += [f"{CODES[l]} Eligible",f"{CODES[l]} Valid",f"{CODES[l]} Failed",f"{CODES[l]} Coverage",f"{CODES[l]} Correct",f"{CODES[l]} Incorrect",f"{CODES[l]} Accuracy",f"{CODES[l]} Gap vs EN (pp)",f"{CODES[l]} Mean Confidence",f"{CODES[l]} Confidence Correct",f"{CODES[l]} Confidence Incorrect",f"{CODES[l]} ECE",f"{CODES[l]} ECE N",f"{CODES[l]} Brier",f"{CODES[l]} Brier N",f"{CODES[l]} NLL",f"{CODES[l]} NLL N"]
    for a,b in PAIRS: headers += [f"{CODES[a]}-{CODES[b]} Both Correct",f"{CODES[a]}-{CODES[b]} Both Wrong",f"{CODES[a]}-{CODES[b]} First Only",f"{CODES[a]}-{CODES[b]} Second Only",f"{CODES[a]}-{CODES[b]} Correctness Agreement",f"{CODES[a]}-{CODES[b]} Canonical Agreement",f"{CODES[a]}-{CODES[b]} Accuracy Diff pp",f"{CODES[a]}-{CODES[b]} Paired N"]
    dash.append(headers)
    for e in outputs:
        meta=next(iter(e["data"].values()),{}); fam,size=family_size(e["model"]); a=e["agg"]
        row=[e["model"],fam,size,e["exp"],meta.get("quantization"),meta.get("precision"),a["total_accuracy_or"],a["eligible"],a["excluded"],a["pooled_accuracy"],a["pooled_valid"],a["all_correct"],a["all_wrong"],a["exactly_1"],a["exactly_2"],a["exactly_3"]]
        en=e["stats"]["english"]["accuracy"]
        for l in LANGS:
            s=e["stats"][l]; gap=(en-s["accuracy"])*100 if en is not None and s["accuracy"] is not None else None
            row += [s["eligible"],s["valid"],s["failed"],s["coverage"],s["correct"],s["incorrect"],s["accuracy"],gap,s["mean_confidence"],s["mean_confidence_correct"],s["mean_confidence_incorrect"],s["ece"],s["ece_n"],s["brier"],s["brier_n"],s["nll"],s["nll_n"]]
        for pair in PAIRS:
            p=e["pairs"][pair]; row += [p["both_correct"],p["both_wrong"],p["left_only"],p["right_only"],p["correctness_agreement"],p["canonical_agreement"],p["accuracy_difference_pp"],p["paired_n"]]
        dash.append(row)
        for c,h in enumerate(headers,start=1):
            cell=dash.cell(dash.max_row,c)
            if any(t in h for t in ("Accuracy","Coverage","Agreement")) and "Diff" not in h: cell.number_format="0.0%"
            elif "Gap" in h or "Diff pp" in h: cell.number_format="0.00"
            elif any(t in h for t in ("Confidence","ECE","Brier","NLL")): cell.number_format="0.0000"
    comps=wb.create_sheet("Language_Comparisons"); comps.append(["Model ID","Experiment ID","Pair","Both Correct","Both Wrong","First Correct, Second Wrong","First Wrong, Second Correct","Correctness Agreement","Canonical Answer Agreement","Accuracy Difference (pp)","Paired N","Missing/Failed"])
    for row in pairs_out: comps.append(row)
    for c in comps[1]: c.font=Font(bold=True); c.fill=header_fill
    chart_data=wb.create_sheet("Charts")
    chart_data.append(["Model / Experiment",*[f"{CODES[l]} Accuracy" for l in LANGS],"Total Accuracy (OR)","Pooled Accuracy","All Correct","All Wrong","Exactly 1 Correct","Exactly 2 Correct","Exactly 3 Correct"])
    for e in outputs: chart_data.append([f"{e['model']} / {e['exp']}",*[e["stats"][l]["accuracy"] for l in LANGS],e["agg"]["total_accuracy_or"],e["agg"]["pooled_accuracy"],e["agg"]["all_correct"],e["agg"]["all_wrong"],e["agg"]["exactly_1"],e["agg"]["exactly_2"],e["agg"]["exactly_3"]])
    for c in chart_data[1]: c.font=Font(bold=True); c.fill=header_fill
    for r in range(2,chart_data.max_row+1):
        for c in range(2,8): chart_data.cell(r,c).number_format="0.0%"
    if outputs:
        ch=BarChart(); ch.type="bar"; ch.title="Accuracy by language"; ch.x_axis.scaling.max=1; ch.add_data(Reference(chart_data,min_col=2,max_col=5,min_row=1,max_row=chart_data.max_row),titles_from_data=True); ch.set_categories(Reference(chart_data,min_col=1,min_row=2,max_row=chart_data.max_row)); chart_data.add_chart(ch,"N2")
        ch2=BarChart(); ch2.title="Total Accuracy OR vs Pooled Accuracy"; ch2.y_axis.scaling.max=1; ch2.add_data(Reference(chart_data,min_col=6,max_col=7,min_row=1,max_row=chart_data.max_row),titles_from_data=True); ch2.set_categories(Reference(chart_data,min_col=1,min_row=2,max_row=chart_data.max_row)); chart_data.add_chart(ch2,"N20")
        gap_start=chart_data.max_column+2
        chart_data.cell(1,gap_start,"English Accuracy Gaps (pp)")
        for j,lang in enumerate(LANGS[1:],start=gap_start): chart_data.cell(2,j,f"EN - {CODES[lang]} gap (pp)")
        for idx,e in enumerate(outputs,start=3):
            chart_data.cell(idx,gap_start-1,f"{e['model']} / {e['exp']}")
            en=e["stats"]["english"]["accuracy"]
            for j,lang in enumerate(LANGS[1:],start=gap_start):
                other=e["stats"][lang]["accuracy"]
                chart_data.cell(idx,j,(en-other)*100 if en is not None and other is not None else None).number_format="0.00"
        gap_chart=BarChart(); gap_chart.type="bar"; gap_chart.title="Accuracy gap relative to English (pp)"; gap_chart.add_data(Reference(chart_data,min_col=gap_start,max_col=gap_start+2,min_row=2,max_row=2+len(outputs)),titles_from_data=True); gap_chart.set_categories(Reference(chart_data,min_col=gap_start-1,min_row=3,max_row=2+len(outputs))); chart_data.add_chart(gap_chart,"N38")
        pattern_start=gap_start+5
        pattern_names=("All Correct","All Wrong","Exactly 1 Correct","Exactly 2 Correct","Exactly 3 Correct")
        chart_data.cell(1,pattern_start,"Four-language correctness patterns")
        for j,label in enumerate(pattern_names,start=pattern_start): chart_data.cell(2,j,label)
        for idx,e in enumerate(outputs,start=3):
            chart_data.cell(idx,pattern_start-1,f"{e['model']} / {e['exp']}")
            for j,key in enumerate(("all_correct","all_wrong","exactly_1","exactly_2","exactly_3"),start=pattern_start): chart_data.cell(idx,j,e["agg"][key])
        patt=BarChart(); patt.type="bar"; patt.title="Four-language correctness patterns"; patt.add_data(Reference(chart_data,min_col=pattern_start,max_col=pattern_start+4,min_row=2,max_row=2+len(outputs)),titles_from_data=True); patt.set_categories(Reference(chart_data,min_col=pattern_start-1,min_row=3,max_row=2+len(outputs))); chart_data.add_chart(patt,"N56")
        cal_start=pattern_start+7
        chart_data.cell(1,cal_start,"Calibration Metrics (ECE)")
        for j,lang in enumerate(LANGS,start=cal_start): chart_data.cell(2,j,f"{CODES[lang]} ECE")
        for idx,e in enumerate(outputs,start=3):
            chart_data.cell(idx,cal_start-1,f"{e['model']} / {e['exp']}")
            for j,lang in enumerate(LANGS,start=cal_start): chart_data.cell(idx,j,e["stats"][lang]["ece"])
        cal_chart=BarChart(); cal_chart.type="bar"; cal_chart.title="ECE by language (lower is better)"; cal_chart.add_data(Reference(chart_data,min_col=cal_start,max_col=cal_start+3,min_row=2,max_row=2+len(outputs)),titles_from_data=True); cal_chart.set_categories(Reference(chart_data,min_col=cal_start-1,min_row=3,max_row=2+len(outputs))); chart_data.add_chart(cal_chart,"N74")
    if pairs_out:
        comp_chart=BarChart(); comp_chart.type="bar"; comp_chart.title="Pairwise correctness vs canonical answer agreement"; comp_chart.x_axis.scaling.max=1
        comp_chart.add_data(Reference(comps,min_col=8,max_col=9,min_row=1,max_row=comps.max_row),titles_from_data=True); comp_chart.set_categories(Reference(comps,min_col=3,min_row=2,max_row=comps.max_row)); comps.add_chart(comp_chart,"N2")
    for ws in (dash,comps,chart_data):
        ws.freeze_panes="A2"; ws.auto_filter.ref=ws.dimensions
        for c in ws[1]: c.font=Font(bold=True); c.fill=header_fill; c.alignment=Alignment(wrap_text=True)
    src=wb.create_sheet("Source files"); src.append(["Source file","Rows scanned","Duplicate identical records ignored"])
    for x in source: src.append([x["path"],x["rows"],duplicate_count])
    src.append(["ECE bins",bins,"equal width [0,1], final bin includes 1"]); src.append(["NLL epsilon",EPS,"gold probability clipped below"])
    out.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix=out.stem+"_",suffix=".xlsx",dir=out.parent); os.close(fd)
    try:
        wb.save(tmp); check=load_workbook(tmp)
        required={"Dashboard","Language_Comparisons","Charts","Source files"}
        if not required.issubset(check.sheetnames): raise ValueError("Workbook sheet validation failed")
        for e in outputs:
            ws=check[e["sheet"]]
            written=sum(ws.cell(r,1).value is not None for r in range(3,ws.max_row+1))
            if ws["A1"].value!="Question ID" or written!=len(e["qids"]): raise ValueError(f"Prediction sheet validation failed: {e['sheet']}")
        check.close()
        try: os.replace(tmp,out)
        except PermissionError:
            alternate=out.with_name(out.stem+"_updated"+out.suffix); os.replace(tmp,alternate); out=alternate
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise
    return {"path":str(out),"model_experiment_sheets":len(outputs),"language_comparisons":len(pairs_out),"ece_bins":bins,"languages":list(LANGS)}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input-dir",default="results/predictions"); p.add_argument("--output",default="results/compiled_predictions.xlsx"); p.add_argument("--experiment-id",action="append"); p.add_argument("--permutation-id"); p.add_argument("--ece-bins",type=int,default=10); p.add_argument("--limit-questions",type=int,help="compile first N stable question IDs for a validation sample")
    a=p.parse_args()
    if a.ece_bins<1: raise SystemExit("--ece-bins must be >= 1")
    files=sorted(Path(a.input_dir).glob("*.csv"))
    if not files: raise SystemExit(f"No prediction CSV files in {a.input_dir}")
    records,keys,source,dups=load_predictions(files,set(a.experiment_id) if a.experiment_id else None,a.permutation_id)
    if a.limit_questions:
        chosen=set(sorted({q for key in keys for _,q in records[key]})[:a.limit_questions])
        for key in keys: records[key]={k:v for k,v in records[key].items() if k[1] in chosen}
    if not keys: raise SystemExit("No matching predictions found")
    print(json.dumps(build_workbook(records,keys,source,dups,Path(a.output),a.ece_bins),indent=2))

if __name__=="__main__": main()
