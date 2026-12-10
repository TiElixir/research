"""Canonical JSONL dataset loading and validation."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

CONDITIONS = ("english", "hindi", "romanized_hindi", "hinglish")
LABELS = ("A", "B", "C", "D")

class DatasetError(ValueError):
    pass

def validate_record(row: dict[str, Any], line: int = 1) -> list[str]:
    errors: list[str] = []
    prefix = f"line {line}"
    if not isinstance(row.get("question_id"), str) or not row["question_id"].strip(): errors.append(f"{prefix}: missing question_id")
    if not isinstance(row.get("subject"), str) or not row["subject"].strip(): errors.append(f"{prefix}: missing subject")
    gold = row.get("gold_answer")
    if gold not in LABELS: errors.append(f"{prefix}: gold_answer must be one of {LABELS}")
    for lang in CONDITIONS:
        obj = row.get(lang)
        if obj is None or (isinstance(obj,dict) and not obj.get("question") and not obj.get("options")): continue
        if not isinstance(obj, dict) or not isinstance(obj.get("question"), str) or not obj["question"].strip():
            errors.append(f"{prefix}: {lang}.question missing")
            continue
        opts = obj.get("options")
        if not isinstance(opts, dict) or set(opts) != set(LABELS) or any(not isinstance(opts.get(k), str) or not opts[k].strip() for k in LABELS):
            errors.append(f"{prefix}: {lang}.options must have nonempty A, B, C, D")
    identities = row.get("answer_identities")
    if identities is not None and (not isinstance(identities, dict) or set(identities) != set(LABELS) or len(set(identities.values())) != 4):
        errors.append(f"{prefix}: answer_identities must map A-D to four unique identities")
    return errors

def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(f"Dataset not found: {path}")
    rows=[]; seen=set(); errors=[]
    text=path.read_text(encoding="utf-8-sig")
    # Accept canonical JSONL, a JSON array, or a wrapped {"questions": [...]} file.
    try:
        parsed=json.loads(text)
        source=parsed.get("questions") if isinstance(parsed,dict) and isinstance(parsed.get("questions"),list) else parsed
        if isinstance(source,list): rows=source
        else: raise json.JSONDecodeError("Expected a JSON array", text, 0)
    except json.JSONDecodeError:
        for n,line in enumerate(text.splitlines(),1):
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e: errors.append(f"line {n}: invalid JSON: {e}")
    normalized=[]
    for n,row in enumerate(rows,1):
        if not isinstance(row,dict): errors.append(f"item {n}: record must be an object"); continue
        row=normalize_record(row)
        errors.extend(validate_record(row,n))
        qid=row.get("question_id")
        if qid in seen: errors.append(f"item {n}: duplicate question_id {qid!r}")
        seen.add(qid); normalized.append(row)
    if errors: raise DatasetError("Dataset validation failed:\n- " + "\n- ".join(errors))
    return normalized

def normalize_record(row: dict[str, Any]) -> dict[str, Any]:
    """Map supplied English / English+Hindi JSON schema into the canonical shape.

    Only available language text is copied. Missing Romanized Hindi/Hinglish are
    not fabricated; these variants must be supplied by a human annotator before
    the default four-condition experiment can run.
    """
    if "english" in row:
        result=dict(row)
        if "gold_answer" not in result and "correct_option" in result: result["gold_answer"]=result["correct_option"]
        result.setdefault("answer_identities", {label: label for label in LABELS})
        return result
    result={"question_id":row.get("question_id"),"subject":row.get("subject",row.get("source_dataset","unspecified")),"gold_answer":row.get("correct_option"),"answer_identities":{label:label for label in LABELS},"dataset_version":row.get("dataset_version",row.get("source_dataset","unspecified")),"translation_verified":False,"source_dataset":row.get("source_dataset")}
    if isinstance(row.get("question_en"),str) and isinstance(row.get("options_en"),dict): result["english"]={"question":row["question_en"],"options":row["options_en"]}
    if isinstance(row.get("question_hi"),str) and isinstance(row.get("options_hi"),dict): result["hindi"]={"question":row["question_hi"],"options":row["options_hi"]}
    if isinstance(row.get("romanized_hindi"),dict): result["romanized_hindi"]=row["romanized_hindi"]
    if isinstance(row.get("hinglish"),dict): result["hinglish"]=row["hinglish"]
    metadata=row.get("translation_metadata")
    if isinstance(metadata,dict): result["translation_metadata"]=metadata
    return result

def validation_report(path: str | Path) -> dict[str, Any]:
    rows=load_dataset(path)
    availability={lang:sum(bool(lang in r and r[lang]["question"].strip()) for r in rows) for lang in CONDITIONS}
    return {"valid": True, "path": str(path), "questions": len(rows), "conditions": list(CONDITIONS), "available_questions_by_condition":availability,"verified": sum(bool(r.get("translation_verified", False)) for r in rows), "unverified": sum(not bool(r.get("translation_verified", False)) for r in rows), "dataset_version": sorted({str(r.get("dataset_version", "unspecified")) for r in rows})}
