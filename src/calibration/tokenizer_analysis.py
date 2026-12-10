"""Tokenizer fragmentation summaries; whitespace units are proxies, not words."""
import numpy as np

def count_text(tokenizer,text):
    return len(tokenizer(text,add_special_tokens=False)["input_ids"])

def fragmentation(tokenizer, text):
    words=len(text.split())
    return {"token_count":count_text(tokenizer,text),"whitespace_units":words,"tokens_per_whitespace_unit":count_text(tokenizer,text)/max(words,1)}

def summarize(values):
    x=np.asarray(values,float)
    return {"n":len(x),"mean":float(x.mean()) if len(x) else None,"variance":float(x.var()) if len(x) else None,"median":float(np.median(x)) if len(x) else None}
