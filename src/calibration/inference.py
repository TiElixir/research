"""Model adapter and conditional sequence scoring."""
from __future__ import annotations
import gc, time
from typing import Any
import numpy as np
from packaging.version import Version
from .dataset import LABELS

def render_prompt(tokenizer: Any, prompt: str, system: str | None=None) -> str:
    """Render a user prompt (and optional explicit system message) through the model chat template, when available.

    With system=None the template's own default applies (for Qwen2.5 that is an English system message)."""
    if getattr(tokenizer,"chat_template",None):
        messages=([{"role":"system","content":system}] if system else [])+[{"role":"user","content":prompt}]
        return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    return (system+"\n\n"+prompt) if system else prompt

def candidate_sequence_lengths(tokenizer: Any, prompt: str, candidates: list[str] | None=None, system: str | None=None) -> list[int]:
    """Count complete rendered input plus each scored candidate continuation."""
    rendered=render_prompt(tokenizer,prompt,system)
    candidates=candidates or [" A"," B"," C"," D"]
    lengths=[]
    for candidate in candidates:
        prefix,target=candidate_token_ids(tokenizer,rendered,candidate)
        lengths.append(len(prefix)+len(target))
    return lengths

def normalize_scores(scores: list[float]) -> list[float]:
    x=np.asarray(scores,dtype=float)
    if x.shape != (4,): raise ValueError(f"expected four candidate scores, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        bad=[LABELS[i] for i,value in enumerate(x) if not np.isfinite(value)]
        raise ValueError(f"non-finite candidate log-probability for label(s) {bad}; model logits may be NaN/Inf. Check supported GPU/PyTorch architecture and try precision: bf16 or fp32.")
    p=np.exp(x-np.max(x)); p/=p.sum()
    return p.tolist()

def quantization_settings(name: str, compute_dtype: str, double_quant: bool=True) -> dict[str, Any] | None:
    """Return explicit Transformers NF4 settings, or None for unquantized weights."""
    if name in ("none",None): return None
    if name not in ("nf4","4bit"): raise ValueError("quantization must be none or nf4")
    dtype_map={"fp16":"float16","bf16":"bfloat16"}
    if compute_dtype not in dtype_map: raise ValueError("NF4 compute_dtype must be fp16 or bf16")
    return {"load_in_4bit":True,"bnb_4bit_quant_type":"nf4","bnb_4bit_use_double_quant":bool(double_quant),"bnb_4bit_compute_dtype":dtype_map[compute_dtype]}

def candidate_token_ids(tokenizer: Any, prompt: str, candidate: str) -> tuple[list[int], list[int]]:
    """Return full prompt and candidate tokenization; candidate tokens are not assumed atomic."""
    full=tokenizer(prompt + candidate, add_special_tokens=False)["input_ids"]
    prefix=tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if full and isinstance(full[0], list): full=full[0]
    if prefix and isinstance(prefix[0], list): prefix=prefix[0]
    common=0
    while common < min(len(prefix),len(full)) and prefix[common] == full[common]: common+=1
    if common == len(prefix): return list(prefix), list(full[common:])
    # If retokenization merges a suffix of the prompt with the answer boundary,
    # score only the continuation after the longest shared prefix. The prompt
    # is still conditioned by those shared tokens, and no candidate tokens drop.
    if common == 0: raise ValueError("candidate and prompt have no stable token prefix")
    return list(full[:common]), list(full[common:])

def score_sequences(model: Any, tokenizer: Any, prompt: str, candidates: list[str], device: Any) -> list[float]:
    import torch
    scores=[]
    for candidate in candidates:
        ids, target=candidate_token_ids(tokenizer,prompt,candidate)
        if not target: raise ValueError(f"Candidate {candidate!r} tokenized to no continuation tokens")
        input_ids=torch.tensor([ids+target],device=device)
        with torch.inference_mode(): logits=model(input_ids=input_ids).logits[0]
        start=len(ids)-1
        # Accumulate in fp32 for stable log-softmax even when model weights are
        # fp16/bf16. Detect invalid model outputs at the source, not later when
        # probabilities are normalized.
        selected=logits[start:start+len(target)].float()
        if selected.shape[0] != len(target):
            raise ValueError(f"Model returned {selected.shape[0]} scoring positions for {len(target)} candidate tokens")
        if not torch.isfinite(selected).all():
            raise FloatingPointError(f"Model produced NaN/Inf logits while scoring candidate {candidate!r}; check GPU/PyTorch compatibility or try bf16/fp32.")
        logp=torch.log_softmax(selected,dim=-1)
        score=logp[torch.arange(len(target),device=logp.device),torch.tensor(target,device=logp.device)].sum()
        scores.append(float(score.item()))
    return scores

class HuggingFaceAdapter:
    def __init__(self, model_id: str, revision: str="main", precision: str="fp16", quantization: str="none", offline: bool=False, trust_remote_code: bool=False, cache_dir: str | None=None, double_quant: bool=True, device_map: str="auto", allow_cpu_offload: bool=False):
        self.model_id=model_id; self.revision=revision; self.precision=precision; self.quantization=quantization; self.offline=offline; self.trust_remote_code=trust_remote_code; self.cache_dir=cache_dir; self.double_quant=double_quant; self.device_map=device_map; self.allow_cpu_offload=allow_cpu_offload
        self.model=self.tokenizer=None
    def load(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as e: raise RuntimeError("Inference dependencies missing. Install with pip install -e .[inference]") from e
        dtype={"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}.get(self.precision)
        if dtype is None: raise ValueError("precision must be fp16, bf16, or fp32")
        if self.quantization in ("nf4","4bit") and self.allow_cpu_offload:
            raise RuntimeError("NF4 CPU/disk offload is not supported by this pipeline: bitsandbytes 4-bit weights cannot use the current Transformers/Accelerate CPU dispatch path. Set allow_cpu_offload: false and use an explicit GPU-only device_map, or reduce model size/context/VRAM use.")
        from transformers import __version__ as transformers_version
        from pathlib import Path
        import json
        config_path=Path(self.model_id)/"config.json"
        if config_path.is_file():
            try: model_type=json.loads(config_path.read_text(encoding="utf8")).get("model_type")
            except (OSError,json.JSONDecodeError): model_type=None
            if model_type=="gemma3" and Version(transformers_version)<Version("4.50.0"):
                raise RuntimeError(f"Gemma 3 requires Transformers >=4.50.0 (installed {transformers_version}). Upgrade with `python -m pip install --upgrade 'transformers>=4.50'`.")
        if torch.cuda.is_available():
            capability=torch.cuda.get_device_capability()
            arch=f"sm_{capability[0]}{capability[1]}"
            supported=torch.cuda.get_arch_list()
            if arch not in supported:
                raise RuntimeError(f"Installed PyTorch {torch.__version__} does not include support for this GPU ({arch}; {torch.cuda.get_device_name()}). It may produce invalid logits. Install a PyTorch CUDA build supporting {arch} or run on CPU before starting an experiment.")
        kwargs={"revision":self.revision,"local_files_only":self.offline,"trust_remote_code":self.trust_remote_code}
        if self.cache_dir: kwargs["cache_dir"]=self.cache_dir
        try:
            self.tokenizer=AutoTokenizer.from_pretrained(self.model_id,**kwargs)
            model_kwargs={**kwargs,"device_map":self.device_map,"dtype":dtype}
            settings=quantization_settings(self.quantization,self.precision,self.double_quant)
            if settings:
                if not torch.cuda.is_available(): raise RuntimeError("4-bit bitsandbytes inference requires a supported CUDA GPU; CPU fallback for NF4 is not supported by this pipeline.")
                try:
                    import bitsandbytes  # noqa: F401
                except ImportError as e: raise RuntimeError("NF4 quantization requires bitsandbytes. Install a CUDA-compatible build: `python -m pip install bitsandbytes` (Linux is best supported).") from e
                model_kwargs["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=self.double_quant,bnb_4bit_compute_dtype=dtype)
            self.model=AutoModelForCausalLM.from_pretrained(self.model_id,**model_kwargs).eval()
        except Exception as e:
            msg=str(e)
            if "out of memory" in msg.lower() or "cuda error: memory allocation" in msg.lower(): hint="Insufficient device memory; the model may exceed available VRAM. Use explicit NF4 if configured, reduce context, or enable supported CPU offload in model config. Precision/quantization were not changed automatically."
            elif "dispatched on the cpu" in msg.lower() or "cpu or the disk" in msg.lower(): hint="Quantized layers do not fit in VRAM. Enable allow_cpu_offload in the model YAML. CPU-offloaded inference is supported but can be substantially slower and requires enough system RAM."
            elif "bitsandbytes" in msg.lower(): hint="NF4 backend/dependency unavailable. Install a bitsandbytes build compatible with this platform, PyTorch, and CUDA."
            if "gated" in msg.lower() or "401" in msg: hint="Model access is gated or unauthorized; accept its license and run `hf auth login`, or configure another model explicitly."
            elif "hint" not in locals(): hint="Check model ID, local files, dependencies, and hardware compatibility."
            raise RuntimeError(f"Could not load requested model {self.model_id}@{self.revision}: {hint}\n{e}") from e
        return self
    def predict(self, prompt: str, max_length: int=2048, system: str | None=None) -> dict[str, Any]:
        if self.model is None: raise RuntimeError("Model is not loaded")
        prompt_text=render_prompt(self.tokenizer,prompt,system)
        started=time.perf_counter()
        device=next(self.model.parameters()).device
        scores=score_sequences(self.model,self.tokenizer,prompt_text,[" A"," B"," C"," D"],device)
        probs=normalize_scores(scores); pred=LABELS[int(np.argmax(probs))]
        input_ids=self.tokenizer(prompt_text,add_special_tokens=False)["input_ids"]
        if input_ids and isinstance(input_ids[0],list): input_ids=input_ids[0]
        in_tokens=len(input_ids)
        candidate_lengths=[]
        for candidate in [" A"," B"," C"," D"]:
            prefix,target=candidate_token_ids(self.tokenizer,prompt_text,candidate)
            candidate_lengths.append(len(prefix)+len(target))
        if max(candidate_lengths)>max_length: raise ValueError(f"Rendered prompt plus answer candidate has {max(candidate_lengths)} tokens, exceeding max_length={max_length}")
        return {"scores":scores,"probabilities":probs,"predicted_label":pred,"confidence":max(probs),"inference_seconds":time.perf_counter()-started,"prompt_tokens":in_tokens,"completion_tokens":1,"prompt":prompt_text}
    def close(self):
        self.model=None; self.tokenizer=None; gc.collect()
        try:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except ImportError: pass
