"""Option order transformations preserving canonical answer identity."""
from __future__ import annotations
import random
from typing import Any
from .dataset import LABELS

def permute_options(record: dict[str, Any], language: str, order: list[str]) -> dict[str, Any]:
    if len(order) != 4 or set(order) != set(LABELS): raise ValueError("order must be a permutation of A-D")
    source=record[language]["options"]
    identity=record.get("answer_identities", {k:k for k in LABELS})
    gold_identity=identity[record["gold_answer"]]
    options={label: source[original] for label, original in zip(LABELS, order)}
    identities={label: identity[original] for label, original in zip(LABELS, order)}
    gold=next(label for label, value in identities.items() if value == gold_identity)
    return {"question": record[language]["question"], "options": options, "answer_identities": identities, "gold_label": gold, "gold_identity": gold_identity}

def make_permutations(count: int, seed: int) -> list[list[str]]:
    if count < 1: raise ValueError("permutation count must be positive")
    rng=random.Random(seed); base=list(LABELS); out=[base]
    while len(out)<count:
        p=base.copy(); rng.shuffle(p)
        if p not in out: out.append(p)
        if count > 24: out.append(base.copy())
    return out[:count]
