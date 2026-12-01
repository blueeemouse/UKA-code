"""SQuAD/HotpotQA-style Exact Match and token-level F1.

Implementation mirrors the official HotpotQA evaluation script
(https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WS = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> tuple[float, float, float]:
    """Returns (f1, precision, recall) on whitespace-tokenized normalized text."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        # Match HotpotQA reference behaviour: agree on yes/no/noanswer corner cases.
        if pred_tokens == gold_tokens:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall


def best_score(prediction: str, golds: Iterable[str]) -> tuple[float, float]:
    """Best EM/F1 over a list of acceptable gold answers."""
    best_em = 0.0
    best_f1 = 0.0
    for g in golds:
        best_em = max(best_em, exact_match(prediction, g))
        f1, _, _ = f1_score(prediction, g)
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def aggregate(em_list: list[float], f1_list: list[float]) -> dict[str, float]:
    n = max(1, len(em_list))
    return {
        "em": sum(em_list) / n,
        "f1": sum(f1_list) / n,
        "n": float(n),
    }
