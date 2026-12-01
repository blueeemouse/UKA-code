"""NLP metrics for memory benchmark answer evaluation.

The metric set mirrors the deterministic part of Memory-in-the-LLM-Era's
LOCOMO evaluation: token/set F1, ROUGE, BLEU, METEOR, and sentence embedding
cosine similarity. LLM-judge metrics are intentionally kept out of this module
so they can be run as a separate evaluation stage.
"""

from __future__ import annotations

from typing import Any

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer


_sentence_model_name: str | None = None
_sentence_model: SentenceTransformer | None = None
_bert_scorer: Any | None = None


def check_nltk_resources() -> None:
    missing = []
    for resource in ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/wordnet"):
        try:
            nltk.data.find(resource)
        except LookupError:
            missing.append(resource)

    if missing:
        raise RuntimeError(
            "Missing NLTK resources for memory evaluation: "
            + ", ".join(missing)
            + ". Download them before evaluation, for example: "
            "NLTK_DATA=/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data "
            ".venv-eval/bin/python -m nltk.downloader "
            "-d /raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data "
            "punkt punkt_tab wordnet"
        )


def load_sentence_model(model_name_or_path: str) -> SentenceTransformer:
    global _sentence_model
    global _sentence_model_name

    if _sentence_model is not None and _sentence_model_name == model_name_or_path:
        return _sentence_model

    _sentence_model = SentenceTransformer(model_name_or_path)
    _sentence_model_name = model_name_or_path
    return _sentence_model


def _tokenize(text: str) -> list[str]:
    return nltk.word_tokenize(str(text).lower())


def _set_f1(prediction_tokens: list[str], gold_tokens: list[str]) -> float:
    prediction_set = set(prediction_tokens)
    gold_set = set(gold_tokens)
    if not prediction_set or not gold_set:
        return 0.0
    precision = len(prediction_set & gold_set) / len(prediction_set)
    recall = len(prediction_set & gold_set) / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def lexical_metrics(prediction: str, gold: str) -> dict[str, float]:
    prediction = str(prediction or "")
    gold = str(gold or "")
    prediction_tokens = _tokenize(prediction)
    gold_tokens = _tokenize(gold)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = scorer.score(gold, prediction)
    smoothing = SmoothingFunction().method1
    bleu_weights = {
        "bleu1": (1.0, 0.0, 0.0, 0.0),
        "bleu2": (0.5, 0.5, 0.0, 0.0),
        "bleu3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "bleu4": (0.25, 0.25, 0.25, 0.25),
    }
    bleu_scores = {
        name: sentence_bleu([gold_tokens], prediction_tokens, weights=weights, smoothing_function=smoothing)
        if gold_tokens and prediction_tokens
        else 0.0
        for name, weights in bleu_weights.items()
    }

    return {
        "exact_match": float(prediction.strip().lower() == gold.strip().lower()),
        "f1": _set_f1(prediction_tokens, gold_tokens),
        "meteor": meteor_score([gold_tokens], prediction_tokens) if gold_tokens and prediction_tokens else 0.0,
        "rouge1_f": rouge_scores["rouge1"].fmeasure,
        "rouge2_f": rouge_scores["rouge2"].fmeasure,
        "rougeL_f": rouge_scores["rougeL"].fmeasure,
        **bleu_scores,
    }


def semantic_metrics(prediction: str, gold: str, model_name_or_path: str) -> dict[str, float]:
    prediction = str(prediction or "")
    gold = str(gold or "")
    if not prediction.strip() or not gold.strip():
        return {"similarity": 0.0}

    model = load_sentence_model(model_name_or_path)
    gold_embedding = model.encode([gold], show_progress_bar=False)[0]
    prediction_embedding = model.encode([prediction], show_progress_bar=False)[0]
    similarity = float(1 - cosine(gold_embedding, prediction_embedding))
    return {"similarity": similarity}


def bert_score_metrics(prediction: str, gold: str) -> dict[str, float]:
    prediction = str(prediction or "")
    gold = str(gold or "")
    if not prediction.strip() or not gold.strip():
        return {"bert_f1": 0.0}
    _, _, f1 = load_bert_scorer().score([gold], [prediction], verbose=False)
    return {"bert_f1": float(f1.item()) if f1 is not None else 0.0}


def load_bert_scorer() -> Any:
    """Load BERTScore's default English scorer once per evaluation process."""
    global _bert_scorer
    if _bert_scorer is None:
        from bert_score import BERTScorer

        _bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True)
    return _bert_scorer


def score_prediction(
    prediction: str,
    gold_answers: list[str],
    *,
    include_lexical: bool,
    include_semantic: bool,
    semantic_model: str,
) -> dict[str, Any]:
    best: dict[str, Any] = {"best_gold": None, "lexical": {}, "semantic": {}}
    best_value = float("-inf")

    for gold in gold_answers:
        metrics: dict[str, Any] = {"best_gold": gold, "lexical": {}, "semantic": {}}
        if include_lexical:
            metrics["lexical"] = lexical_metrics(prediction, gold)
        if include_semantic:
            metrics["semantic"] = semantic_metrics(prediction, gold, semantic_model)
            metrics["semantic"].update(bert_score_metrics(prediction, gold))

        # Prefer semantic similarity when available, otherwise lexical F1.
        selector = metrics["semantic"].get("similarity", metrics["lexical"].get("f1", 0.0))
        if selector > best_value:
            best_value = selector
            best = metrics

    return best


def average_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = sorted({key for item in items for key in item})
    return {key: float(np.mean([item[key] for item in items if key in item])) for key in keys}
