"""Run document-QA methods with one corpus preparation per run."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..core.method import RAGMethod
from ..core.types import Query, Sample, Trace
from ..metrics.em_f1 import aggregate, best_score
from .prepare_tracking import prepare_with_metadata
from .run_document_qa_benchmark import (
    _document_to_dict,
    _ensure_unique_sample_ids,
    _json_default,
    _trace_token_totals,
)


def _metric_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def _lcs_len(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0] * (len(right) + 1)
        for index, other in enumerate(right, start=1):
            if token == other:
                current[index] = previous[index - 1] + 1
            else:
                current[index] = max(previous[index], current[index - 1])
        previous = current
    return previous[-1]


def _long_form_score(prediction: str, gold: str) -> dict[str, float]:
    prediction_tokens = _metric_tokens(prediction)
    gold_tokens = _metric_tokens(gold)
    if not prediction_tokens or not gold_tokens:
        exact = float(prediction_tokens == gold_tokens)
        return {
            "rouge_l": exact,
            "token_precision": exact,
            "token_recall": exact,
            "pred_tokens": float(len(prediction_tokens)),
            "gold_tokens": float(len(gold_tokens)),
        }
    lcs = _lcs_len(prediction_tokens, gold_tokens)
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(gold_tokens)
    rouge_l = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "rouge_l": rouge_l,
        "token_precision": precision,
        "token_recall": recall,
        "pred_tokens": float(len(prediction_tokens)),
        "gold_tokens": float(len(gold_tokens)),
    }


def _long_form_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("rouge_l", "token_precision", "token_recall", "pred_tokens", "gold_tokens")
    buckets: dict[str, dict[str, list[float]]] = {"overall": {key: [] for key in keys}}
    for row in rows:
        bucket = str(row.get("type") or "unknown")
        buckets.setdefault(bucket, {key: [] for key in keys})
        score = _long_form_score(
            str(row.get("prediction") or ""),
            str((row.get("gold_answers") or [""])[0]),
        )
        for key in keys:
            buckets["overall"][key].append(score[key])
            buckets[bucket][key].append(score[key])

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "long_form": {key: mean(values) for key, values in buckets["overall"].items()},
        "long_form_by_type": {
            bucket: {key: mean(values) for key, values in scores.items()}
            for bucket, scores in buckets.items()
            if bucket != "overall"
        },
    }


def run_document_qa_global_benchmark(
    method: RAGMethod,
    samples: Iterable[Sample],
    corpus_sample: Sample,
    output_dir: str | Path,
    run_id: str,
    *,
    progress: bool = True,
    corpus_scope: str = "subset",
) -> dict[str, Any]:
    """Prepare one shared corpus, then answer every sample query.

    This lifecycle is intended for shared-corpus benchmarks such as
    GraphRAG-Bench medical/novel and MultiHop-RAG.  The existing
    ``run_document_qa_benchmark`` remains the per-sample lifecycle used by
    question-local datasets such as HotpotQA, TriviaQA, 2Wiki, and FRAMES.
    """
    output = Path(output_dir)
    predictions_dir = output / "predictions"
    traces_dir = output / "traces"
    metrics_dir = output / "metrics"
    metadata_dir = output / "metadata"
    for directory in (predictions_dir, traces_dir, metrics_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    predictions_path = predictions_dir / f"{run_id}.jsonl"
    traces_path = traces_dir / f"{run_id}.jsonl"
    metrics_path = metrics_dir / f"{run_id}.json"
    metadata_path = metadata_dir / f"{run_id}.jsonl"
    sample_list = list(samples)
    _ensure_unique_sample_ids(sample_list)
    corpus_doc_ids = [document.doc_id for document in corpus_sample.context_docs]
    for sample in sample_list:
        if [document.doc_id for document in sample.context_docs] != corpus_doc_ids:
            raise ValueError(
                "Subset-scoped runner requires every sample to reference the same corpus documents"
            )
    em_scores: list[float] = []
    f1_scores: list[float] = []
    latencies: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    errors = 0
    prepare_records = 0
    prepare_errors = 0
    prepare_token_usage_available = True
    prepare_latencies: list[float] = []
    prepare_llm_call_count_total = 0
    prepare_llm_latency_total_ms = 0.0
    prepare_llm_prompt_tokens_total = 0
    prepare_llm_completion_tokens_total = 0
    prepare_llm_total_tokens = 0
    prepare_vector_llm_prompt_tokens_total = 0
    prepare_vector_llm_completion_tokens_total = 0
    prepare_vector_llm_total_tokens = 0
    prepare_graph_llm_prompt_tokens_total = 0
    prepare_graph_llm_completion_tokens_total = 0
    prepare_graph_llm_total_tokens = 0
    prediction_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # This is the only prepare call for the entire subset.
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        ingest_record, prepare_error = prepare_with_metadata(
            method,
            corpus_sample,
            scope="corpus",
            use_corpus_prepare=True,
        )
        metadata_file.write(json.dumps(ingest_record, ensure_ascii=False) + "\n")
    prepare_records = 1
    prepare_latencies.append(float(ingest_record["prepare_latency_ms"]))
    prepare_token_usage_available = bool(ingest_record.get("prepare_token_usage_available", False))
    prepare_llm_call_count_total += int(ingest_record.get("prepare_llm_call_count", 0) or 0)
    prepare_llm_latency_total_ms += float(ingest_record.get("prepare_llm_latency_ms", 0.0) or 0.0)
    prepare_llm_prompt_tokens_total += int(ingest_record.get("prepare_llm_prompt_tokens", 0) or 0)
    prepare_llm_completion_tokens_total += int(ingest_record.get("prepare_llm_completion_tokens", 0) or 0)
    prepare_llm_total_tokens += int(ingest_record.get("prepare_llm_total_tokens", 0) or 0)
    prepare_vector_llm_prompt_tokens_total += int(ingest_record.get("prepare_vector_llm_prompt_tokens", 0) or 0)
    prepare_vector_llm_completion_tokens_total += int(ingest_record.get("prepare_vector_llm_completion_tokens", 0) or 0)
    prepare_vector_llm_total_tokens += int(ingest_record.get("prepare_vector_llm_total_tokens", 0) or 0)
    prepare_graph_llm_prompt_tokens_total += int(ingest_record.get("prepare_graph_llm_prompt_tokens", 0) or 0)
    prepare_graph_llm_completion_tokens_total += int(ingest_record.get("prepare_graph_llm_completion_tokens", 0) or 0)
    prepare_graph_llm_total_tokens += int(ingest_record.get("prepare_graph_llm_total_tokens", 0) or 0)
    if prepare_error is not None:
        prepare_errors = 1
        raise RuntimeError(f"prepare_corpus failed: {prepare_error}")
    trace_prepare_metadata = {
        key: value
        for key, value in ingest_record.items()
        if key not in {"record_type", "scope", "sample_id", "error"}
    }
    trace_prepare_metadata["prepare_scope"] = ingest_record["scope"]

    try:
        with predictions_path.open("w", encoding="utf-8") as predictions_file, traces_path.open(
            "w", encoding="utf-8"
        ) as traces_file:
            for sample in tqdm(sample_list, desc=run_id, disable=not progress):
                sample_id = sample.sample_id or sample.qid
                trace: Trace | None = None
                prediction = ""
                error: str | None = None
                try:
                    query = Query(
                        qid=sample.qid,
                        question=sample.question,
                        metadata={
                            **sample.metadata,
                            "sample_id": sample_id,
                            "supporting_doc_ids": sample.supporting_doc_ids,
                            "corpus_scope": corpus_scope,
                        },
                    )
                    answer, trace = method.answer(query)
                    prediction = answer.text
                except Exception as exc:
                    error = repr(exc)
                    errors += 1

                em, f1 = best_score(prediction, sample.answers)
                em_scores.append(em)
                f1_scores.append(f1)
                if trace is not None and trace.latency_ms is not None:
                    latencies.append(trace.latency_ms)
                prompt_tokens, completion_tokens = _trace_token_totals(trace)
                prompt_tokens_total += prompt_tokens
                completion_tokens_total += completion_tokens
                prediction_row = {
                    "sample_id": sample_id,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold_answers": sample.answers,
                    "prediction": prediction,
                    "supporting_doc_ids": sample.supporting_doc_ids,
                    "type": sample.metadata.get("type"),
                    "error": error,
                    "em": em,
                    "f1": f1,
                    "corpus_scope": corpus_scope,
                }
                prediction_rows.append(prediction_row)
                predictions_file.write(json.dumps(prediction_row, ensure_ascii=False) + "\n")
                if trace is not None:
                    traces_file.write(
                        json.dumps(
                            {
                                "sample_id": sample_id,
                                "qid": sample.qid,
                                "retrieved_docs": [_document_to_dict(document) for document in trace.retrieved_docs],
                                "prompt": trace.prompt,
                                "raw_completion": trace.raw_completion,
                                "token_usage": trace.token_usage,
                                "latency_ms": trace.latency_ms,
                                "extra": {
                                    **trace.extra,
                                    **trace_prepare_metadata,
                                    "corpus_scope": corpus_scope,
                                },
                            },
                            ensure_ascii=False,
                            default=_json_default,
                        )
                        + "\n"
                    )
    finally:
        # Cleanup happens once, after all queries, not after each query.
        method.cleanup_corpus(corpus_sample)

    metrics = {
        "run_id": run_id,
        "n_samples": len(sample_list),
        "n_errors": errors,
        "corpus_scope": corpus_scope,
        "corpus_sample_id": corpus_sample.sample_id or corpus_sample.qid,
        "n_corpus_documents": len(corpus_sample.context_docs),
        "wall_clock_s": time.perf_counter() - t0,
        "prepare_records": prepare_records,
        "prepare_errors": prepare_errors,
        "prepare_token_usage_available": prepare_token_usage_available and prepare_records > 0,
        "prepare_llm_call_count_total": prepare_llm_call_count_total,
        "prepare_llm_latency_total_ms": prepare_llm_latency_total_ms,
        "prepare_vector_llm_prompt_tokens_total": prepare_vector_llm_prompt_tokens_total,
        "prepare_vector_llm_completion_tokens_total": prepare_vector_llm_completion_tokens_total,
        "prepare_vector_llm_total_tokens": prepare_vector_llm_total_tokens,
        "prepare_graph_llm_prompt_tokens_total": prepare_graph_llm_prompt_tokens_total,
        "prepare_graph_llm_completion_tokens_total": prepare_graph_llm_completion_tokens_total,
        "prepare_graph_llm_total_tokens": prepare_graph_llm_total_tokens,
        "qa": aggregate(em_scores, f1_scores),
    }
    prepare_latency_total_ms = sum(prepare_latencies)
    inference_latency_total_ms = sum(latencies)
    metrics.update(
        {
            "prepare_latency_total_ms": prepare_latency_total_ms,
            "prepare_latency_avg_ms": (prepare_latency_total_ms / len(prepare_latencies)) if prepare_latencies else None,
            "prepare_prompt_tokens_total": prepare_llm_prompt_tokens_total,
            "prepare_completion_tokens_total": prepare_llm_completion_tokens_total,
            "prepare_total_tokens": prepare_llm_total_tokens,
            "inference_latency_total_ms": inference_latency_total_ms,
            "inference_latency_avg_ms": (inference_latency_total_ms / len(latencies)) if latencies else None,
            "inference_prompt_tokens_total": prompt_tokens_total,
            "inference_completion_tokens_total": completion_tokens_total,
            "inference_total_tokens": prompt_tokens_total + completion_tokens_total,
        }
    )
    metrics.update(_long_form_metrics(prediction_rows))
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
