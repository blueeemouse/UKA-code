"""Run a memory-method document-QA variant without touching memory benchmarks."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..core.method import RAGMethod
from ..core.types import Document, Query, Sample, Trace
from ..metrics.em_f1 import aggregate, best_score
from .prepare_tracking import prepare_with_metadata


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def _document_to_dict(document: Document) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "score": document.score,
        "text": document.text[:1000],
        "metadata": document.metadata,
    }


def _trace_token_totals(trace: Trace | None) -> tuple[int, int]:
    """Return the common per-query inference token totals."""
    if trace is None:
        return 0, 0
    usage = trace.token_usage or {}
    return (
        int(usage.get("prompt_tokens", 0) or 0),
        int(usage.get("completion_tokens", 0) or 0),
    )


def _ensure_unique_sample_ids(samples: list[Sample]) -> None:
    """Give duplicate raw qids stable runtime identities.

    The benchmark qid remains unchanged in output.  This only prevents
    sample-local runtimes, traces, and prediction joins from colliding when a
    source dataset contains duplicate ids (currently one Novel row pair).
    """
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.qid] = counts.get(sample.qid, 0) + 1

    for row_index, sample in enumerate(samples):
        if counts[sample.qid] > 1:
            sample.sample_id = f"{sample.qid}__row{row_index:04d}"


def run_document_qa_benchmark(
    method: RAGMethod,
    samples: Iterable[Sample],
    output_dir: str | Path,
    run_id: str,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    """Prepare an isolated document memory per question and score EM/F1."""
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
    t0 = time.perf_counter()
    sample_list = list(samples)
    _ensure_unique_sample_ids(sample_list)

    with (
        predictions_path.open("w", encoding="utf-8") as predictions_file,
        traces_path.open("w", encoding="utf-8") as traces_file,
        metadata_path.open("w", encoding="utf-8") as metadata_file,
    ):
        for sample in tqdm(sample_list, desc=run_id, disable=not progress):
            sample_id = sample.sample_id or sample.qid
            trace: Trace | None = None
            prediction = ""
            error: str | None = None
            try:
                ingest_record, prepare_error = prepare_with_metadata(
                    method,
                    sample,
                    scope="sample",
                )
                metadata_file.write(json.dumps(ingest_record, ensure_ascii=False) + "\n")
                prepare_records += 1
                prepare_latencies.append(float(ingest_record["prepare_latency_ms"]))
                prepare_token_usage_available &= bool(ingest_record.get("prepare_token_usage_available", False))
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
                    prepare_errors += 1
                    error = prepare_error
                    errors += 1
                else:
                    query = Query(
                        qid=sample.qid,
                        question=sample.question,
                        metadata={
                            **sample.metadata,
                            "sample_id": sample_id,
                            "supporting_doc_ids": sample.supporting_doc_ids,
                        },
                    )
                    try:
                        answer, trace = method.answer(query)
                        prediction = answer.text
                    except Exception as exc:
                        error = repr(exc)
                        errors += 1
            except Exception as exc:
                error = repr(exc)
                errors += 1
            finally:
                cleanup = getattr(method, "cleanup_sample", None)
                if cleanup is not None:
                    with suppress(Exception):
                        cleanup(sample)

            em, f1 = best_score(prediction, sample.answers)
            em_scores.append(em)
            f1_scores.append(f1)
            if trace is not None and trace.latency_ms is not None:
                latencies.append(trace.latency_ms)
            prompt_tokens, completion_tokens = _trace_token_totals(trace)
            prompt_tokens_total += prompt_tokens
            completion_tokens_total += completion_tokens
            predictions_file.write(json.dumps({
                "sample_id": sample_id,
                "qid": sample.qid,
                "question": sample.question,
                "gold_answers": sample.answers,
                "prediction": prediction,
                "supporting_doc_ids": sample.supporting_doc_ids,
                "error": error,
                "em": em,
                "f1": f1,
            }, ensure_ascii=False) + "\n")
            if trace is not None:
                trace_prepare_metadata = {
                    key: value
                    for key, value in ingest_record.items()
                    if key not in {"record_type", "scope", "sample_id", "error"}
                }
                trace_prepare_metadata["prepare_scope"] = ingest_record["scope"]
                traces_file.write(json.dumps({
                    "sample_id": sample_id,
                    "qid": sample.qid,
                    "retrieved_docs": [_document_to_dict(document) for document in trace.retrieved_docs],
                    "prompt": trace.prompt,
                    "raw_completion": trace.raw_completion,
                    "token_usage": trace.token_usage,
                    "latency_ms": trace.latency_ms,
                    "extra": {**trace.extra, **trace_prepare_metadata},
                }, ensure_ascii=False, default=_json_default) + "\n")

    metrics = {
        "run_id": run_id,
        "n_samples": len(sample_list),
        "n_errors": errors,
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
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
