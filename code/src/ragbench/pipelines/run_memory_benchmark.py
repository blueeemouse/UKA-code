"""Run a method over conversation-level memory benchmark samples."""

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
from .prepare_tracking import prepare_with_metadata


def _doc_to_dict(document: Document) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "score": document.score,
        "text": document.text[:1000],
        "metadata": document.metadata,
    }


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


def _qa_query(sample: Sample, qa: dict[str, Any], qa_index: int) -> Query:
    qid = str(qa.get("qid") or f"{sample.qid}_q{qa_index}")
    metadata = dict(qa.get("metadata") or {})
    metadata.update(
        {
            "sample_id": sample.sample_id or sample.qid,
            "sample_qid": sample.qid,
            "dataset": sample.metadata.get("dataset"),
            "speaker_a": sample.metadata.get("speaker_a"),
            "speaker_b": sample.metadata.get("speaker_b"),
            "category": qa.get("category"),
            "supporting_doc_ids": qa.get("supporting_doc_ids", []),
            "qa_index": qa_index,
        }
    )
    return Query(qid=qid, question=str(qa.get("question") or ""), metadata=metadata)


def _gold_answers(qa: dict[str, Any]) -> list[str]:
    answers = qa.get("answers") or []
    if isinstance(answers, str):
        return [answers]
    return [str(answer) for answer in answers]


def _trace_token_totals(trace: Trace | None) -> tuple[int, int]:
    if trace is None:
        return 0, 0
    prompt_tokens = int(trace.token_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(trace.token_usage.get("completion_tokens", 0) or 0)
    return prompt_tokens, completion_tokens


def run_memory_benchmark(
    method: RAGMethod,
    samples: Iterable[Sample],
    output_dir: str | Path,
    run_id: str,
    *,
    include_categories: set[str] | None = None,
    max_questions: int | None = None,
    save_traces: bool = True,
    progress: bool = True,
    fail_on_prepare_error: bool = False,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Run ``method`` on memory benchmark samples.

    Each input sample is expected to represent one conversation/user history.
    The method is prepared once per sample and then asked to answer every QA in
    ``sample.qa_items`` unless ``prepare_only`` is set. This runner intentionally avoids benchmark quality
    metrics; full memory benchmark metrics such as lexical F1, LLM judge, ROUGE,
    METEOR, and semantic similarity should be computed from saved
    predictions/traces in a post-processing step.
    """

    output_dir = Path(output_dir)
    predictions_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    traces_dir = output_dir / "traces"
    metadata_dir = output_dir / "metadata"
    for directory in (predictions_dir, metrics_dir, traces_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pred_path = predictions_dir / f"{run_id}.jsonl"
    trace_path = traces_dir / f"{run_id}.jsonl"
    metric_path = metrics_dir / f"{run_id}.json"
    metadata_path = metadata_dir / f"{run_id}.jsonl"

    latencies: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    n_seen = 0
    category_counts: dict[str, int] = {}
    prepare_records = 0
    prepare_errors = 0
    prepare_token_usage_available = True
    prepare_latencies: list[float] = []
    prepare_llm_call_count_total = 0
    prepare_llm_latency_total_ms = 0.0
    prepare_llm_prompt_tokens_total = 0
    prepare_llm_completion_tokens_total = 0
    prepare_llm_total_tokens = 0

    samples_list = list(samples)
    iterator = tqdm(samples_list, desc=run_id, disable=not progress)

    t0 = time.perf_counter()
    with (
        pred_path.open("w", encoding="utf-8") as pred_file,
        trace_path.open("w", encoding="utf-8") as trace_file,
        metadata_path.open("w", encoding="utf-8") as metadata_file,
    ):
        for sample in iterator:
            sample_id = sample.sample_id or sample.qid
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
            if prepare_error is not None:
                prepare_errors += 1
                metadata_file.flush()
                if fail_on_prepare_error:
                    raise RuntimeError(
                        f"prepare failed for sample {sample_id!r} in run {run_id!r}: "
                        f"{prepare_error}"
                    )

            qa_items = sample.qa_items
            if prepare_only:
                qa_items = []
            if include_categories is not None:
                qa_items = [
                    qa for qa in qa_items if str(qa.get("category")) in include_categories
                ]

            for qa_index, qa in enumerate(qa_items):
                if max_questions is not None and n_seen >= max_questions:
                    break
                query = _qa_query(sample, qa, qa_index)
                gold_answers = _gold_answers(qa)
                trace = None
                if prepare_error is not None:
                    pred_text = ""
                    error = prepare_error
                else:
                    try:
                        answer, trace = method.answer(query)
                        pred_text = answer.text
                        error = None
                    except Exception as exc:
                        pred_text = ""
                        error = repr(exc)

                n_seen += 1

                category = str(qa.get("category") or "unknown")
                category_counts[category] = category_counts.get(category, 0) + 1

                if trace is not None and trace.latency_ms is not None:
                    latencies.append(trace.latency_ms)
                prompt_tokens, completion_tokens = _trace_token_totals(trace)
                prompt_tokens_total += prompt_tokens
                completion_tokens_total += completion_tokens

                pred_record = {
                    "sample_id": sample_id,
                    "qid": query.qid,
                    "question": query.question,
                    "gold_answers": gold_answers,
                    "prediction": pred_text,
                    "category": qa.get("category"),
                    "supporting_doc_ids": qa.get("supporting_doc_ids", []),
                    "error": error,
                }
                pred_file.write(json.dumps(pred_record, ensure_ascii=False) + "\n")

                if save_traces and trace is not None:
                    trace_prepare_metadata = {
                        key: value
                        for key, value in ingest_record.items()
                        if key not in {"record_type", "scope", "sample_id", "error"}
                    }
                    trace_prepare_metadata["prepare_scope"] = ingest_record["scope"]
                    trace_record = {
                        "sample_id": sample_id,
                        "qid": query.qid,
                        "retrieved_docs": [_doc_to_dict(doc) for doc in trace.retrieved_docs],
                        "reasoning_steps": trace.reasoning_steps,
                        "tool_calls": trace.tool_calls,
                        "prompt": trace.prompt,
                        "raw_completion": trace.raw_completion,
                        "token_usage": trace.token_usage,
                        "latency_ms": trace.latency_ms,
                        "extra": {**trace.extra, **trace_prepare_metadata},
                    }
                    trace_file.write(
                        json.dumps(trace_record, ensure_ascii=False, default=_json_default)
                        + "\n"
                    )

            cleanup_sample = getattr(method, "cleanup_sample", None)
            if cleanup_sample is not None:
                with suppress(Exception):
                    cleanup_sample(sample)

            if max_questions is not None and n_seen >= max_questions:
                break

    wall_s = time.perf_counter() - t0
    prepare_latency_total_ms = sum(prepare_latencies)
    inference_latency_total_ms = sum(latencies)
    metrics = {
        "run_id": run_id,
        "n_samples": len(samples_list),
        "n_questions": n_seen,
        "prepare_only": prepare_only,
        "category_counts": category_counts,
        "wall_clock_s": wall_s,
        "prepare_records": prepare_records,
        "prepare_errors": prepare_errors,
        "prepare_token_usage_available": prepare_token_usage_available and prepare_records > 0,
        "prepare_llm_call_count_total": prepare_llm_call_count_total,
        "prepare_llm_latency_total_ms": prepare_llm_latency_total_ms,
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
    metric_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
