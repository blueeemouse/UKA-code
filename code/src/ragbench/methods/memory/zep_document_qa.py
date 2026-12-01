"""Async Graphiti helpers for the isolated Zep Document-QA variant."""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

from ...metrics.em_f1 import aggregate, best_score
from ._run_zep_async import (
    _ExtractionPreviousContextBudget,
    build_search_config,
    create_graphiti,
    extract_docs,
    format_ingest_stats,
    get_graphiti_llm_usage,
    reset_graphiti_llm_usage,
    search_ctx,
)
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    render_ingest_document,
    truncate_rendered_document,
)

DOCUMENT_SOURCE_DESCRIPTION = (
    "Reference document for factual question answering. This source is not a "
    "conversation and contains no user or assistant identity."
)
DOCUMENT_EXTRACTION_INSTRUCTIONS = (
    "Extract only entities, relations, dates, quantities, and atomic facts explicitly "
    "supported by this reference document. Do not infer user preferences, intentions, "
    "assistant identity, or unstated relationships."
)


def _qa_context_limits(method_config: dict[str, Any]) -> dict[str, int | None]:
    """Return QA context limits in the Memory-in/source ordering."""
    return {
        "edge_limit": int(method_config.get("context_edges_limit", 2)),
        "node_limit": int(method_config.get("context_nodes_limit", 2)),
        "episode_limit": int(method_config.get("context_episodes_limit", 1)),
        "community_limit": int(method_config.get("context_communities_limit", 0)),
    }


def _loaded_graph_state(method_config: dict[str, Any]) -> dict[str, Any] | None:
    """Return runner-supplied graph state when load-only mode is enabled."""
    if not method_config.get("load_existing_graph"):
        return None
    state = method_config.get("_loaded_graph_state")
    if not isinstance(state, dict):
        raise ValueError("load_existing_graph requires a validated _loaded_graph_state")
    if state.get("status") != "complete":
        raise ValueError("cannot load a graph state that is not marked complete")
    return state


def _safe_group_id(corpus_id: str, run_id: str) -> str:
    """Make a run-isolated Graphiti group id without changing benchmark ids."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", f"{corpus_id}__{run_id}")


async def process_document_qa_sample(
    sample,
    graphiti,
    answer_client,
    pred_file,
    trace_file,
    llm_model: str,
    answer_max_tokens: int,
    *,
    answer_extra_body: dict[str, Any] | None = None,
    answer_prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT,
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT,
    ingest_tokenizer=None,
    ingest_document_token_budget: int | None = None,
    extraction_budgeter: _ExtractionPreviousContextBudget | None = None,
    retrieval_top_k: int = 5,
    context_limits: dict[str, int | None] | None = None,
    load_existing_graph: bool = False,
    loaded_group_ids: set[str] | None = None,
    context_renderer: Any | None = None,
    prepare_only: bool = False,
):
    from graphiti_core.nodes import EpisodeType

    sample_id = sample.sample_id or sample.qid
    if load_existing_graph and (loaded_group_ids is None or sample_id not in loaded_group_ids):
        raise ValueError(f"graph state does not contain sample group_id {sample_id!r}")
    # Graphiti requires a datetime. Sources are coeval so loader order never denotes recency.
    reference_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    reset_graphiti_llm_usage(graphiti)
    t0 = time.perf_counter()
    add_calls, add_failures = 0, []
    truncations: list[dict[str, Any]] = []
    ingestion_budget_summary: dict[str, Any] | None = None
    if extraction_budgeter is not None:
        ingestion_budget_summary = {
            "input_budget_tokens": extraction_budgeter.input_budget_tokens,
            "documents_considered": 0,
            "documents_with_previous_trim": 0,
            "documents_current_only_over_budget": 0,
            "max_current_only_input_tokens": 0,
            "max_request_input_tokens_sent": 0,
        }
    for document in ([] if load_existing_graph else sample.context_docs):
        if not document.text.strip():
            continue
        try:
            prepared_document, truncation = truncate_rendered_document(
                document,
                tokenizer=ingest_tokenizer,
                token_budget=ingest_document_token_budget,
            )
            if truncation is not None:
                truncations.append(truncation)
            episode_body = render_ingest_document(prepared_document)
            add_kwargs: dict[str, Any] = {}
            if extraction_budgeter is not None:
                previous_episode_uuids, audit = await extraction_budgeter.select_previous_episode_uuids(
                    graphiti=graphiti,
                    episode_body=episode_body,
                    reference_time=reference_time,
                    group_id=sample_id,
                    source=EpisodeType.text,
                )
                add_kwargs["previous_episode_uuids"] = previous_episode_uuids
                assert ingestion_budget_summary is not None
                ingestion_budget_summary["documents_considered"] += 1
                ingestion_budget_summary["documents_with_previous_trim"] += int(
                    audit["dropped_previous_count"] > 0
                )
                ingestion_budget_summary["documents_current_only_over_budget"] += int(
                    audit["current_turn_exceeds_budget"]
                )
                ingestion_budget_summary["max_current_only_input_tokens"] = max(
                    ingestion_budget_summary["max_current_only_input_tokens"],
                    audit["current_only_input_tokens"],
                )
                ingestion_budget_summary["max_request_input_tokens_sent"] = max(
                    ingestion_budget_summary["max_request_input_tokens_sent"],
                    audit["request_input_tokens_sent"],
                )
            await graphiti.add_episode(
                name=f"Document {document.doc_id}",
                episode_body=episode_body,
                source=EpisodeType.text,
                source_description=DOCUMENT_SOURCE_DESCRIPTION,
                reference_time=reference_time,
                group_id=sample_id,
                custom_extraction_instructions=DOCUMENT_EXTRACTION_INSTRUCTIONS,
                **add_kwargs,
            )
            add_calls += 1
        except Exception as exc:
            add_failures.append({"source_id": document.doc_id, "error": str(exc)})

    ingest_stats = format_ingest_stats(
        (time.perf_counter() - t0) * 1000.0,
        get_graphiti_llm_usage(graphiti),
    )
    ingest_record = {
        "record_type": "ingest",
        "scope": "sample",
        "sample_id": sample_id,
        "error": None,
        "add_episode_call_count": add_calls,
        "add_episode_failure_count": len(add_failures),
        "graph_reused": load_existing_graph,
        **ingest_stats,
    }

    # Keep prepare-only runs on the identical ingestion path, then stop before
    # search and answer generation. The default path below remains unchanged.
    if prepare_only:
        return {"prompt_tokens": 0, "completion_tokens": 0}, 0.0, 0.0, 0.0, ingest_record

    search_t0 = time.perf_counter()
    search_config = build_search_config(retrieval_top_k, include_communities=False)
    results = await graphiti.search_(sample.question, config=search_config, group_ids=[sample_id])
    search_ms = (time.perf_counter() - search_t0) * 1000.0
    rendered_context = context_renderer.render(results) if context_renderer is not None else None
    context = (
        rendered_context.text
        if rendered_context is not None
        else search_ctx(results, **(context_limits or {}))
    )
    docs = extract_docs(results)
    episode_groups = [
        [name[len("Document "):]]
        for episode in (getattr(results, "episodes", []) or [])
        for name in [str(getattr(episode, "name", ""))]
        if name.startswith("Document ")
    ]
    prompt = answer_prompt_template.format(context=context or "No retrieved documents.", question=sample.question)
    pred, error, usage = "", None, {"prompt_tokens": 0, "completion_tokens": 0}
    llm_t0 = time.perf_counter()
    try:
        response = await answer_client.chat.completions.create(
            model=llm_model,
            messages=[{"role": "system", "content": answer_system_prompt}, {"role": "user", "content": prompt}],
            max_tokens=answer_max_tokens,
            temperature=0.0,
            extra_body=answer_extra_body or None,
        )
        pred = str(response.choices[0].message.content or "").strip()
        if response.usage:
            usage = {"prompt_tokens": response.usage.prompt_tokens or 0, "completion_tokens": response.usage.completion_tokens or 0}
    except Exception as exc:
        error = str(exc)
    llm_ms = (time.perf_counter() - llm_t0) * 1000.0
    answer_ms = search_ms + llm_ms
    extra = {
        "input_mode": "document_qa",
        "add_episode_call_count": add_calls, "add_episode_failures": add_failures,
        "search_latency_ms": search_ms, "llm_latency_ms": llm_ms,
        "episode_source_id_groups": episode_groups,
        "ingest_document_token_budget": ingest_document_token_budget,
        "ingest_truncated_document_count": len(truncations),
        "ingest_truncations": truncations,
        "n_edges": len(getattr(results, "edges", []) or []), "n_nodes": len(getattr(results, "nodes", []) or []),
        "n_episodes": len(getattr(results, "episodes", []) or []), "n_communities": len(getattr(results, "communities", []) or []),
        "zep_episode_type": "text", "zep_reference_time": reference_time.isoformat(),
        "zep_search_limit_per_granularity": retrieval_top_k,
        "zep_context_limits": context_limits or _qa_context_limits({}),
        "zep_community_search_enabled": False,
        "zep_graph_reused": load_existing_graph,
        **ingest_stats,
    }
    if rendered_context is not None:
        extra.update(rendered_context.trace_extra)
    if ingestion_budget_summary is not None:
        extra["ingestion_previous_context_budget"] = ingestion_budget_summary
    # Keep sample-scoped Zep aligned with the regular document-QA runners:
    # score immediately after the answer is produced, using the best score
    # over all acceptable gold answers.  This only adds output fields and does
    # not affect ingestion, retrieval, or answer generation.
    em, f1 = best_score(pred, sample.answers)
    pred_file.write(json.dumps({"sample_id": sample_id, "qid": sample.qid, "question": sample.question, "gold_answers": sample.answers, "supporting_doc_ids": sample.supporting_doc_ids, "prediction": pred, "error": error, "em": em, "f1": f1}, ensure_ascii=False) + "\n")
    trace_file.write(json.dumps({"sample_id": sample_id, "qid": sample.qid, "retrieved_docs": docs, "prompt": prompt, "raw_completion": pred, "token_usage": usage, "latency_ms": (time.perf_counter()-t0)*1000.0, "extra": extra}, ensure_ascii=False) + "\n")
    pred_file.flush(); trace_file.flush()
    return usage, em, f1, answer_ms, ingest_record


async def async_run_document_qa(
    samples,
    method_config: dict[str, Any],
    output_dir,
    run_id: str,
    *,
    context_renderer: Any | None = None,
    prepare_only: bool = False,
):
    from openai import AsyncOpenAI
    prepare_only = prepare_only or bool(method_config.get("prepare_only", False))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions", "traces", "metrics", "metadata"):
        (output_dir / name).mkdir(exist_ok=True)
    graphiti = create_graphiti(method_config)
    client = AsyncOpenAI(api_key="EMPTY", base_url=str(method_config["memory_llm_base_url"]).rstrip("/"))
    model = str(method_config["memory_llm_model"])
    answer_prompt_template = str(method_config.get("answer_prompt", DOCUMENT_QA_ANSWER_PROMPT))
    answer_system_prompt = str(method_config.get("answer_system_prompt", DOCUMENT_QA_SYSTEM_PROMPT))
    ingest_document_token_budget = method_config.get("ingest_document_token_budget")
    ingest_tokenizer = None
    if ingest_document_token_budget is not None:
        from transformers import AutoTokenizer

        tokenizer_model = str(method_config.get("ingest_tokenizer_model") or model)
        ingest_tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, local_files_only=True)
    raw_extraction_budget = method_config.get("extraction_input_budget_tokens")
    extraction_budgeter = (
        _ExtractionPreviousContextBudget(
            model=str(method_config.get("ingest_tokenizer_model") or model),
            input_budget_tokens=int(raw_extraction_budget),
        )
        if raw_extraction_budget is not None
        else None
    )
    retrieval_top_k = int(method_config.get("top_k", 5))
    context_limits = _qa_context_limits(method_config)
    build_search_config(retrieval_top_k, include_communities=False)  # validate before starting ingestion
    loaded_state = _loaded_graph_state(method_config)
    loaded_group_ids = set(loaded_state.get("group_ids", [])) if loaded_state else None
    if loaded_group_ids is not None:
        expected_group_ids = {sample.sample_id or sample.qid for sample in samples}
        missing_group_ids = expected_group_ids - loaded_group_ids
        if missing_group_ids:
            raise ValueError(
                f"graph state is missing {len(missing_group_ids)} requested sample group_ids"
            )
    t0 = time.perf_counter(); prompt_tokens = completion_tokens = errors = 0
    answer_latencies: list[float] = []
    em_scores: list[float] = []
    f1_scores: list[float] = []
    with (output_dir/"predictions"/f"{run_id}.jsonl").open("w") as pf, (output_dir/"traces"/f"{run_id}.jsonl").open("w") as tf, (output_dir/"metadata"/f"{run_id}.jsonl").open("w") as mf:
        for index, sample in enumerate(samples, 1):
            print(f"[{index}/{len(samples)}] {sample.qid}...", end=" ", flush=True)
            try:
                usage, em, f1, answer_ms, ingest_record = await process_document_qa_sample(
                    sample,
                    graphiti,
                    client,
                    pf,
                    tf,
                    model,
                    int(method_config.get("answer_max_tokens", 128)),
                    answer_prompt_template=answer_prompt_template,
                    answer_system_prompt=answer_system_prompt,
                    answer_extra_body=method_config.get("answer_extra_body"),
                    ingest_tokenizer=ingest_tokenizer,
                    ingest_document_token_budget=(
                        int(ingest_document_token_budget)
                        if ingest_document_token_budget is not None
                        else None
                    ),
                    extraction_budgeter=extraction_budgeter,
                    retrieval_top_k=retrieval_top_k,
                    context_limits=context_limits,
                    load_existing_graph=loaded_state is not None,
                    loaded_group_ids=loaded_group_ids,
                    context_renderer=context_renderer,
                    prepare_only=prepare_only or bool(method_config.get("prepare_only", False)),
                )
                prompt_tokens += usage["prompt_tokens"]; completion_tokens += usage["completion_tokens"]
                mf.write(json.dumps(ingest_record, ensure_ascii=False) + "\n")
                mf.flush()
                if not prepare_only:
                    em_scores.append(em); f1_scores.append(f1)
                    answer_latencies.append(answer_ms)
                print("done")
            except Exception as exc:
                errors += 1; print(f"ERROR: {exc}")
    await graphiti.close()
    ingest_records = []
    metadata_path = output_dir / "metadata" / f"{run_id}.jsonl"
    if metadata_path.exists():
        ingest_records = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prepare_latency_total_ms = sum(
        float(item.get("prepare_latency_ms", 0.0) or 0.0)
        for item in ingest_records
    )
    prepare_llm_call_count_total = sum(
        int(item.get("prepare_llm_call_count", 0) or 0)
        for item in ingest_records
    )
    prepare_llm_latency_total_ms = sum(
        float(item.get("prepare_llm_latency_ms", 0.0) or 0.0)
        for item in ingest_records
    )
    prepare_prompt_tokens_total = sum(
        int(item.get("prepare_llm_prompt_tokens", 0) or 0)
        for item in ingest_records
    )
    prepare_completion_tokens_total = sum(
        int(item.get("prepare_llm_completion_tokens", 0) or 0)
        for item in ingest_records
    )
    prepare_total_tokens = sum(
        int(item.get("prepare_llm_total_tokens", 0) or 0)
        for item in ingest_records
    )
    inference_latency_total_ms = sum(answer_latencies)
    metrics = {
        "run_id": run_id,
        "n_samples": len(samples),
        "n_questions": len(samples),
        "n_errors": errors,
        "prepare_only": prepare_only,
        "wall_clock_s": time.perf_counter() - t0,
        "prepare_records": len(ingest_records),
        "prepare_errors": sum(int(item.get("add_episode_failure_count", 0) or 0) for item in ingest_records),
        "prepare_token_usage_available": bool(ingest_records)
        and all(bool(item.get("prepare_token_usage_available", False)) for item in ingest_records),
        "prepare_latency_total_ms": prepare_latency_total_ms,
        "prepare_latency_avg_ms": (
            prepare_latency_total_ms / len(ingest_records) if ingest_records else None
        ),
        "prepare_llm_call_count_total": prepare_llm_call_count_total,
        "prepare_llm_latency_total_ms": prepare_llm_latency_total_ms,
        "prepare_prompt_tokens_total": prepare_prompt_tokens_total,
        "prepare_completion_tokens_total": prepare_completion_tokens_total,
        "prepare_total_tokens": prepare_total_tokens,
        "inference_latency_total_ms": inference_latency_total_ms,
        "inference_latency_avg_ms": (
            inference_latency_total_ms / len(answer_latencies) if answer_latencies else None
        ),
        "inference_prompt_tokens_total": prompt_tokens,
        "inference_completion_tokens_total": completion_tokens,
        "inference_total_tokens": prompt_tokens + completion_tokens,
        "graph_group_ids": [sample.sample_id or sample.qid for sample in samples],
        "graph_reused": loaded_state is not None,
        "qa": aggregate(em_scores, f1_scores) if not prepare_only else None,
    }
    (output_dir/"metrics"/f"{run_id}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


async def async_run_document_qa_global(
    samples,
    corpus_sample,
    method_config: dict[str, Any],
    output_dir,
    run_id: str,
    *,
    corpus_scope: str = "subset",
    context_renderer: Any | None = None,
    prepare_only: bool = False,
):
    """Run Zep with one Graphiti corpus for all questions in a subset.

    GraphRAG-Bench medical and novel expose one shared corpus per subset, while
    MultiHop-RAG exposes one shared corpus for the full benchmark.  The corpus
    is ingested once under one Graphiti ``group_id``; every question then
    searches that same group.  The existing ``async_run_document_qa`` path is
    intentionally left unchanged for question-local QA datasets.
    """
    from graphiti_core.nodes import EpisodeType
    from openai import AsyncOpenAI
    from ragbench.metrics.em_f1 import aggregate, best_score
    from ragbench.pipelines.run_document_qa_global import _long_form_metrics

    prepare_only = prepare_only or bool(method_config.get("prepare_only", False))

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions", "traces", "metrics", "metadata"):
        (output_dir / name).mkdir(exist_ok=True)

    graphiti = create_graphiti(method_config)
    client = AsyncOpenAI(
        api_key="EMPTY",
        base_url=str(method_config["memory_llm_base_url"]).rstrip("/"),
    )
    model = str(method_config["memory_llm_model"])
    answer_prompt_template = str(method_config.get("answer_prompt", DOCUMENT_QA_ANSWER_PROMPT))
    answer_system_prompt = str(method_config.get("answer_system_prompt", DOCUMENT_QA_SYSTEM_PROMPT))
    ingest_document_token_budget = method_config.get("ingest_document_token_budget")
    ingest_tokenizer = None
    if ingest_document_token_budget is not None:
        from transformers import AutoTokenizer

        tokenizer_model = str(method_config.get("ingest_tokenizer_model") or model)
        ingest_tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, local_files_only=True)
    raw_extraction_budget = method_config.get("extraction_input_budget_tokens")
    extraction_budgeter = (
        _ExtractionPreviousContextBudget(
            model=str(method_config.get("ingest_tokenizer_model") or model),
            input_budget_tokens=int(raw_extraction_budget),
        )
        if raw_extraction_budget is not None
        else None
    )
    retrieval_top_k = int(method_config.get("top_k", 5))
    context_limits = _qa_context_limits(method_config)
    search_config = build_search_config(retrieval_top_k, include_communities=False)
    loaded_state = _loaded_graph_state(method_config)

    # A run-specific group prevents a rerun from searching stale episodes in
    # the same Neo4j instance.  It does not alter the benchmark qids.
    corpus_id = corpus_sample.sample_id or corpus_sample.qid
    if loaded_state is not None:
        loaded_group_ids = list(loaded_state.get("group_ids", []))
        if len(loaded_group_ids) != 1:
            raise ValueError("shared-corpus graph state must contain exactly one group_id")
        group_id = str(loaded_group_ids[0])
    else:
        group_id = _safe_group_id(corpus_id, run_id)
    reference_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    add_calls = 0
    add_failures: list[dict[str, str]] = []
    truncations: list[dict[str, Any]] = []
    ingestion_budget_summary: dict[str, Any] | None = None
    if extraction_budgeter is not None:
        ingestion_budget_summary = {
            "input_budget_tokens": extraction_budgeter.input_budget_tokens,
            "documents_considered": 0,
            "documents_with_previous_trim": 0,
            "documents_current_only_over_budget": 0,
            "max_current_only_input_tokens": 0,
            "max_request_input_tokens_sent": 0,
        }

    reset_graphiti_llm_usage(graphiti)
    ingest_t0 = time.perf_counter()
    for document in ([] if loaded_state is not None else corpus_sample.context_docs):
        if not document.text.strip():
            continue
        try:
            prepared_document, truncation = truncate_rendered_document(
                document,
                tokenizer=ingest_tokenizer,
                token_budget=(
                    int(ingest_document_token_budget)
                    if ingest_document_token_budget is not None
                    else None
                ),
            )
            if truncation is not None:
                truncations.append(truncation)
            episode_body = render_ingest_document(prepared_document)
            add_kwargs: dict[str, Any] = {}
            if extraction_budgeter is not None:
                previous_episode_uuids, audit = await extraction_budgeter.select_previous_episode_uuids(
                    graphiti=graphiti,
                    episode_body=episode_body,
                    reference_time=reference_time,
                    group_id=group_id,
                    source=EpisodeType.text,
                )
                add_kwargs["previous_episode_uuids"] = previous_episode_uuids
                assert ingestion_budget_summary is not None
                ingestion_budget_summary["documents_considered"] += 1
                ingestion_budget_summary["documents_with_previous_trim"] += int(
                    audit["dropped_previous_count"] > 0
                )
                ingestion_budget_summary["documents_current_only_over_budget"] += int(
                    audit["current_turn_exceeds_budget"]
                )
                ingestion_budget_summary["max_current_only_input_tokens"] = max(
                    ingestion_budget_summary["max_current_only_input_tokens"],
                    audit["current_only_input_tokens"],
                )
                ingestion_budget_summary["max_request_input_tokens_sent"] = max(
                    ingestion_budget_summary["max_request_input_tokens_sent"],
                    audit["request_input_tokens_sent"],
                )
            await graphiti.add_episode(
                name=f"Document {document.doc_id}",
                episode_body=episode_body,
                source=EpisodeType.text,
                source_description=DOCUMENT_SOURCE_DESCRIPTION,
                reference_time=reference_time,
                group_id=group_id,
                custom_extraction_instructions=DOCUMENT_EXTRACTION_INSTRUCTIONS,
                **add_kwargs,
            )
            add_calls += 1
        except Exception as exc:
            add_failures.append({"source_id": document.doc_id, "error": str(exc)})

    ingest_s = time.perf_counter() - ingest_t0
    ingest_stats = format_ingest_stats(ingest_s * 1000.0, get_graphiti_llm_usage(graphiti))
    ingest_record = {
        "record_type": "ingest",
        "scope": corpus_scope,
        "sample_id": corpus_id,
        "error": None,
        "add_episode_call_count": add_calls,
        "add_episode_failure_count": len(add_failures),
        "graph_reused": loaded_state is not None,
        **ingest_stats,
    }
    (output_dir / "metadata" / f"{run_id}.jsonl").write_text(
        json.dumps(ingest_record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if prepare_only:
        await graphiti.close()
        metrics = {
            "run_id": run_id,
            "n_samples": len(samples),
            "n_questions": len(samples),
            "n_errors": 0,
            "prepare_only": True,
            "corpus_scope": corpus_scope,
            "corpus_sample_id": corpus_id,
            "n_corpus_documents": len(corpus_sample.context_docs),
            "n_ingest_failures": len(add_failures),
            "wall_clock_s": ingest_s,
            "prepare_records": 1,
            "prepare_errors": len(add_failures),
            "prepare_token_usage_available": bool(ingest_stats.get("prepare_token_usage_available", False)),
            "prepare_latency_total_ms": ingest_stats["prepare_latency_ms"],
            "prepare_latency_avg_ms": ingest_stats["prepare_latency_ms"],
            "prepare_llm_call_count_total": ingest_stats["prepare_llm_call_count"],
            "prepare_llm_latency_total_ms": ingest_stats["prepare_llm_latency_ms"],
            "prepare_prompt_tokens_total": ingest_stats["prepare_llm_prompt_tokens"],
            "prepare_completion_tokens_total": ingest_stats["prepare_llm_completion_tokens"],
            "prepare_total_tokens": ingest_stats["prepare_llm_total_tokens"],
            "inference_latency_total_ms": 0.0,
            "inference_latency_avg_ms": None,
            "inference_prompt_tokens_total": 0,
            "inference_completion_tokens_total": 0,
            "inference_total_tokens": 0,
            "graph_group_ids": [group_id],
            "graph_reused": loaded_state is not None,
            "qa": None,
        }
        (output_dir / "metrics" / f"{run_id}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return metrics

    em_scores: list[float] = []
    f1_scores: list[float] = []
    rows: list[dict[str, Any]] = []
    errors = 0
    prompt_tokens = completion_tokens = 0
    answer_latencies: list[float] = []
    t0 = time.perf_counter()
    with (output_dir / "predictions" / f"{run_id}.jsonl").open("w") as pf, (
        output_dir / "traces" / f"{run_id}.jsonl"
    ).open("w") as tf:
        for row_index, sample in enumerate(samples):
            sample_id = sample.sample_id or sample.qid or f"row{row_index:04d}"
            search_t0 = time.perf_counter()
            results = await graphiti.search_(sample.question, config=search_config, group_ids=[group_id])
            search_ms = (time.perf_counter() - search_t0) * 1000.0
            rendered_context = (
                context_renderer.render(results)
                if context_renderer is not None
                else None
            )
            context = (
                rendered_context.text
                if rendered_context is not None
                else search_ctx(results, **context_limits)
            )
            docs = extract_docs(results)
            prompt = answer_prompt_template.format(
                context=context or "No retrieved documents.",
                question=sample.question,
            )
            pred, error = "", None
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
            llm_t0 = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": answer_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=int(method_config.get("answer_max_tokens", 128)),
                    temperature=0.0,
                    extra_body=method_config.get("answer_extra_body") or None,
                )
                pred = str(response.choices[0].message.content or "").strip()
                if response.usage:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens or 0,
                        "completion_tokens": response.usage.completion_tokens or 0,
                    }
            except Exception as exc:
                error = str(exc)
                errors += 1
            llm_ms = (time.perf_counter() - llm_t0) * 1000.0
            answer_ms = search_ms + llm_ms
            em, f1 = best_score(pred, sample.answers)
            em_scores.append(em)
            f1_scores.append(f1)
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
            extra = {
                "input_mode": "document_qa",
                "corpus_scope": corpus_scope,
                "corpus_sample_id": corpus_id,
                "zep_group_id": group_id,
                "add_episode_call_count": add_calls,
                "add_episode_failures": add_failures,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                "episode_source_id_groups": [
                    [name[len("Document "):]]
                    for episode in (getattr(results, "episodes", []) or [])
                    for name in [str(getattr(episode, "name", ""))]
                    if name.startswith("Document ")
                ],
                "ingest_document_token_budget": ingest_document_token_budget,
                "ingest_truncated_document_count": len(truncations),
                "ingest_truncations": truncations,
                "zep_search_limit_per_granularity": retrieval_top_k,
                "zep_context_limits": context_limits,
                "zep_community_search_enabled": False,
                "zep_graph_reused": loaded_state is not None,
                "n_edges": len(getattr(results, "edges", []) or []),
                "n_nodes": len(getattr(results, "nodes", []) or []),
                "n_episodes": len(getattr(results, "episodes", []) or []),
                "n_communities": len(getattr(results, "communities", []) or []),
                "zep_episode_type": "text",
                "zep_reference_time": reference_time.isoformat(),
                **ingest_stats,
            }
            if rendered_context is not None:
                extra.update(rendered_context.trace_extra)
            if ingestion_budget_summary is not None:
                extra["ingestion_previous_context_budget"] = ingestion_budget_summary
            prediction_row = {
                "sample_id": sample_id,
                "qid": sample.qid,
                "question": sample.question,
                "gold_answers": sample.answers,
                "supporting_doc_ids": sample.supporting_doc_ids,
                "prediction": pred,
                "type": sample.metadata.get("type"),
                "error": error,
                "em": em,
                "f1": f1,
                "corpus_scope": corpus_scope,
            }
            rows.append(prediction_row)
            pf.write(json.dumps(prediction_row, ensure_ascii=False) + "\n")
            tf.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "qid": sample.qid,
                        "retrieved_docs": docs,
                        "prompt": prompt,
                        "raw_completion": pred,
                        "token_usage": usage,
                        "latency_ms": (time.perf_counter() - search_t0) * 1000.0,
                        "extra": extra,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            pf.flush()
            tf.flush()
            answer_latencies.append(answer_ms)
            print(f"[{row_index + 1}/{len(samples)}] {sample_id} done", flush=True)

    await graphiti.close()
    metrics = {
        "run_id": run_id,
        "n_samples": len(samples),
        "n_questions": len(samples),
        "n_errors": errors,
        "prepare_only": False,
        "corpus_scope": corpus_scope,
        "corpus_sample_id": corpus_id,
        "n_corpus_documents": len(corpus_sample.context_docs),
        "n_ingest_failures": len(add_failures),
        "wall_clock_s": time.perf_counter() - t0 + ingest_s,
        "prepare_records": 1,
        "prepare_errors": len(add_failures),
        "prepare_token_usage_available": bool(ingest_stats.get("prepare_token_usage_available", False)),
        "prepare_latency_total_ms": ingest_stats["prepare_latency_ms"],
        "prepare_latency_avg_ms": ingest_stats["prepare_latency_ms"],
        "prepare_llm_call_count_total": ingest_stats["prepare_llm_call_count"],
        "prepare_llm_latency_total_ms": ingest_stats["prepare_llm_latency_ms"],
        "prepare_prompt_tokens_total": ingest_stats["prepare_llm_prompt_tokens"],
        "prepare_completion_tokens_total": ingest_stats["prepare_llm_completion_tokens"],
        "prepare_total_tokens": ingest_stats["prepare_llm_total_tokens"],
        "inference_latency_total_ms": sum(answer_latencies),
        "inference_latency_avg_ms": (
            sum(answer_latencies) / len(answer_latencies) if answer_latencies else None
        ),
        "inference_prompt_tokens_total": prompt_tokens,
        "inference_completion_tokens_total": completion_tokens,
        "inference_total_tokens": prompt_tokens + completion_tokens,
        "graph_group_ids": [group_id],
        "graph_reused": loaded_state is not None,
        "qa": aggregate(em_scores, f1_scores),
    }
    metrics.update(_long_form_metrics(rows))
    (output_dir / "metrics" / f"{run_id}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics
