"""Shared async Zep runner logic used by run_zep_locomo.py and run_zep_longmemeval.py."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ANSWER_SYSTEM_PROMPT = """You are a helpful expert assistant answering user questions from retrieved conversation memories.
Answer briefly and precisely using only the provided context. If the context is insufficient, abstain.

When interpreting memories, use the timestamp to determine when an event happened, not when someone talked about it.

Example:
Memory: (2023-03-15T16:33:00Z) I went to the vet yesterday.
Question: What day did I go to the vet?
Correct answer: March 15, 2023"""

ANSWER_USER_PROMPT = """# CONTEXT
{context_str}

# QUESTION
{question}

Answer briefly and directly based only on the context. The answer should be less than 5-6 words."""

NO_TEMPORAL_ANSWER_SYSTEM_PROMPT = """You are a helpful expert assistant answering user questions from retrieved conversation memories.
Answer briefly and precisely using only the provided context. If the context is insufficient, abstain.

The memories do not encode a structured event timeline or fact-version status.
Do not infer recency from storage order; answer only what the retrieved text directly supports."""

NO_TEMPORAL_REFERENCE_TIME = datetime(1970, 1, 1, tzinfo=timezone.utc)

# Graphiti currently uses RELEVANT_SCHEMA_LIMIT=10 when add_episode() is not
# given explicit previous_episode_uuids. Keep the same candidate set in this
# adapter-level budgeter without requiring Graphiti to be importable in tests.
_GRAPHITI_DEFAULT_PREVIOUS_EPISODE_LIMIT = 10


def build_search_config(top_k: int, *, include_communities: bool = True):
    """Build Graphiti config with an explicit per-granularity result limit.

    Factual document QA can disable the community search scope explicitly;
    this remains safe even when a persisted Neo4j database contains communities.
    """
    top_k = int(top_k)
    if top_k <= 0:
        raise ValueError(f"Zep top_k must be positive, got {top_k}")

    import copy
    from graphiti_core.search.search_config_recipes import (
        COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
    )

    # Graphiti applies SearchConfig.limit independently to edges, nodes,
    # episodes, and communities; it is not a global four-scope total.
    search_config = copy.deepcopy(COMBINED_HYBRID_SEARCH_CROSS_ENCODER)
    search_config.limit = top_k
    if not include_communities:
        search_config.community_config = None
    return search_config


def reset_graphiti_llm_usage(graphiti) -> None:
    """Reset adapter-side accounting before one sample/corpus is ingested."""
    client = getattr(graphiti, "llm_client", None)
    reset = getattr(client, "reset_usage_stats", None)
    if reset is not None:
        reset()


def get_graphiti_llm_usage(graphiti) -> dict[str, int | float]:
    """Return adapter-side Graphiti LLM accounting, or an empty snapshot."""
    client = getattr(graphiti, "llm_client", None)
    getter = getattr(client, "get_usage_stats", None)
    if getter is None:
        return {
            "call_count": 0,
            "successful_call_count": 0,
            "failed_call_count": 0,
            "usage_call_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
        }
    return dict(getter())


def format_ingest_stats(latency_ms: float, llm_usage: dict[str, int | float]) -> dict[str, Any]:
    """Return the canonical prepare-stage metadata fields.

    The helper name is retained for import compatibility, but the metadata
    schema deliberately uses only ``prepare_*`` fields.  Final benchmark
    metrics are responsible for aggregating these per-sample records.
    """
    prompt_tokens = int(llm_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(llm_usage.get("completion_tokens", 0) or 0)
    call_count = int(llm_usage.get("call_count", 0) or 0)
    return {
        "prepare_latency_ms": float(latency_ms),
        "prepare_token_usage_available": bool(llm_usage.get("usage_call_count", 0)),
        "prepare_token_usage_source": "graphiti_llm_client_usage",
        "prepare_llm_call_count": call_count,
        "prepare_llm_latency_ms": float(llm_usage.get("latency_ms", 0.0) or 0.0),
        "prepare_llm_prompt_tokens": prompt_tokens,
        "prepare_llm_completion_tokens": completion_tokens,
        "prepare_llm_total_tokens": prompt_tokens + completion_tokens,
        "prepare_llm_successful_call_count": int(llm_usage.get("successful_call_count", 0) or 0),
        "prepare_llm_failed_call_count": int(llm_usage.get("failed_call_count", 0) or 0),
    }


def _select_qa_items(qa_items, include_categories: set[str] | None = None):
    """Select answerable questions without changing the ingested conversation."""
    items = list(qa_items)
    if include_categories is None:
        return items
    return [qa for qa in items if str(qa.get("category")) in include_categories]


def fmt_episode(turn: dict) -> str:
    return f"\n{turn.get('speaker', '')}: {turn.get('content', '')}"


def parse_ts(ts: str | None):
    from datetime import datetime, timezone
    if not ts:
        raise ValueError("timestamp is required for Zep ingestion")
    t = ts.strip()
    # LOCOMO: "1:56 pm on 8 May, 2023"
    try:
        return datetime.strptime(t, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    # LongMemEval: "2023/05/20 (Sat) 02:21"
    try:
        return datetime.strptime(t, "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    # ISO-8601 fallback
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        pass
    raise ValueError(f"unrecognized timestamp format: {ts!r}")


def parse_mab_lme_ts(ts: str | None):
    """Parse the timestamp spelling used only by MAB's LongMemEval-S data."""
    if ts and ts.startswith("Chat Time: "):
        ts = ts[len("Chat Time: ") :]
    return parse_ts(ts)


def parse_no_temporal_ts(ts: str | None):
    """Supply Graphiti's required episode time without encoding event order."""
    return NO_TEMPORAL_REFERENCE_TIME


def search_ctx(
    results,
    *,
    edge_limit: int | None = 5,
    node_limit: int | None = 5,
    episode_limit: int | None = None,
    community_limit: int | None = 3,
) -> str:
    sec = []
    for label, attr, n in [
        ("Edges", "edges", edge_limit),
        ("Nodes", "nodes", node_limit),
        ("Episodes", "episodes", episode_limit),
        ("Communities", "communities", community_limit),
    ]:
        try:
            items = getattr(results, attr, []) or []
            lines = []
            entries = items if n is None else items[:n]
            for e in entries:
                if label == "Episodes":
                    lines.append(f"{getattr(e, 'source_description', '')}: {getattr(e, 'content', '')}")
                elif label == "Communities":
                    lines.append(f"{getattr(e, 'name', '')}: {getattr(e, 'summary', '')}")
                elif label == "Edges":
                    name = getattr(e, "name", "")
                    fact = getattr(e, "fact", "")
                    parts = [f"{name}: {fact}"]
                    if getattr(e, "expired_at", None):
                        parts.append(f"(Expired at: {e.expired_at})")
                    if getattr(e, "valid_at", None):
                        parts.append(f"(Valid from: {e.valid_at})")
                    if getattr(e, "invalid_at", None):
                        parts.append(f"(Valid until: {e.invalid_at})")
                    lines.append("".join(parts))
                else:
                    lines.append(f"{getattr(e, 'name', '')}: {getattr(e, 'summary', '')}")
            if lines:
                sec.append(f"[{label}]\n" + "\n".join(lines))
        except Exception:
            pass
    return "\n\n".join(sec)


def extract_docs(results) -> list[dict]:
    docs = []
    for label, attr, sa in [("edge", "edges", "edge_reranker_scores"), ("node", "nodes", "node_reranker_scores"), ("episode", "episodes", "episode_reranker_scores"), ("community", "communities", "community_reranker_scores")]:
        items = getattr(results, attr, None) or []
        scores = getattr(results, sa, None) or []
        for i, item in enumerate(items):
            s = scores[i] if i < len(scores) else None
            source_ids: list[str] = []
            if label == "episode":
                txt = str(getattr(item, "content", ""))
                name = str(getattr(item, "name", ""))
                if name.startswith("Turn "):
                    source_ids = [name[5:]]
            elif label == "edge":
                n = getattr(item, "name", "")
                f = getattr(item, "fact", "")
                parts = [f"{n}: {f}"]
                if getattr(item, "expired_at", None):
                    parts.append(f"(Expired at: {item.expired_at})")
                if getattr(item, "valid_at", None):
                    parts.append(f"(Valid from: {item.valid_at})")
                if getattr(item, "invalid_at", None):
                    parts.append(f"(Valid until: {item.invalid_at})")
                txt = "".join(parts)
            else:
                txt = f"{getattr(item, 'name', '')}: {getattr(item, 'fact' if label == 'edge' else 'summary', '')}"
            docs.append({
                "doc_id": str(getattr(item, "uuid", f"{label}:{i}")),
                "text": txt,
                "score": s,
                "source": label,
                "metadata": {"source_ids": source_ids},
            })
    return docs


class _ExtractionPreviousContextBudget:
    """Bound Graphiti's previous-message context without altering the current turn."""

    def __init__(self, *, model: str, input_budget_tokens: int):
        if input_budget_tokens <= 0:
            raise ValueError("extraction_input_budget_tokens must be positive or null")
        from transformers import AutoTokenizer

        self.input_budget_tokens = input_budget_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def _request_tokens(self, episode_body: str, reference_time, previous_episodes) -> int:
        from graphiti_core.prompts.extract_nodes_and_edges import extract_message
        from graphiti_core.utils.maintenance.node_operations import _build_entity_types_context

        context = {
            "episode_content": episode_body,
            "episode_timestamp": reference_time.isoformat(),
            "previous_episodes": [
                {
                    "content": episode.content,
                    "timestamp": episode.valid_at.isoformat() if episode.valid_at else None,
                }
                for episode in previous_episodes
            ],
            "custom_extraction_instructions": "",
            "entity_types": _build_entity_types_context(None),
            "source_description": "",
        }
        messages = [message.model_dump() for message in extract_message(context)]
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        token_ids = encoded.get("input_ids") if hasattr(encoded, "get") else encoded
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        return len(token_ids)

    async def select_previous_episode_uuids(
        self, *, graphiti, episode_body: str, reference_time, group_id, source
    ) -> tuple[list[str], dict[str, Any]]:
        candidates = await graphiti.retrieve_episodes(
            reference_time,
            last_n=_GRAPHITI_DEFAULT_PREVIOUS_EPISODE_LIMIT,
            group_ids=[group_id],
            source=source,
        )
        current_only_tokens = self._request_tokens(episode_body, reference_time, [])
        selected_reversed = []
        # Candidates are chronological; greedily retain the most recent context
        # first, then restore chronological order for Graphiti's prompt.
        for candidate in reversed(candidates):
            proposed = [candidate, *selected_reversed]
            if self._request_tokens(episode_body, reference_time, proposed) <= self.input_budget_tokens:
                selected_reversed = proposed
            # A very long newest episode may not fit, while an older short
            # one still can. Continue scanning so the budget is fully usable.
        selected = selected_reversed
        sent_tokens = self._request_tokens(episode_body, reference_time, selected)
        return [str(episode.uuid) for episode in selected], {
            "candidate_previous_count": len(candidates),
            "sent_previous_count": len(selected),
            "dropped_previous_count": len(candidates) - len(selected),
            "current_only_input_tokens": current_only_tokens,
            "request_input_tokens_sent": sent_tokens,
            "current_turn_exceeds_budget": current_only_tokens > self.input_budget_tokens,
        }


async def process_sample(
    sample,
    graphiti,
    answer_client,
    pred_file,
    trace_file,
    llm_model,
    include_categories: set[str] | None = None,
    skip_community=False,
    answer_max_tokens=128,
    answer_extra_body: dict[str, Any] | None = None,
    extraction_budgeter: _ExtractionPreviousContextBudget | None = None,
    retrieval_top_k: int = 10,
    load_existing_graph: bool = False,
    context_renderer: Any | None = None,
    maintenance_policy: str = "native",
):
    sample_id = sample.sample_id or sample.qid
    speaker_a = str(sample.metadata.get("speaker_a", "Speaker A"))
    speaker_b = str(sample.metadata.get("speaker_b", "Speaker B"))
    mab_lme_compat = bool(sample.metadata.get("mab_lme_compat", False))
    # The flag is set only by the MAB loader. Keep the existing
    # LOCOMO/LongMemEval parsing path unchanged.
    timestamp_parser = (
        parse_no_temporal_ts
        if maintenance_policy == "no_temporal_versioning"
        else (parse_mab_lme_ts if mab_lme_compat else parse_ts)
    )
    if not load_existing_graph:
        reset_graphiti_llm_usage(graphiti)
    t0 = time.perf_counter()

    from graphiti_core.nodes import EpisodeType

    add_call_count = 0
    episode_errors: list[dict[str, str]] = []
    ingestion_budget_summary: dict[str, Any] | None = None
    if extraction_budgeter is not None:
        ingestion_budget_summary = {
            "input_budget_tokens": extraction_budgeter.input_budget_tokens,
            "episodes_considered": 0,
            "episodes_with_previous_trim": 0,
            "episodes_current_turn_over_budget": 0,
            "max_current_only_input_tokens": 0,
            "max_request_input_tokens_sent": 0,
        }
    turns = [] if load_existing_graph else sample.conversation_turns
    for turn in turns:
        content = str(turn.get("content", "")).strip()
        speaker = str(turn.get("speaker", "")).strip()
        if not content or not speaker:
            continue
        caption = str(turn.get("blip_caption") or "").strip()
        body = f"\n{speaker}: {content}"
        if caption:
            body += f" (image description: {caption})"
        try:
            reference_time = timestamp_parser(turn.get("timestamp"))
            add_kwargs: dict[str, Any] = {}
            if extraction_budgeter is not None:
                previous_episode_uuids, audit = await extraction_budgeter.select_previous_episode_uuids(
                    graphiti=graphiti,
                    episode_body=body,
                    reference_time=reference_time,
                    group_id=sample_id,
                    source=EpisodeType.message,
                )
                add_kwargs["previous_episode_uuids"] = previous_episode_uuids
                assert ingestion_budget_summary is not None
                ingestion_budget_summary["episodes_considered"] += 1
                ingestion_budget_summary["episodes_with_previous_trim"] += int(
                    audit["dropped_previous_count"] > 0
                )
                ingestion_budget_summary["episodes_current_turn_over_budget"] += int(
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
                name=f"Turn {turn.get('turn_id', '')}",
                episode_body=body,
                source=EpisodeType.message,
                source_description=f"conversation between {speaker_a} and {speaker_b}",
                reference_time=reference_time,
                group_id=sample_id,
                **add_kwargs,
            )
            add_call_count += 1
        except Exception as exc:
            episode_errors.append(
                {
                    "turn_id": str(turn.get("turn_id", "")),
                    "error": str(exc),
                }
            )
            print(f"  [skip] episode {turn.get('turn_id', '')}: {exc}", flush=True)

    community_t0 = 0.0
    if not load_existing_graph and not skip_community:
        community_t0 = time.perf_counter()
        await graphiti.build_communities(group_ids=[sample_id])
    community_s = time.perf_counter() - community_t0 if community_t0 else 0.0
    prep_s = time.perf_counter() - t0
    ingest_stats = format_ingest_stats(prep_s * 1000.0, get_graphiti_llm_usage(graphiti))
    ingest_record = {
        "record_type": "ingest",
        "scope": "sample",
        "sample_id": sample_id,
        "error": "episode_errors" if episode_errors else None,
        "episode_error_count": len(episode_errors),
        "episode_errors": episode_errors,
        "graph_reused": load_existing_graph,
        "add_episode_call_count": add_call_count,
        "build_communities_latency_ms": community_s * 1000.0 if not skip_community else 0.0,
        **ingest_stats,
    }
    if maintenance_policy == "no_temporal_versioning":
        ingest_record.update(
            {
                "temporal_event_time_mode": "disabled",
                "temporal_reference_time": NO_TEMPORAL_REFERENCE_TIME.isoformat(),
                "temporal_version_lifecycle": "disabled",
            }
        )

    sample_prompt_tokens = 0
    sample_completion_tokens = 0
    sample_question_count = 0
    sample_answer_latencies: list[float] = []
    qa_items = _select_qa_items(sample.qa_items, include_categories)
    search_config = build_search_config(retrieval_top_k)
    for qa in qa_items:
        q = qa.get("question", "")
        if not q:
            continue
        sample_question_count += 1
        at0 = time.perf_counter()
        search_t0 = time.perf_counter()
        results = await graphiti.search_(q, config=search_config, group_ids=[sample_id])
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        rendered_context = context_renderer.render(results) if context_renderer is not None else None
        ctx = rendered_context.text if rendered_context is not None else search_ctx(results)
        docs = extract_docs(results)
        episode_source_id_groups: list[list[str]] = [
            [name[5:]]
            for ep in getattr(results, "episodes", []) or []
            for name in [str(getattr(ep, "name", ""))]
            if name.startswith("Turn ")
        ]
        pred, err, tok, llm_ms = "", None, {"prompt_tokens": 0, "completion_tokens": 0}, 0.0
        if ctx.strip():
            try:
                llm_t0 = time.perf_counter()
                system_prompt = (
                    NO_TEMPORAL_ANSWER_SYSTEM_PROMPT
                    if maintenance_policy == "no_temporal_versioning"
                    else ANSWER_SYSTEM_PROMPT
                )
                resp = await answer_client.chat.completions.create(
                    model=llm_model,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": ANSWER_USER_PROMPT.format(context_str=ctx, question=q)}],
                    max_tokens=answer_max_tokens, temperature=0.0,
                    extra_body=answer_extra_body or None,
                )
                llm_ms = (time.perf_counter() - llm_t0) * 1000.0
                pred = resp.choices[0].message.content.strip()
                usage = resp.usage
                tok = {
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                }
            except Exception as e:
                import traceback; err = traceback.format_exc()
        lat = (time.perf_counter() - at0) * 1000.0
        answer_ms = search_ms + llm_ms
        extra: dict[str, Any] = {
            "maintenance_policy": maintenance_policy,
            "n_docs": len(docs),
            "prepare_s": prep_s,
            "search_latency_ms": search_ms,
            "llm_latency_ms": llm_ms,
            "add_episode_call_count": add_call_count,
            "build_communities_latency_ms": community_s if not skip_community else 0.0,
            **ingest_stats,
            "n_edges": len(getattr(results, "edges", []) or []),
            "n_nodes": len(getattr(results, "nodes", []) or []),
            "n_episodes": len(getattr(results, "episodes", []) or []),
            "n_communities": len(getattr(results, "communities", []) or []),
            "zep_search_limit_per_granularity": retrieval_top_k,
        }
        if rendered_context is not None:
            extra.update(rendered_context.trace_extra)
        if episode_source_id_groups:
            extra["episode_source_id_groups"] = episode_source_id_groups
        if ingestion_budget_summary is not None:
            extra["ingestion_previous_context_budget"] = ingestion_budget_summary
        # All framework loaders normalize reference answers to ``answers``.
        # Keep a legacy fallback only for externally supplied, unnormalized data.
        gold_answers = list(qa.get("answers") or [])
        if not gold_answers and qa.get("answer") is not None:
            gold_answers = [qa.get("answer", "")]
        pred_file.write(json.dumps({"sample_id": sample_id, "qid": qa.get("qid", ""), "question": q, "gold_answers": gold_answers, "supporting_doc_ids": qa.get("supporting_doc_ids", []), "prediction": pred, "category": qa.get("category"), "error": err}, ensure_ascii=False) + "\n")
        pred_file.flush()
        trace_file.write(json.dumps({"sample_id": sample_id, "qid": qa.get("qid", ""), "retrieved_docs": docs, "prompt": ANSWER_USER_PROMPT.format(context_str=ctx, question=q) if ctx.strip() else "", "raw_completion": pred, "token_usage": tok, "latency_ms": lat, "extra": extra}, ensure_ascii=False) + "\n")
        trace_file.flush()
        sample_prompt_tokens += tok.get("prompt_tokens", 0)
        sample_completion_tokens += tok.get("completion_tokens", 0)
        sample_answer_latencies.append(answer_ms)

    return (
        sample_prompt_tokens,
        sample_completion_tokens,
        sample_question_count,
        (sum(sample_answer_latencies) / len(sample_answer_latencies))
        if sample_answer_latencies
        else None,
        ingest_record,
    )


def create_graphiti(method_config: dict[str, Any]):
    from graphiti_core import Graphiti
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.driver.falkordb_driver import FalkorDriver
    from ._robust_openai_client import RobustOpenAIGenericClient

    llm_base = str(method_config.get("memory_llm_base_url", "http://localhost:8004/v1")).rstrip("/")
    llm_model = str(method_config.get("memory_llm_model", "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"))
    emb_model = str(method_config.get("memory_embedding_model", "/raid5/zhiyangli/model/all-MiniLM-L6-v2"))
    emb_url = str(method_config.get("memory_embedding_base_url", "http://localhost:7999/v1")).rstrip("/")
    emb_dim = int(method_config.get("memory_embedding_dim", 384))
    mem_temp = float(method_config.get("memory_llm_temperature", 0.0))
    # Graphiti defaults to 16K completion tokens. Keep that default for
    # existing experiments, while allowing models with smaller context windows
    # (such as the 8K-context Llama-3-70B endpoint) to cap every internal
    # extraction/repair call through the experiment YAML.
    mem_max_tokens = int(method_config.get("memory_llm_max_tokens", 16384))
    if mem_max_tokens <= 0:
        raise ValueError("memory_llm_max_tokens must be positive")

    lc = LLMConfig(
        api_key="EMPTY",
        model=llm_model,
        base_url=llm_base,
        temperature=mem_temp,
        max_tokens=mem_max_tokens,
    )
    # OpenAIGenericClient has its own 16K constructor default which overrides
    # LLMConfig.max_tokens unless it is passed explicitly as well.
    llm = RobustOpenAIGenericClient(config=lc, max_tokens=mem_max_tokens)
    emb = OpenAIEmbedder(config=OpenAIEmbedderConfig(embedding_model=emb_model, api_key="EMPTY", base_url=emb_url, embedding_dim=emb_dim))
    ce = OpenAIRerankerClient(config=lc)

    if method_config.get("neo4j_enabled"):
        from graphiti_core.driver.neo4j_driver import Neo4jDriver
        drv = Neo4jDriver(
            uri=str(method_config.get("neo4j_uri", "bolt://localhost:7687")),
            user=method_config.get("neo4j_user", "neo4j"),
            password=method_config.get("neo4j_password", "neo4jneo4j"),
            database=str(method_config.get("neo4j_database", "neo4j")),
        )
    elif method_config.get("falkordb_embedded", True):
        import redislite
        drv = FalkorDriver(falkor_db=redislite.AsyncFalkorDB())
    else:
        drv = FalkorDriver(
            host=str(method_config.get("falkordb_host", "localhost")),
            port=int(method_config.get("falkordb_port", 6379)),
            username=method_config.get("falkordb_username"),
            password=method_config.get("falkordb_password"),
            database=str(method_config.get("falkordb_database", "default_db")),
        )
    return Graphiti(llm_client=llm, embedder=emb, cross_encoder=ce, graph_driver=drv, store_raw_episode_content=True)


async def async_run(
    samples,
    method_config: dict[str, Any],
    output_dir: Path,
    run_id: str,
    *,
    include_categories: set[str] | None = None,
    load_existing_graph: bool = False,
    context_renderer: Any | None = None,
):
    from openai import AsyncOpenAI

    (output_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (output_dir / "traces").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (output_dir / "maintenance").mkdir(parents=True, exist_ok=True)

    maintenance_policy = str(method_config.get("maintenance_policy", "native"))
    if maintenance_policy not in {
        "native",
        "no_invalidation",
        "guarded_invalidation",
        "no_temporal_versioning",
    }:
        raise ValueError(
            "Unsupported Zep maintenance_policy: "
            f"{maintenance_policy!r}; expected 'native', 'no_invalidation', "
            "'guarded_invalidation', or 'no_temporal_versioning'"
        )
    maintenance_hook = None
    if maintenance_policy == "no_invalidation":
        if bool(method_config.get("use_bulk", False)):
            raise ValueError(
                "I08 requires the sequential per-turn Graphiti runner; "
                "set use_bulk=false in the variant config"
            )
        from .zep_no_invalidation import NoInvalidationHook

        maintenance_hook = NoInvalidationHook().install()
    elif maintenance_policy == "guarded_invalidation":
        if bool(method_config.get("use_bulk", False)):
            raise ValueError(
                "I09 requires the sequential per-turn Graphiti runner; "
                "set use_bulk=false in the variant config"
            )
        from .zep_guarded_invalidation import GuardedInvalidationHook

        maintenance_hook = GuardedInvalidationHook().install()
    elif maintenance_policy == "no_temporal_versioning":
        if bool(method_config.get("use_bulk", False)):
            raise ValueError(
                "I09 no-temporal-versioning requires the sequential per-turn "
                "Graphiti runner; set use_bulk=false in the variant config"
            )
        from .zep_no_temporal_versioning import NoTemporalVersioningHook

        maintenance_hook = NoTemporalVersioningHook().install()

    try:
        g = create_graphiti(method_config)
    except Exception:
        if maintenance_hook is not None:
            maintenance_hook.uninstall()
        raise
    llm_base = str(method_config.get("memory_llm_base_url", "http://localhost:8004/v1")).rstrip("/")
    llm_model = str(method_config.get("memory_llm_model", "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"))
    ac = AsyncOpenAI(api_key="EMPTY", base_url=llm_base)
    raw_extraction_budget = method_config.get("extraction_input_budget_tokens")
    extraction_budgeter = (
        _ExtractionPreviousContextBudget(
            model=str(method_config.get("ingest_tokenizer_model") or llm_model),
            input_budget_tokens=int(raw_extraction_budget),
        )
        if raw_extraction_budget is not None
        else None
    )
    retrieval_top_k = int(method_config.get("top_k", 10))
    build_search_config(retrieval_top_k)  # validate before starting ingestion

    t0 = time.perf_counter()
    nq, errs = 0, 0
    prompt_tokens_total, completion_tokens_total = 0, 0
    ingest_records: list[dict[str, Any]] = []
    answer_latencies: list[float] = []
    with (output_dir / "predictions" / f"{run_id}.jsonl").open("w") as pf, (output_dir / "traces" / f"{run_id}.jsonl").open("w") as tf, (output_dir / "metadata" / f"{run_id}.jsonl").open("w") as mf, (output_dir / "maintenance" / f"{run_id}.jsonl").open("w") as maintf:
        try:
            for i, s in enumerate(samples):
                sid = s.sample_id or s.qid
                print(f"[{i+1}/{len(samples)}] {sid}...", end=" ", flush=True)
                try:
                    hook_before = (
                        maintenance_hook.snapshot()
                        if maintenance_hook is not None
                        else None
                    )
                    hook_delta = None
                    pt, ct, sample_nq, sample_answer_ms, ingest_record = await process_sample(
                        s,
                        g,
                        ac,
                        pf,
                        tf,
                        llm_model,
                        include_categories=include_categories,
                        skip_community=method_config.get("skip_community", False),
                        answer_max_tokens=int(method_config.get("answer_max_tokens", 128)),
                        answer_extra_body=method_config.get("answer_extra_body"),
                        extraction_budgeter=extraction_budgeter,
                        retrieval_top_k=retrieval_top_k,
                        load_existing_graph=load_existing_graph,
                        context_renderer=context_renderer,
                        maintenance_policy=maintenance_policy,
                    )
                    ingest_record["maintenance_policy"] = maintenance_policy
                    ingest_record.setdefault("maintenance_hook_call_count", 0)
                    ingest_record.setdefault("suppressed_invalidation_count", 0)
                    ingest_record.setdefault("suppressed_invalidation_edge_ids", [])
                    ingest_record.setdefault("guard_candidate_count", 0)
                    ingest_record.setdefault("guard_accepted_count", 0)
                    ingest_record.setdefault("guard_rejected_count", 0)
                    ingest_record.setdefault("guard_accepted_edge_ids", [])
                    ingest_record.setdefault("guard_rejected_edge_ids", [])
                    ingest_record.setdefault("guard_rejection_reasons", {})
                    ingest_record.setdefault("guard_gate_latency_ms", 0.0)
                    ingest_record.setdefault("guard_resolver_calls_with_accepted", 0)
                    ingest_record.setdefault("guard_audit_record_count", 0)
                    ingest_record.setdefault("temporal_extract_call_count", 0)
                    ingest_record.setdefault("temporal_timestamp_extraction_calls_suppressed", 0)
                    ingest_record.setdefault("temporal_fields_cleared", 0)
                    if maintenance_hook is not None and hook_before is not None:
                        hook_delta = maintenance_hook.delta(hook_before)
                        ingest_record.update(
                            {
                                "maintenance_policy": maintenance_policy,
                                "maintenance_hook_call_count": hook_delta.get(
                                    "calls", hook_delta.get("extract_calls", 0)
                                ),
                                "suppressed_invalidation_count": hook_delta.get(
                                    "suppressed_count", 0
                                ),
                                "suppressed_invalidation_edge_ids": hook_delta[
                                    "suppressed_edge_ids"
                                ]
                                if "suppressed_edge_ids" in hook_delta
                                else [],
                                "guard_candidate_count": hook_delta.get(
                                    "candidate_count", 0
                                ),
                                "guard_accepted_count": hook_delta.get(
                                    "accepted_count", 0
                                ),
                                "guard_rejected_count": hook_delta.get(
                                    "rejected_count", 0
                                ),
                                "guard_accepted_edge_ids": hook_delta.get(
                                    "accepted_edge_ids", []
                                ),
                                "guard_rejected_edge_ids": hook_delta.get(
                                    "rejected_edge_ids", []
                                ),
                                "guard_rejection_reasons": hook_delta.get(
                                    "rejection_reasons", {}
                                ),
                                "guard_gate_latency_ms": hook_delta.get(
                                    "gate_latency_ms", 0.0
                                ),
                                "guard_resolver_calls_with_accepted": hook_delta.get(
                                    "resolver_calls_with_accepted", 0
                                ),
                                "guard_audit_record_count": len(
                                    hook_delta.get("decision_records", [])
                                ),
                                "temporal_extract_call_count": hook_delta.get("extract_calls", 0),
                                "temporal_timestamp_extraction_calls_suppressed": hook_delta.get(
                                    "timestamp_extraction_calls_suppressed", 0
                                ),
                                "temporal_fields_cleared": hook_delta.get(
                                    "temporal_fields_cleared", 0
                                ),
                            }
                        )
                    if hook_delta is not None:
                        for decision in hook_delta.get("decision_records", []):
                            audit_record = {
                                "record_type": "guard_decision",
                                "run_id": run_id,
                                "sample_id": sid,
                                **decision,
                            }
                            maintf.write(
                                json.dumps(audit_record, ensure_ascii=False) + "\n"
                            )
                        maintf.flush()
                    prompt_tokens_total += pt
                    completion_tokens_total += ct
                    ingest_records.append(ingest_record)
                    mf.write(json.dumps(ingest_record, ensure_ascii=False) + "\n")
                    mf.flush()
                    nq += sample_nq
                    if sample_answer_ms is not None:
                        answer_latencies.append(sample_answer_ms)
                    print("done")
                except Exception as e:
                    errs += 1
                    import traceback; traceback.print_exc()
                    print(f"ERROR: {e}")
        finally:
            if maintenance_hook is not None:
                maintenance_hook.uninstall()

    wall = time.perf_counter() - t0
    await g.close()
    prepare_latency_total_ms = sum(
        float(record.get("prepare_latency_ms", 0.0) or 0.0)
        for record in ingest_records
    )
    prepare_llm_call_count_total = sum(
        int(record.get("prepare_llm_call_count", 0) or 0)
        for record in ingest_records
    )
    prepare_llm_latency_total_ms = sum(
        float(record.get("prepare_llm_latency_ms", 0.0) or 0.0)
        for record in ingest_records
    )
    prepare_prompt_tokens_total = sum(
        int(record.get("prepare_llm_prompt_tokens", 0) or 0)
        for record in ingest_records
    )
    prepare_completion_tokens_total = sum(
        int(record.get("prepare_llm_completion_tokens", 0) or 0)
        for record in ingest_records
    )
    prepare_total_tokens = sum(
        int(record.get("prepare_llm_total_tokens", 0) or 0)
        for record in ingest_records
    )
    inference_latency_total_ms = sum(answer_latencies)
    metrics = {
        "run_id": run_id,
        "n_samples": len(samples),
        "n_questions": nq,
        "n_errors": errs,
        "wall_clock_s": wall,
        "prepare_records": len(ingest_records),
        "prepare_errors": sum(
            int(record.get("prepare_llm_failed_call_count", 0) or 0)
            for record in ingest_records
        ),
        "prepare_token_usage_available": bool(ingest_records)
        and all(
            bool(record.get("prepare_token_usage_available", False))
            for record in ingest_records
        ),
        "prepare_latency_total_ms": prepare_latency_total_ms,
        "prepare_latency_avg_ms": (
            prepare_latency_total_ms / len(ingest_records)
            if ingest_records
            else None
        ),
        "prepare_llm_call_count_total": prepare_llm_call_count_total,
        "prepare_llm_latency_total_ms": prepare_llm_latency_total_ms,
        "prepare_prompt_tokens_total": prepare_prompt_tokens_total,
        "prepare_completion_tokens_total": prepare_completion_tokens_total,
        "prepare_total_tokens": prepare_total_tokens,
        "inference_latency_total_ms": inference_latency_total_ms,
        "inference_latency_avg_ms": (
            inference_latency_total_ms / len(answer_latencies)
            if answer_latencies
            else None
        ),
        "inference_prompt_tokens_total": prompt_tokens_total,
        "inference_completion_tokens_total": completion_tokens_total,
        "inference_total_tokens": prompt_tokens_total + completion_tokens_total,
    }
    import json as _json
    with (output_dir / "metrics" / f"{run_id}.json").open("w") as mf:
        _json.dump(metrics, mf, indent=2, ensure_ascii=False)
    return metrics
