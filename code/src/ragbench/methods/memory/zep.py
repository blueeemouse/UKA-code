from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ._run_zep_async import (
    build_search_config,
    format_ingest_stats,
    get_graphiti_llm_usage,
    reset_graphiti_llm_usage,
)

logger = logging.getLogger(__name__)

DEFAULT_ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

# CONTEXT:
You have access to graph-based memories extracted from a conversation (entities, relationships, and episode summaries).

# INSTRUCTIONS:
1. Carefully analyze all provided memories.
2. Pay special attention to timestamps to determine the answer.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If memories contain contradictory information, prioritize the most recent memory.
5. If the answer involves a relative time reference, convert it to a concrete date or year.
6. Focus only on the content of the provided memories.
7. The answer should be less than 5-6 words. Do not include reasoning.

Retrieved Memories:
{context_str}

Question: {question}

Answer:"""


@dataclass
class ZepConfig:
    method_name: str = "zep"
    top_k: int = 10
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_base_url: str = "http://localhost:8002/v1"
    memory_llm_api_key: str = "EMPTY"
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_base_url: str = "http://localhost:7999/v1"
    memory_embedding_api_key: str = "EMPTY"
    memory_embedding_dim: int = 384
    falkordb_embedded: bool = True
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_username: str | None = None
    falkordb_password: str | None = None
    falkordb_database: str = "default_db"
    reset_on_init: bool = True
    use_bulk: bool = True
    memory_llm_temperature: float = 0.0
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT


class ZepMemoryMethod(RAGMethod):
    name = "zep"
    requires_corpus_index = False

    def __init__(self, config: ZepConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self._current_sample_id: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._graphiti = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure_event_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        return self._loop

    def _run_async(self, coro) -> Any:
        loop = self._ensure_event_loop()
        return loop.run_until_complete(coro)

    @property
    def graphiti(self):
        if self._graphiti is None:
            self._graphiti = self._create_graphiti()
        return self._graphiti

    def _create_graphiti(self):
        from graphiti_core import Graphiti
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.driver.falkordb_driver import FalkorDriver
        from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
        from graphiti_core.llm_client.config import LLMConfig
        from ._robust_openai_client import RobustOpenAIGenericClient

        llm_config = LLMConfig(
            api_key=self.config.memory_llm_api_key,
            model=self.config.memory_llm_model,
            base_url=self.config.memory_llm_base_url.rstrip("/"),
            temperature=self.config.memory_llm_temperature,
        )
        llm_client = RobustOpenAIGenericClient(config=llm_config)

        embedder = OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                embedding_model=self.config.memory_embedding_model,
                api_key=self.config.memory_embedding_api_key,
                base_url=self.config.memory_embedding_base_url.rstrip("/"),
                embedding_dim=self.config.memory_embedding_dim,
            )
        )

        cross_encoder = OpenAIRerankerClient(config=llm_config)

        if self.config.falkordb_embedded:
            import redislite

            falkor_db = redislite.AsyncFalkorDB()
            graph_driver = FalkorDriver(falkor_db=falkor_db)
        else:
            graph_driver = FalkorDriver(
                host=self.config.falkordb_host,
                port=self.config.falkordb_port,
                username=self.config.falkordb_username,
                password=self.config.falkordb_password,
                database=self.config.falkordb_database,
            )

        graphiti = Graphiti(
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=cross_encoder,
            graph_driver=graph_driver,
            store_raw_episode_content=True,
        )

        if self.config.reset_on_init:
            self._run_async(self._reset_database(graphiti))

        return graphiti

    async def _reset_database(self, graphiti: Any) -> None:
        try:
            await graphiti.driver.build_indices_and_constraints()
        except Exception:
            pass

    def _format_episode_body(self, turn: dict[str, Any]) -> str:
        speaker = str(turn.get("speaker") or "Unknown")
        content = str(turn.get("content") or "").strip()
        return f"\n{speaker}: {content}"

    def _parse_timestamp(self, timestamp_str: str | None) -> datetime:
        if not timestamp_str:
            raise ValueError("timestamp is required for Zep ingestion")
        ts = timestamp_str.strip()
        # LOCOMO: "1:56 pm on 8 May, 2023"
        try:
            return datetime.strptime(ts, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        # LongMemEval: "2023/05/20 (Sat) 02:21"
        try:
            return datetime.strptime(ts, "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        # ISO-8601 fallback
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            pass
        raise ValueError(f"unrecognized timestamp format: {timestamp_str!r}")

    def _session_batches(
        self, sample: Sample
    ) -> list[tuple[str | None, str | None, list[dict[str, Any]]]]:
        turns_by_session: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for turn in sample.conversation_turns:
            content = str(turn.get("content") or "").strip()
            speaker = str(turn.get("speaker") or "").strip()
            if not content or not speaker:
                continue
            turns_by_session[turn.get("session_id")].append(turn)

        batches: list[tuple[str | None, str | None, list[dict[str, Any]]]] = []
        for session_id, turns in turns_by_session.items():
            timestamp = None
            for turn in turns:
                timestamp = timestamp or turn.get("timestamp")
            if turns:
                batches.append((session_id, timestamp, turns))
        return batches

    def prepare_sample(self, sample: Sample) -> None:
        sample_id = sample.sample_id or sample.qid
        t0 = time.perf_counter()
        graphiti = self.graphiti
        reset_graphiti_llm_usage(graphiti)
        add_call_count = 0
        sessions = self._session_batches(sample)
        from tqdm import tqdm

        for session_id, timestamp, turns in tqdm(sessions, desc=f"Ingest {sample_id}", unit="session", leave=False):
            reference_time = self._parse_timestamp(timestamp)
            session_num = str(session_id) if session_id else "0"
            speaker_a = str(sample.metadata.get("speaker_a", "Speaker A"))
            speaker_b = str(sample.metadata.get("speaker_b", "Speaker B"))
            datetime_str = str(timestamp or "unknown time")

            if self.config.use_bulk:
                from graphiti_core.nodes import EpisodeType
                from graphiti_core.utils.bulk_utils import RawEpisode

                raw_episodes = []
                for idx, turn in enumerate(turns):
                    raw_episodes.append(
                        RawEpisode(
                            name=f"Session {session_num} - Turn {idx}",
                            content=self._format_episode_body(turn),
                            source_description=f"conversation between {speaker_a} and {speaker_b} on {datetime_str}",
                            source=EpisodeType.message,
                            reference_time=reference_time,
                        )
                    )
                self._run_async(
                    graphiti.add_episode_bulk(
                        bulk_episodes=raw_episodes,
                        group_id=sample_id,
                    )
                )
                add_call_count += len(raw_episodes)
            else:
                from tqdm import tqdm

                for idx, turn in enumerate(tqdm(turns, desc=f"  {session_id}", unit="turn", leave=False)):
                    episode_body = self._format_episode_body(turn)
                    self._run_async(
                        graphiti.add_episode(
                            name=f"Session {session_num} - Turn {idx}",
                            episode_body=episode_body,
                            source_description=f"conversation between {speaker_a} and {speaker_b} on {datetime_str}",
                            reference_time=reference_time,
                            group_id=sample_id,
                        )
                    )
                    add_call_count += 1

        community_t0 = time.perf_counter()
        self._run_async(graphiti.build_communities(group_ids=[sample_id]))
        community_ms = (time.perf_counter() - community_t0) * 1000.0
        prepare_ms = (time.perf_counter() - t0) * 1000.0

        self._current_sample_id = sample_id
        self._last_prepare_stats = {
            "add_episode_call_count": add_call_count,
            "build_communities_latency_ms": community_ms,
            **format_ingest_stats(prepare_ms, get_graphiti_llm_usage(graphiti)),
        }

    def _extract_retrieved_facts(self, results: Any) -> dict[str, list[str]]:
        retrieved: dict[str, list[str]] = {"Edges": [], "Nodes": [], "Episodes": [], "Communities": []}
        try:
            for edge in (results.edges or [])[:5]:
                name = edge.name or ""
                fact = edge.fact or ""
                parts = [f"{name}: {fact}"]
                if hasattr(edge, "expired_at") and edge.expired_at:
                    parts.append(f"(Expired at: {edge.expired_at})")
                if hasattr(edge, "valid_at") and edge.valid_at:
                    parts.append(f"(Valid from: {edge.valid_at})")
                if hasattr(edge, "invalid_at") and edge.invalid_at:
                    parts.append(f"(Valid until: {edge.invalid_at})")
                retrieved["Edges"].append("".join(parts))
        except Exception:
            pass
        try:
            for node in (results.nodes or [])[:5]:
                name = node.name or ""
                summary = node.summary or ""
                retrieved["Nodes"].append(f"{name}: {summary}")
        except Exception:
            pass
        try:
            for episode in (results.episodes or []):
                desc = getattr(episode, "source_description", "") or ""
                content = getattr(episode, "content", "") or ""
                retrieved["Episodes"].append(f"{desc}: {content}")
        except Exception:
            pass
        try:
            for community in (results.communities or [])[:3]:
                name = community.name or ""
                summary = community.summary or ""
                retrieved["Communities"].append(f"{name}: {summary}")
        except Exception:
            pass
        return retrieved

    def _build_context(self, retrieved: dict[str, list[str]]) -> str:
        sections = []
        for section_name in ("Edges", "Nodes", "Episodes", "Communities"):
            values = retrieved.get(section_name, [])
            if values:
                section_text = "\n".join(values)
                sections.append(f"[{section_name}]\n{section_text}")
        return "\n\n".join(sections) if sections else ""

    def _item_to_doc(
        self, item: Any, source: str, index: int, sample_id: str | None = None,
        score: float | None = None,
    ) -> Document:
        text = ""
        metadata: dict[str, Any] = {"source": source, "zep_sample_id": sample_id}

        if source == "edge":
            text = f"{getattr(item, 'name', '')}: {getattr(item, 'fact', '')}"
            valid_at = getattr(item, "valid_at", None)
            invalid_at = getattr(item, "invalid_at", None)
            if valid_at:
                metadata["valid_at"] = str(valid_at)
            if invalid_at:
                metadata["invalid_at"] = str(invalid_at)
        elif source == "node":
            text = f"{getattr(item, 'name', '')}: {getattr(item, 'summary', '')}"
        elif source == "episode":
            text = str(getattr(item, "content", "") or "")
            metadata["source_description"] = str(getattr(item, "source_description", "") or "")
        elif source == "community":
            text = f"{getattr(item, 'name', '')}: {getattr(item, 'summary', '')}"

        return Document(
            doc_id=str(getattr(item, "uuid", f"{source}:{index}")),
            text=text,
            score=float(score) if score is not None else None,
            metadata=metadata,
        )

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        graphiti = self.graphiti

        search_t0 = time.perf_counter()
        search_config = build_search_config(self.config.top_k)
        results = self._run_async(
            graphiti.search_(
                query.question,
                config=search_config,
                group_ids=[sample_id],
            )
        )
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        retrieved_facts = self._extract_retrieved_facts(results)
        context_str = self._build_context(retrieved_facts)

        retrieved_docs: list[Document] = []
        edges = getattr(results, "edges", None) or []
        edge_scores = getattr(results, "edge_reranker_scores", None) or []
        for index, edge in enumerate(edges):
            score = edge_scores[index] if index < len(edge_scores) else None
            retrieved_docs.append(self._item_to_doc(edge, "edge", index, sample_id, score))

        nodes = getattr(results, "nodes", None) or []
        node_scores = getattr(results, "node_reranker_scores", None) or []
        for index, node in enumerate(nodes):
            score = node_scores[index] if index < len(node_scores) else None
            retrieved_docs.append(self._item_to_doc(node, "node", index, sample_id, score))

        episodes = getattr(results, "episodes", None) or []
        episode_scores = getattr(results, "episode_reranker_scores", None) or []
        for index, episode in enumerate(episodes):
            score = episode_scores[index] if index < len(episode_scores) else None
            retrieved_docs.append(self._item_to_doc(episode, "episode", index, sample_id, score))

        communities = getattr(results, "communities", None) or []
        community_scores = getattr(results, "community_reranker_scores", None) or []
        for index, community in enumerate(communities):
            score = community_scores[index] if index < len(community_scores) else None
            retrieved_docs.append(self._item_to_doc(community, "community", index, sample_id, score))

        prompt = self.config.prompt_template.format(
            context_str=context_str or "No relevant information found.",
            question=query.question,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "search_latency_ms": search_ms,
                "n_edges": len(edges),
                "n_nodes": len(nodes),
                "n_episodes": len(episodes),
                "n_communities": len(communities),
                "sample_id": sample_id,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text.strip()), trace
