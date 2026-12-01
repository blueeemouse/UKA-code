"""Conversation Mem0 with per-speaker post-retrieval cross-encoder reranking."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, cast

from ...core.types import Answer, Document, Query, Trace
from ...retrievers.reranker import CrossEncoderReranker
from .mem0 import Mem0Config, Mem0MemoryMethod


@dataclass
class Mem0RerankConfig(Mem0Config):
    """Keep six reranked memories from each speaker's dense top ten."""

    rerank_top_k: int = 6
    reranker_model: str = "/raid5/zhiyangli/model/bge-reranker-v2-m3"
    reranker_device: str | None = "cuda:0"
    reranker_batch_size: int = 32
    reranker_max_length: int = 512


class Mem0RerankMemoryMethod(Mem0MemoryMethod):
    """Rerank each speaker independently without changing Mem0 ingestion."""

    name = "mem0_rerank"

    def __init__(
        self,
        config: Mem0RerankConfig,
        answer_llm,
        reranker: CrossEncoderReranker | None = None,
    ):
        if config.rerank_top_k < 1:
            raise ValueError("rerank_top_k must be positive")
        if config.rerank_top_k > config.top_k:
            raise ValueError("rerank_top_k must not exceed top_k")
        if config.method_name == "mem0":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)
        self.reranker = reranker or CrossEncoderReranker(
            config.reranker_model,
            device=config.reranker_device,
            batch_size=config.reranker_batch_size,
            max_length=config.reranker_max_length,
        )

    @property
    def rerank_config(self) -> Mem0RerankConfig:
        return cast(Mem0RerankConfig, self.config)

    def _rerank_candidates(self, items: list[dict[str, Any]], user_id: str) -> list[Document]:
        """Render the same speaker/time evidence the answer prompt will expose."""
        candidates: list[Document] = []
        for index, item in enumerate(items):
            document = self._memory_to_doc(item, user_id, index)
            metadata = item.get("metadata") or {}
            speaker = metadata.get("speaker") or document.title or ""
            timestamp = metadata.get("timestamp") or item.get("created_at") or ""
            memory = self._memory_text(item).strip()
            if speaker and timestamp:
                rendered = f"{speaker} at {timestamp}: {memory}"
            elif timestamp:
                rendered = f"[{timestamp}] {memory}"
            else:
                rendered = memory
            candidates.append(
                Document(
                    doc_id=document.doc_id,
                    text=rendered,
                    title=document.title,
                    score=document.score,
                    metadata=document.metadata,
                )
            )
        return candidates

    def _rerank_speaker(
        self,
        question: str,
        items: list[dict[str, Any]],
        user_id: str,
    ) -> tuple[list[dict[str, Any]], list[Document]]:
        candidates = self._rerank_candidates(items, user_id)
        reranked_docs = self.reranker.rerank(
            question,
            candidates,
            top_k=self.rerank_config.rerank_top_k,
        )
        item_by_id = {
            str(item.get("id") or f"{user_id}:memory:{index}"): item
            for index, item in enumerate(items)
        }
        selected_items = [item_by_id[document.doc_id] for document in reranked_docs if document.doc_id in item_by_id]
        return selected_items, reranked_docs

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        speaker_a = str(query.metadata.get("speaker_a") or self._current_speaker_a or "speaker_a")
        speaker_b = str(query.metadata.get("speaker_b") or self._current_speaker_b or "speaker_b")
        speaker_a_user_id, speaker_b_user_id = self._user_ids(sample_id)

        search_t0 = time.perf_counter()
        speaker_a_t0 = time.perf_counter()
        speaker_a_search = self._search_user_memories(query.question, speaker_a_user_id, self.config.top_k)
        speaker_a_search_ms = (time.perf_counter() - speaker_a_t0) * 1000.0
        speaker_b_t0 = time.perf_counter()
        speaker_b_search = self._search_user_memories(query.question, speaker_b_user_id, self.config.top_k)
        speaker_b_search_ms = (time.perf_counter() - speaker_b_t0) * 1000.0
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        speaker_a_candidates = self._extract_results(speaker_a_search)
        speaker_b_candidates = self._extract_results(speaker_b_search)
        rerank_t0 = time.perf_counter()
        speaker_a_results, speaker_a_docs = self._rerank_speaker(
            query.question, speaker_a_candidates, speaker_a_user_id
        )
        speaker_b_results, speaker_b_docs = self._rerank_speaker(
            query.question, speaker_b_candidates, speaker_b_user_id
        )
        rerank_ms = (time.perf_counter() - rerank_t0) * 1000.0

        prompt = self.config.prompt_template.format(
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            speaker_a_memories=self._format_memories(speaker_a_results),
            speaker_b_memories=self._format_memories(speaker_b_results),
            question=query.question,
        )
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=self._response_text(response.text)), Trace(
            retrieved_docs=speaker_a_docs + speaker_b_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "llm_latency_ms": llm_ms,
                "memory_search_latency_ms": search_ms,
                "speaker_a_search_latency_ms": speaker_a_search_ms,
                "speaker_b_search_latency_ms": speaker_b_search_ms,
                "rerank_latency_ms": rerank_ms,
                "candidate_top_k_per_speaker": self.config.top_k,
                "rerank_top_k_per_speaker": self.rerank_config.rerank_top_k,
                "n_speaker_a_candidates_before_rerank": len(speaker_a_candidates),
                "n_speaker_b_candidates_before_rerank": len(speaker_b_candidates),
                "n_speaker_a_memories": len(speaker_a_results),
                "n_speaker_b_memories": len(speaker_b_results),
                "speaker_a_user_id": speaker_a_user_id,
                "speaker_b_user_id": speaker_b_user_id,
                **self._last_prepare_stats,
            },
        )
