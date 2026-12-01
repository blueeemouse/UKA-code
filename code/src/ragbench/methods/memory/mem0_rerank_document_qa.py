"""Mem0 document QA with a post-retrieval cross-encoder reranker."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import cast

from ...core.types import Answer, Query, Trace
from ...retrievers.reranker import CrossEncoderReranker
from .document_qa import format_document_qa_context
from .mem0_document_qa import Mem0DocumentQAConfig, Mem0DocumentQAMethod


@dataclass
class Mem0RerankDocumentQAConfig(Mem0DocumentQAConfig):
    """Configuration for the fixed ``Mem0 retrieve-5 -> rerank-3`` ablation."""

    candidate_top_k: int = 5
    rerank_top_k: int = 3
    reranker_model: str = "/raid5/zhiyangli/model/bge-reranker-v2-m3"
    reranker_device: str | None = None
    reranker_batch_size: int = 32
    reranker_max_length: int = 512


class Mem0RerankDocumentQAMethod(Mem0DocumentQAMethod):
    """Keep three cross-encoder-ranked memories from five Mem0 candidates.

    The parent class owns ingestion and snapshot lifecycle.  Consequently this
    method can load an existing ``mem0_docqa`` snapshot without rebuilding it.
    """

    name = "mem0_docqa_rerank"

    def __init__(
        self,
        config: Mem0RerankDocumentQAConfig,
        answer_llm,
        reranker: CrossEncoderReranker | None = None,
    ):
        if config.candidate_top_k < 1:
            raise ValueError("candidate_top_k must be positive")
        if config.rerank_top_k < 1:
            raise ValueError("rerank_top_k must be positive")
        if config.rerank_top_k > config.candidate_top_k:
            raise ValueError("rerank_top_k must not exceed candidate_top_k")
        if config.method_name in {"mem0", "mem0_docqa"}:
            config = replace(
                config,
                method_name=self.name,
                storage_method_name=config.storage_method_name or "mem0_docqa",
            )
        super().__init__(config, answer_llm)
        self.reranker = reranker or CrossEncoderReranker(
            config.reranker_model,
            device=config.reranker_device,
            batch_size=config.reranker_batch_size,
            max_length=config.reranker_max_length,
        )

    @property
    def rerank_config(self) -> Mem0RerankDocumentQAConfig:
        return cast(Mem0RerankDocumentQAConfig, self.config)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.memory is None or self._document_user_id is None:
            raise RuntimeError("Mem0 document-QA method is not prepared.")

        t0 = time.perf_counter()
        search_t0 = time.perf_counter()
        payload = self.memory.search(
            query=query.question,
            filters={"user_id": self._document_user_id},
            top_k=self.rerank_config.candidate_top_k,
        )
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        results = self._extract_results(payload)
        candidates = [
            self._memory_to_doc(item, self._document_user_id, index)
            for index, item in enumerate(results)
        ]

        rerank_t0 = time.perf_counter()
        docs = self.reranker.rerank(
            query.question,
            candidates,
            top_k=self.rerank_config.rerank_top_k,
        )
        rerank_ms = (time.perf_counter() - rerank_t0) * 1000.0
        context = format_document_qa_context(docs) or "No retrieved documents."
        prompt = self.config.prompt_template.format(context=context, question=query.question)

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=self._response_text(response.text)), Trace(
            retrieved_docs=docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "input_mode": "document_qa",
                "memory_search_latency_ms": search_ms,
                "rerank_latency_ms": rerank_ms,
                "llm_latency_ms": llm_ms,
                "candidate_top_k": self.rerank_config.candidate_top_k,
                "rerank_top_k": self.rerank_config.rerank_top_k,
                "n_candidates_before_rerank": len(candidates),
                "n_retrieved": len(docs),
                "document_user_id": self._document_user_id,
                **self._last_prepare_stats,
            },
        )
