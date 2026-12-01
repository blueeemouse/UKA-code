"""Rerank-IRCoT: iterative retrieval with per-step cross-encoder reranking.

This method composes two components that are strong in the current benchmark
matrix: reranked evidence precision and IRCoT-style reasoning-guided retrieval.
Each iteration retrieves a broader dense candidate set, reranks it with a
cross-encoder, accumulates the reranked evidence, generates one intermediate
reasoning sentence, and uses the accumulated reasoning to form the next query.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever
from ...retrievers.reranker import CrossEncoderReranker
from .ircot_legacy import (
    ANSWER_SYSTEM,
    ANSWER_TEMPLATE,
    COT_SYSTEM,
    COT_TEMPLATE,
    _first_sentence,
)


@dataclass
class RerankIRCoTConfig:
    retrieve_top_k: int = 10
    rerank_top_k: int = 5
    max_steps: int = 4
    max_context_docs: int = 15
    chunk_mode: str = "paragraph"
    max_tokens_per_step: int = 96
    max_answer_tokens: int = 128
    temperature: float = 0.0
    cot_system_prompt: str = COT_SYSTEM
    cot_prompt_template: str = COT_TEMPLATE
    answer_system_prompt: str = ANSWER_SYSTEM
    answer_prompt_template: str = ANSWER_TEMPLATE


class RerankIRCoT(RAGMethod):
    name = "rerank_ircot"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        llm: LLMClient,
        config: RerankIRCoTConfig | None = None,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.config = config or RerankIRCoTConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for d in docs:
                sents = d.metadata.get("sentences") or [d.text]
                for i, s in enumerate(sents):
                    s = (s or "").strip()
                    if not s:
                        continue
                    chunks.append(
                        Document(
                            doc_id=f"{d.doc_id}::{i}",
                            text=s,
                            title=d.title,
                            metadata={"parent_doc_id": d.doc_id, "sent_id": i},
                        )
                    )
            return chunks
        raise ValueError(f"Unknown chunk_mode: {self.config.chunk_mode}")

    def prepare_sample(self, sample: Sample) -> None:
        self.retriever.index_documents(self._chunk(sample.context_docs))

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            parts.append(f"[{i}] Wikipedia Title: {title}\n{doc.text}")
        return "\n\n".join(parts)

    def _merge_docs(self, current: list[Document], new_docs: list[Document]) -> list[Document]:
        seen = {d.doc_id for d in current}
        merged = list(current)
        for doc in new_docs:
            if doc.doc_id in seen:
                continue
            merged.append(doc)
            seen.add(doc.doc_id)
            if len(merged) >= self.config.max_context_docs:
                break
        return merged

    def _retrieve_and_rerank(self, retrieval_query: str) -> tuple[list[Document], dict]:
        dense_t0 = time.perf_counter()
        candidates = self.retriever.search(
            retrieval_query,
            top_k=self.config.retrieve_top_k,
        )
        dense_ms = (time.perf_counter() - dense_t0) * 1000.0

        rerank_t0 = time.perf_counter()
        reranked = self.reranker.rerank(
            retrieval_query,
            candidates,
            top_k=self.config.rerank_top_k,
        )
        rerank_ms = (time.perf_counter() - rerank_t0) * 1000.0

        return reranked, {
            "dense_latency_ms": dense_ms,
            "rerank_latency_ms": rerank_ms,
            "candidate_doc_ids": [d.doc_id for d in candidates],
            "candidate_scores": [d.score for d in candidates],
            "reranked_doc_ids": [d.doc_id for d in reranked],
            "reranked_scores": [d.score for d in reranked],
        }

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        retrieved: list[Document] = []
        retrieval_rounds: list[dict] = []
        reasoning_steps: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        raw_generations: list[str] = []
        retrieval_query = query.question

        for step in range(1, self.config.max_steps + 1):
            docs, round_info = self._retrieve_and_rerank(retrieval_query)
            retrieved = self._merge_docs(retrieved, docs)
            round_info.update(
                {
                    "step": step,
                    "query": retrieval_query,
                    "accumulated_doc_ids": [d.doc_id for d in retrieved],
                }
            )
            retrieval_rounds.append(round_info)

            context = self._format_context(retrieved)
            reasoning = " ".join(reasoning_steps).strip()
            cot_prompt = self.config.cot_prompt_template.format(
                context=context,
                question=query.question,
                reasoning=reasoning or "(none)",
            )
            resp = self.llm.complete(
                cot_prompt,
                system=self.config.cot_system_prompt,
                max_tokens=self.config.max_tokens_per_step,
                temperature=self.config.temperature,
            )
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens

            sentence = _first_sentence(resp.text)
            raw_generations.append(resp.text)
            if not sentence:
                break
            reasoning_steps.append(sentence)
            retrieval_query = f"{query.question}\n{' '.join(reasoning_steps)}".strip()

        context = self._format_context(retrieved)
        reasoning = " ".join(reasoning_steps).strip()
        final_prompt = self.config.answer_prompt_template.format(
            context=context,
            reasoning=reasoning or "(none)",
            question=query.question,
        )
        final_resp = self.llm.complete(
            final_prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.max_answer_tokens,
            temperature=self.config.temperature,
        )
        prompt_tokens += final_resp.prompt_tokens
        completion_tokens += final_resp.completion_tokens
        raw_generations.append("FINAL: " + final_resp.text)

        final_answer = final_resp.text.strip().strip(" .\"'")
        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=retrieved,
            reasoning_steps=reasoning_steps,
            tool_calls=retrieval_rounds,
            prompt=final_prompt,
            raw_completion="\n\n".join(raw_generations),
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "retrieve_top_k": self.config.retrieve_top_k,
                "rerank_top_k": self.config.rerank_top_k,
                "max_steps": self.config.max_steps,
                "max_context_docs": self.config.max_context_docs,
                "retrieval_rounds": retrieval_rounds,
            },
        )
        return Answer(text=final_answer), trace
