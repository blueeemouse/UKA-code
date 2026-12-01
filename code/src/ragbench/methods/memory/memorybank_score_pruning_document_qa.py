"""Document-QA counterpart of score-distribution-aware MemoryBank pruning."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from ...core.types import Answer, Document, Query, Trace
from .document_qa import format_document_qa_context
from .memorybank_document_qa import MemoryBankDocumentQAConfig, MemoryBankDocumentQAMethod
from .memorybank_score_pruning import (
    MemoryBankScorePruningConfig,
    select_evidence_prefix,
)
from .memorybank_snapshot import MemoryBankSnapshotMixin


@dataclass
class MemoryBankScorePruningDocumentQAConfig(MemoryBankDocumentQAConfig):
    """DocQA configuration; selection fields mirror the conversation variant."""

    method_name: str = "memorybank_score_pruning_docqa"
    raw_top_k: int | None = None
    min_evidence_k: int = 1
    max_evidence_k: int | None = None
    selection_method: str = "cumulative"
    cumulative_mass: float = 0.85
    score_temperature: float = 0.05
    fixed_evidence_k: int | None = None
    memory_snapshot_mode: Literal["off", "save", "load"] = "off"
    memory_snapshot_dir: str | None = None


class MemoryBankScorePruningDocumentQAMethod(MemoryBankSnapshotMixin, MemoryBankDocumentQAMethod):
    """Use the same source-document ingestion, then prune answer evidence."""

    name = "memorybank_score_pruning_docqa"

    def __init__(self, config: MemoryBankScorePruningDocumentQAConfig, answer_llm):
        if config.method_name == "memorybank_docqa":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    @property
    def score_pruning_config(self) -> MemoryBankScorePruningDocumentQAConfig:
        return self.config  # type: ignore[return-value]

    def _candidate_count(self) -> int:
        configured = self.score_pruning_config.raw_top_k
        return int(configured if configured is not None else self.config.top_k)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        if self._doc_embeddings is None or not self._memory_docs:
            return super().answer(query)

        search_t0 = time.perf_counter()
        query_embedding = np.asarray(
            self._embedder.encode([query.question], show_progress_bar=False)[0], dtype=np.float32
        )
        doc_matrix = self._doc_embeddings
        denominator = np.maximum(
            np.linalg.norm(doc_matrix, axis=1) * max(np.linalg.norm(query_embedding), 1e-12),
            1e-12,
        )
        similarities = np.dot(doc_matrix, query_embedding) / denominator
        candidate_count = min(max(self._candidate_count(), 1), len(self._memory_docs))
        # Partition all candidates in O(N), then sort only raw_top_k items.
        candidate_indices = np.argpartition(-similarities, candidate_count - 1)[:candidate_count]
        candidate_indices = candidate_indices[np.argsort(-similarities[candidate_indices], kind="stable")]
        candidate_scores = similarities[candidate_indices]
        # The common selector only relies on these shared config attributes.
        selected_count, selection_stats = select_evidence_prefix(
            candidate_scores, self.score_pruning_config  # type: ignore[arg-type]
        )
        selected_indices = candidate_indices[:selected_count]
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        docs: list[Document] = []
        for rank, raw_index in enumerate(selected_indices):
            index = int(raw_index)
            docs.append(Document(
                doc_id=f"memorybank_score_pruning_docqa:{sample_id}:{index}",
                text=self._memory_docs[index],
                score=float(similarities[index]),
                metadata={
                    "source": self.name,
                    "memory_type": self._memory_doc_types[index],
                    "retrieval_rank": rank,
                    "candidate_rank": rank,
                    "doc_index": index,
                    "source_ids": self._memory_doc_source_ids[index],
                    "input_mode": "document_qa",
                },
            ))
        context = format_document_qa_context(docs) or "No retrieved documents."
        prompt = self.config.answer_prompt.format(context=context, question=query.question)
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=response.text.strip()), Trace(
            retrieved_docs=docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "input_mode": "document_qa",
                "memory_search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                "n_raw_candidates": candidate_count,
                "n_selected_memories": selected_count,
                "n_selected_original_documents": sum(
                    doc.metadata.get("memory_type") == "document" for doc in docs
                ),
                "n_selected_summaries": sum(
                    doc.metadata.get("memory_type") == "summary" for doc in docs
                ),
                "selected_doc_indices": [int(index) for index in selected_indices],
                "candidate_doc_indices": [int(index) for index in candidate_indices],
                **selection_stats,
                **self._last_prepare_stats,
            },
        )
