"""Isolated MemoryBank variant for the I11 forgetting ablation."""

from __future__ import annotations

import datetime as dt
import random
import time
from dataclasses import dataclass

import numpy as np

from ...core.types import Answer, Document, Query, Trace
from .memorybank import MemoryBankConfig, MemoryBankMemoryMethod


@dataclass
class MemoryBankForgettingConfig(MemoryBankConfig):
    initial_forget_ratio: float = 0.10
    lifetime_forget_ratio: float = 0.30
    max_forget_ratio_per_query: float = 0.01
    min_active_docs: int | None = None
    query_interval_days: float = 1.0


class MemoryBankForgettingMemoryMethod(MemoryBankMemoryMethod):
    """Use the baseline batch protocol with forgetting enabled by configuration.

    This intentionally inherits the baseline's full-context ingest and does not
    introduce per-query history truncation. Forgetting uses two clocks: source
    session dates for the initial prepare-time pass, then a logical clock that
    starts at zero when the prepared memory bank goes online.
    """

    name = "memorybank_forgetting"

    def __init__(self, config: MemoryBankForgettingConfig, answer_llm):
        super().__init__(config=config, answer_llm=answer_llm)
        self.config = config
        self._memory_doc_last_recall_dates: list[dt.date | None] = []
        self._memory_doc_logical_last_recall_days: list[float] = []
        self._logical_time_days = 0.0
        self._initial_doc_count = 0
        self._initial_deleted_count = 0
        self._lifetime_deleted_count = 0
        self._deletion_events: list[dict[str, object]] = []
        self._query_index = 0

    @property
    def _reference_date(self) -> dt.date | None:
        return self._latest_session_date

    def _min_active(self) -> int:
        configured = self.config.min_active_docs
        return max(int(configured if configured is not None else self.config.top_k), 0)

    def _source_retention(self, idx: int, reference_date: dt.date | None) -> float:
        doc_date = self._memory_doc_last_recall_dates[idx]
        if doc_date is None or reference_date is None:
            return 1.0
        days_elapsed = max((reference_date - doc_date).days, 0)
        return self._forgetting_retrievability(
            days_elapsed, self._memory_doc_strengths[idx]
        )

    def _logical_retention(self, idx: int, logical_time_days: float) -> float:
        last_recall = self._memory_doc_logical_last_recall_days[idx]
        days_elapsed = max(logical_time_days - last_recall, 0.0)
        return self._forgetting_retrievability(
            days_elapsed, self._memory_doc_strengths[idx]
        )

    def _retention_for_phase(self, idx: int, phase: str) -> float:
        if phase == "initial":
            return self._source_retention(idx, self._reference_date)
        return self._logical_retention(idx, self._logical_time_days)

    @staticmethod
    def _weighted_sample_without_replacement(
        candidates: list[int], weights: list[float], count: int
    ) -> list[int]:
        selected: list[int] = []
        remaining = list(zip(candidates, weights, strict=True))
        for _ in range(min(count, len(remaining))):
            total = sum(max(weight, 0.0) for _, weight in remaining)
            if total <= 0.0:
                choice_pos = random.randrange(len(remaining))
            else:
                threshold = random.random() * total
                cumulative = 0.0
                choice_pos = len(remaining) - 1
                for pos, (_, weight) in enumerate(remaining):
                    cumulative += max(weight, 0.0)
                    if threshold < cumulative:
                        choice_pos = pos
                        break
            selected.append(remaining.pop(choice_pos)[0])
        return selected

    def _candidate_indices(self, phase: str) -> tuple[list[int], list[float]]:
        candidates: list[int] = []
        weights: list[float] = []
        for idx in range(len(self._memory_docs)):
            retention = self._retention_for_phase(idx, phase)
            if random.random() >= retention:
                candidates.append(idx)
                weights.append(max(1.0 - retention, 0.0))
        return candidates, weights

    def _delete_indices(
        self,
        indices: list[int],
        *,
        phase: str,
    ) -> int:
        if not indices:
            return 0
        selected = set(indices)
        old_docs = self._memory_docs
        for idx in sorted(selected):
            self._deletion_events.append(
                {
                    "query_index": self._query_index,
                    "phase": phase,
                    "doc_index": idx,
                    "doc_date": (
                        self._memory_doc_session_dates[idx].isoformat()
                        if self._memory_doc_session_dates[idx] is not None
                        else None
                    ),
                    "source_last_recall_date": (
                        self._memory_doc_last_recall_dates[idx].isoformat()
                        if self._memory_doc_last_recall_dates[idx] is not None
                        else None
                    ),
                    "logical_last_recall_time_days": self._memory_doc_logical_last_recall_days[idx],
                    "strength": self._memory_doc_strengths[idx],
                    "retrievability": self._retention_for_phase(idx, phase),
                }
            )
        keep = [idx for idx in range(len(old_docs)) if idx not in selected]
        self._memory_docs = [self._memory_docs[idx] for idx in keep]
        self._memory_doc_source_ids = [self._memory_doc_source_ids[idx] for idx in keep]
        self._memory_doc_session_dates = [self._memory_doc_session_dates[idx] for idx in keep]
        self._memory_doc_last_recall_dates = [self._memory_doc_last_recall_dates[idx] for idx in keep]
        self._memory_doc_logical_last_recall_days = [
            self._memory_doc_logical_last_recall_days[idx] for idx in keep
        ]
        self._memory_doc_strengths = [self._memory_doc_strengths[idx] for idx in keep]
        if self._doc_embeddings is not None:
            self._doc_embeddings = self._doc_embeddings[keep]
        return len(selected)

    def _forget_with_budget(self, *, phase: str) -> int:
        candidates, weights = self._candidate_indices(phase)
        if not candidates:
            return 0
        current_count = len(self._memory_docs)
        room = max(current_count - self._min_active(), 0)
        if phase == "initial":
            budget = int(self.config.initial_forget_ratio * self._initial_doc_count)
            budget = min(
                budget,
                int(self.config.lifetime_forget_ratio * self._initial_doc_count),
            )
        else:
            budget = int(np.ceil(self.config.max_forget_ratio_per_query * self._initial_doc_count))
            budget = min(
                budget,
                int(self.config.lifetime_forget_ratio * self._initial_doc_count)
                - self._lifetime_deleted_count,
            )
        budget = max(min(budget, room), 0)
        chosen = self._weighted_sample_without_replacement(candidates, weights, budget)
        deleted = self._delete_indices(chosen, phase=phase)
        if phase == "initial":
            self._initial_deleted_count += deleted
        self._lifetime_deleted_count += deleted
        return deleted

    def prepare_sample(self, sample) -> None:
        super().prepare_sample(sample)
        self._initial_doc_count = len(self._memory_docs)
        self._initial_deleted_count = 0
        self._lifetime_deleted_count = 0
        self._deletion_events = []
        self._query_index = 0
        self._logical_time_days = 0.0
        self._memory_doc_last_recall_dates = list(self._memory_doc_session_dates)
        self._memory_doc_logical_last_recall_days = [0.0] * len(self._memory_docs)
        if self.config.enable_forgetting:
            self._forget_with_budget(phase="initial")
        self._last_prepare_stats.update(
            {
                "initial_doc_count": self._initial_doc_count,
                "initial_deleted_count": self._initial_deleted_count,
                "active_doc_count_after_prepare": len(self._memory_docs),
                "forgetting_policy": "bounded_permanent",
                "initial_time_protocol": "source_session_dates",
                "query_time_protocol": "logical_clock",
                "query_interval_days": max(float(self.config.query_interval_days), 0.0),
            }
        )

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        self._logical_time_days = self._query_index * max(
            float(self.config.query_interval_days), 0.0
        )
        top_k = min(max(int(self.config.top_k), 1), len(self._memory_docs))
        if self._doc_embeddings is None or not self._memory_docs:
            return Answer(text="No information available in memory."), Trace(
                retrieved_docs=[], prompt=None, raw_completion=None, token_usage={},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra={"memory_empty": True, **self._last_prepare_stats},
            )

        search_t0 = time.perf_counter()
        query_embedding = np.asarray(
            self._embedder.encode([query.question], show_progress_bar=False)[0], dtype=np.float32
        )
        doc_matrix = self._doc_embeddings
        similarities = np.dot(doc_matrix, query_embedding) / np.maximum(
            np.linalg.norm(doc_matrix, axis=1) * max(np.linalg.norm(query_embedding), 1e-12),
            1e-12,
        )
        top_indices = np.argsort(-similarities)[:top_k]
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        retrieved_docs: list[Document] = []
        retrieved_texts: list[str] = []
        for rank, idx in enumerate(top_indices):
            idx = int(idx)
            retrieved_docs.append(Document(
                doc_id=f"memorybank_forgetting:{sample_id}:{idx}",
                text=self._memory_docs[idx], score=float(similarities[idx]),
                metadata={
                    "source": "memorybank_forgetting", "similarity": float(similarities[idx]),
                    "doc_index": idx, "retrieval_rank": rank,
                    "source_ids": self._memory_doc_source_ids[idx],
                },
            ))
            retrieved_texts.append(self._memory_docs[idx])

        if self.config.enable_forgetting:
            for doc in retrieved_docs:
                idx = int(doc.metadata["doc_index"])
                self._memory_doc_strengths[idx] += 1.0
                self._memory_doc_logical_last_recall_days[idx] = self._logical_time_days
        deleted_this_query = self._forget_with_budget(phase="query") if self.config.enable_forgetting else 0
        self._query_index += 1

        prompt = self.config.answer_prompt.format(
            context_str=self._format_memories(retrieved_texts), query_str=query.question
        )
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt, max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        trace = Trace(
            retrieved_docs=retrieved_docs, prompt=prompt, raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "llm_latency_ms": llm_ms, "memory_search_latency_ms": search_ms,
                "n_retrieved_memories": len(retrieved_docs), "n_total_memory_docs": len(self._memory_docs),
                "forgetting_enabled": self.config.enable_forgetting,
                "forgetting_policy": "bounded_permanent",
                "n_forgotten_docs": deleted_this_query,
                "initial_doc_count": self._initial_doc_count,
                "initial_deleted_count": self._initial_deleted_count,
                "lifetime_deleted_count": self._lifetime_deleted_count,
                "active_doc_count": len(self._memory_docs),
                "logical_time_days": self._logical_time_days,
                "query_index": self._query_index - 1,
                "query_interval_days": max(float(self.config.query_interval_days), 0.0),
                "deletion_event_count": len(self._deletion_events),
                "deletion_events": list(self._deletion_events),
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text), trace
