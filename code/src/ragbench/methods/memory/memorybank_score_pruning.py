"""Score-distribution-aware evidence pruning for MemoryBank.

This is deliberately an isolated variant: it leaves the original MemoryBank
retrieval and prompting path unchanged, except that it retrieves a fixed
candidate pool and only sends an adaptively selected prefix to the answer LLM.
The decision is training-free and uses only the current query's retrieval
scores, so it does not require a train/dev split.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from ...core.types import Answer, Document, Query, Trace
from .memorybank import MemoryBankConfig, MemoryBankMemoryMethod
from .memorybank_snapshot import MemoryBankSnapshotMixin


@dataclass
class MemoryBankScorePruningConfig(MemoryBankConfig):
    """Configuration for the score-distribution evidence selector.

    ``top_k`` remains the candidate-pool size for compatibility with existing
    runners.  ``raw_top_k`` can explicitly override it.  The default
    cumulative policy is parameter-free with respect to benchmark labels.
    """

    method_name: str = "memorybank_score_pruning"
    raw_top_k: int | None = None
    min_evidence_k: int = 1
    max_evidence_k: int | None = None
    selection_method: str = "cumulative"  # cumulative | entropy | gini | fixed
    cumulative_mass: float = 0.85
    score_temperature: float = 0.05
    fixed_evidence_k: int | None = None
    memory_snapshot_mode: Literal["off", "save", "load"] = "off"
    memory_snapshot_dir: str | None = None


def _softmax_weights(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Convert arbitrary cosine scores, including negative values, to weights."""
    if scores.size == 0:
        return np.asarray([], dtype=np.float64)
    temperature = max(float(temperature), 1e-8)
    scaled = (scores.astype(np.float64) - float(np.max(scores))) / temperature
    weights = np.exp(np.clip(scaled, -700.0, 0.0))
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        return np.full(scores.size, 1.0 / scores.size, dtype=np.float64)
    return weights / total


def select_evidence_prefix(
    scores: np.ndarray,
    config: MemoryBankScorePruningConfig,
) -> tuple[int, dict[str, Any]]:
    """Return a prefix length and auditable score-distribution statistics."""
    n_candidates = int(scores.size)
    if n_candidates == 0:
        return 0, {"selection_reason": "empty_candidate_pool"}

    minimum = min(max(int(config.min_evidence_k), 1), n_candidates)
    maximum = config.max_evidence_k
    maximum = n_candidates if maximum is None else min(max(int(maximum), 1), n_candidates)
    maximum = max(maximum, minimum)
    method = str(config.selection_method).lower()
    weights = _softmax_weights(scores, config.score_temperature)
    cumulative = np.cumsum(weights)
    normalized_entropy = (
        float(-np.sum(weights * np.log(np.maximum(weights, 1e-12))) / math.log(n_candidates))
        if n_candidates > 1
        else 0.0
    )
    # Scores are descending, whereas this closed form expects ascending values.
    ascending = np.sort(weights)
    ranks = np.arange(1, n_candidates + 1, dtype=np.float64)
    gini = float(
        (2.0 * np.sum(ranks * ascending) / n_candidates - (n_candidates + 1.0) / n_candidates)
    )

    if method == "cumulative":
        threshold = min(max(float(config.cumulative_mass), 0.0), 1.0)
        selected = int(np.searchsorted(cumulative, threshold, side="left")) + 1
        reason = "cumulative_mass"
    elif method == "entropy":
        # exp(H) is the effective number of equally weighted candidates.
        entropy = -float(np.sum(weights * np.log(np.maximum(weights, 1e-12))))
        selected = int(math.ceil(math.exp(entropy)))
        reason = "entropy_effective_support"
    elif method == "gini":
        # For a uniform distribution (G=0) retain all; for a concentrated one
        # (G -> 1) retain few.  This is a deterministic budget rule, not a label.
        selected = int(math.ceil(n_candidates * (1.0 - gini)))
        reason = "gini_concentration"
    elif method == "fixed":
        selected = int(config.fixed_evidence_k or maximum)
        reason = "fixed_budget"
    else:
        raise ValueError(
            "selection_method must be one of cumulative, entropy, gini, fixed; "
            f"got {config.selection_method!r}"
        )

    selected = min(max(selected, minimum), maximum)
    return selected, {
        "selection_method": method,
        "selection_reason": reason,
        "raw_scores": [float(score) for score in scores],
        "normalized_score_weights": [float(weight) for weight in weights],
        "cumulative_score_mass": [float(value) for value in cumulative],
        "selected_cumulative_mass": float(cumulative[selected - 1]),
        "normalized_entropy": normalized_entropy,
        "gini": gini,
        "min_evidence_k": minimum,
        "max_evidence_k": maximum,
    }


class MemoryBankScorePruningMemoryMethod(MemoryBankSnapshotMixin, MemoryBankMemoryMethod):
    """Conversation MemoryBank with training-free adaptive evidence budgets."""

    name = "memorybank_score_pruning"

    def __init__(self, config: MemoryBankScorePruningConfig, answer_llm):
        if config.enable_forgetting:
            raise ValueError(
                "memorybank_score_pruning does not combine with the forgetting "
                "ablation; use a separate, explicitly designed variant instead."
            )
        if config.method_name == "memorybank":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    @property
    def score_pruning_config(self) -> MemoryBankScorePruningConfig:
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
        # Avoid a full O(N log N) sort over a large memory bank.  Partition is
        # O(N); only the small candidate pool is subsequently sorted.
        candidate_indices = np.argpartition(-similarities, candidate_count - 1)[:candidate_count]
        candidate_indices = candidate_indices[np.argsort(-similarities[candidate_indices], kind="stable")]
        candidate_scores = similarities[candidate_indices]
        selected_count, selection_stats = select_evidence_prefix(
            candidate_scores, self.score_pruning_config
        )
        selected_indices = candidate_indices[:selected_count]
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        retrieved_docs: list[Document] = []
        retrieved_texts: list[str] = []
        for rank, raw_index in enumerate(selected_indices):
            index = int(raw_index)
            text = self._memory_docs[index]
            retrieved_docs.append(Document(
                doc_id=f"memorybank_score_pruning:{sample_id}:{index}",
                text=text,
                score=float(similarities[index]),
                metadata={
                    "source": self.name,
                    "similarity": float(similarities[index]),
                    "doc_index": index,
                    "retrieval_rank": rank,
                    "candidate_rank": rank,
                    "source_ids": self._memory_doc_source_ids[index]
                    if index < len(self._memory_doc_source_ids) else [],
                },
            ))
            retrieved_texts.append(text)

        prompt = self.config.answer_prompt.format(
            context_str=self._format_memories(retrieved_texts), query_str=query.question
        )
        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt, max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        return Answer(text=response.text), Trace(
            retrieved_docs=retrieved_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "llm_latency_ms": llm_ms,
                "memory_search_latency_ms": search_ms,
                "n_raw_candidates": candidate_count,
                "n_selected_memories": selected_count,
                "selected_doc_indices": [int(index) for index in selected_indices],
                "candidate_doc_indices": [int(index) for index in candidate_indices],
                "n_total_memory_docs": len(self._memory_docs),
                "forgetting_enabled": False,
                **selection_stats,
                **self._last_prepare_stats,
            },
        )
