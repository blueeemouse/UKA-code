"""A-MEM snapshot and retrieval ablations.

The classes reuse A-MEM's normal write/evolution path and provide reader-side
variants such as fixed-snapshot loading, raw-content retrieval keys, and
no-link direct dense replacement.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from .amem import AMemConfig, AMemMemoryMethod
from .amem_document_qa import AMemDocumentQAConfig, AMemDocumentQAMethod


@dataclass
class AMemSnapshotConfig(AMemConfig):
    """A-MEM configuration with reusable post-evolution snapshot support."""

    memory_snapshot_mode: Literal["off", "save", "load"] = "off"
    memory_snapshot_dir: str | None = None


@dataclass
class AMemSnapshotDocumentQAConfig(AMemDocumentQAConfig):
    """Document-QA configuration with reusable post-evolution snapshots."""

    memory_snapshot_mode: Literal["off", "save", "load"] = "off"
    memory_snapshot_dir: str | None = None


@dataclass
class AMemNoLinkReadConfig(AMemSnapshotConfig):
    """Configuration for flat dense replacement of A-MEM link reads."""

    method_name: str = "amem_i02_no_link_read"
    expand_linked_neighbors: bool = False
    direct_candidate_limit: int | None = None


@dataclass
class AMemNoLinkReadDocumentQAConfig(AMemSnapshotDocumentQAConfig):
    """Document-QA configuration for the same read-only I02 intervention."""

    method_name: str = "amem_docqa_i02_no_link_read"
    expand_linked_neighbors: bool = False
    direct_candidate_limit: int | None = None


class _AMemSnapshotMixin:
    """Persist/load A-MEM after its normal write and evolution lifecycle."""

    @staticmethod
    def _snapshot_input_fingerprint(sample) -> str:
        payload = {
            "sample_id": sample.sample_id or sample.qid,
            "context_docs": [
                {"doc_id": doc.doc_id, "title": doc.title, "text": doc.text, "metadata": doc.metadata}
                for doc in sample.context_docs
            ],
            "conversation_turns": sample.conversation_turns,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _snapshot_paths(self, sample) -> tuple[Path, Path]:
        if not self.config.memory_snapshot_dir:
            raise ValueError("memory_snapshot_dir is required when memory_snapshot_mode is save or load")
        sample_id = str(sample.sample_id or sample.qid)
        safe_id = "".join(char if char.isalnum() or char in "-_" else "-" for char in sample_id)[:100]
        stem = f"{safe_id}__{self._snapshot_input_fingerprint(sample)[:16]}"
        root = Path(self.config.memory_snapshot_dir)
        return root / f"{stem}.json", root / f"{stem}.npz"

    @staticmethod
    def _note_payload(note: Any) -> dict[str, Any]:
        return {
            "id": str(getattr(note, "id", "")),
            "content": str(getattr(note, "content", "")),
            "keywords": list(getattr(note, "keywords", None) or []),
            "links": list(getattr(note, "links", None) or []),
            "importance_score": float(getattr(note, "importance_score", 1.0) or 1.0),
            "retrieval_count": int(getattr(note, "retrieval_count", 0) or 0),
            "timestamp": str(getattr(note, "timestamp", "") or ""),
            "last_accessed": str(getattr(note, "last_accessed", "") or ""),
            "context": str(getattr(note, "context", "") or ""),
            "evolution_history": list(getattr(note, "evolution_history", None) or []),
            "category": str(getattr(note, "category", "") or ""),
            "tags": list(getattr(note, "tags", None) or []),
        }

    def _save_memory_snapshot(self, sample) -> None:
        json_path, vectors_path = self._snapshot_paths(sample)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        retriever = self.memory_system.retriever
        embeddings = getattr(retriever, "embeddings", None)
        if embeddings is None:
            raise RuntimeError("Cannot snapshot A-MEM without retrieval embeddings")
        notes = [self._note_payload(note) for note in self._all_memories()]
        payload = {
            "format_version": 1,
            "sample_id": sample.sample_id or sample.qid,
            "input_fingerprint": self._snapshot_input_fingerprint(sample),
            "notes": notes,
            "note_source_map": self._note_source_map,
            "retriever_corpus": list(getattr(retriever, "corpus", []) or []),
            "embedding_model": self.config.memory_embedding_model,
            "vectors_file": vectors_path.name,
        }
        temporary_vectors = vectors_path.with_suffix(f".tmp-{os.getpid()}.npz")
        temporary_json = json_path.with_suffix(f".tmp-{os.getpid()}.json")
        np.savez_compressed(temporary_vectors, embeddings=np.asarray(embeddings))
        temporary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary_vectors, vectors_path)
        os.replace(temporary_json, json_path)
        self._last_prepare_stats.update(
            {
                "memory_snapshot_mode": "save",
                "memory_snapshot_path": str(json_path),
                "memory_snapshot_input_fingerprint": payload["input_fingerprint"],
            }
        )

    def _load_memory_snapshot(self, sample) -> None:
        json_path, vectors_path = self._snapshot_paths(sample)
        if not json_path.is_file() or not vectors_path.is_file():
            raise FileNotFoundError(f"A-MEM snapshot pair not found: {json_path}, {vectors_path}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.get("format_version") != 1:
            raise RuntimeError(f"Unsupported A-MEM snapshot format: {json_path}")
        fingerprint = self._snapshot_input_fingerprint(sample)
        if payload.get("sample_id") != (sample.sample_id or sample.qid) or payload.get("input_fingerprint") != fingerprint:
            raise RuntimeError(f"A-MEM snapshot does not match input sample: {json_path}")
        if payload.get("embedding_model") != self.config.memory_embedding_model:
            raise RuntimeError("A-MEM snapshot embedding model does not match the requested configuration")
        memory_layer = self._import_memory_layer()
        retriever = memory_layer.SimpleEmbeddingRetriever(self.config.memory_embedding_model)
        vectors = np.load(vectors_path, allow_pickle=False)["embeddings"]
        retriever.corpus = [str(item) for item in payload.get("retriever_corpus") or []]
        retriever.embeddings = vectors
        retriever.document_ids = {text: index for index, text in enumerate(retriever.corpus)}
        memories = {}
        for note_payload in payload.get("notes") or []:
            note = memory_layer.MemoryNote(**note_payload, llm_controller=None)
            memories[str(note.id)] = note
        if len(retriever.corpus) != len(memories) or len(vectors) != len(memories):
            raise RuntimeError(f"Invalid A-MEM snapshot cardinality: {json_path}")
        self.memory_system = SimpleNamespace(memories=memories, retriever=retriever)
        self._note_source_map = {
            str(note_id): [str(source_id) for source_id in source_ids]
            for note_id, source_ids in (payload.get("note_source_map") or {}).items()
        }
        self._current_sample_id = sample.sample_id or sample.qid
        self._last_prepare_stats = {
            "prepare_latency_ms": 0.0,
            "memory_add_count": 0,
            "n_memories": len(memories),
            "prepare_token_usage_available": True,
            "memory_llm_prompt_tokens": 0,
            "memory_llm_completion_tokens": 0,
            "memory_llm_total_tokens": 0,
            "memory_snapshot_mode": "load",
            "memory_snapshot_path": str(json_path),
            "memory_snapshot_input_fingerprint": fingerprint,
        }

    def prepare_sample(self, sample) -> None:
        mode = self.config.memory_snapshot_mode
        if mode == "load":
            self._load_memory_snapshot(sample)
            return
        if mode not in {"off", "save"}:
            raise ValueError(f"Unsupported memory_snapshot_mode: {mode!r}")
        super().prepare_sample(sample)
        if mode == "save":
            self._save_memory_snapshot(sample)

    def _source_groups(self, memories: list[Any]) -> list[list[str]]:
        """Return deterministic source attribution for reader-candidate notes."""
        return [
            list(self._note_source_map.get(str(memory.id), []))
            for memory in memories
        ]

    def _retrieve_context(self, question: str):
        """Add paired-read attribution without changing baseline selection."""
        result = super()._retrieve_context(question)
        root_memories, context_memories, *_ = result
        root_ids = {str(memory.id) for memory in root_memories}
        linked_memories = [
            memory for memory in context_memories if str(memory.id) not in root_ids
        ]
        self._last_read_stats = {
            "read_mode": "baseline_root_plus_links",
            "root_note_ids": [str(memory.id) for memory in root_memories],
            "root_source_id_groups": self._source_groups(root_memories),
            "linked_note_ids": [str(memory.id) for memory in linked_memories],
            "linked_source_id_groups": self._source_groups(linked_memories),
            "n_link_expanded": len(linked_memories),
        }
        return result

    def answer(self, query):
        answer, trace = super().answer(query)
        trace.extra.update(getattr(self, "_last_read_stats", {}))
        return answer, trace


@dataclass
class AMemRawKeyConfig(AMemSnapshotConfig):
    """A-MEM I01: embed only the original note content for root retrieval."""

    method_name: str = "amem_i01_raw_key"


@dataclass
class AMemRawKeyDocumentQAConfig(AMemSnapshotDocumentQAConfig):
    """Document-QA configuration for the I01 raw-content retrieval key."""

    method_name: str = "amem_docqa_i01_raw_key"


class _AMemRawKeyMixin(_AMemSnapshotMixin):
    """Keep A-MEM writes intact while replacing only the retrieval key."""

    def _rebuild_raw_key_retriever(self) -> None:
        if self.memory_system is None:
            raise RuntimeError("A-MEM method is not prepared before rebuilding the raw key")
        memories = self._all_memories()
        retriever = self.memory_system.retriever
        raw_keys = [str(getattr(memory, "content", "") or "") for memory in memories]
        model = getattr(retriever, "model", None)
        if model is None or not hasattr(model, "encode"):
            raise RuntimeError("A-MEM retriever does not expose an embedding model")
        retriever.corpus = raw_keys
        retriever.embeddings = model.encode(raw_keys) if raw_keys else None
        retriever.document_ids = {text: index for index, text in enumerate(raw_keys)}
        self._last_prepare_stats.update(
            {
                "retrieval_key_mode": "raw_content",
                "retrieval_key_field": "note.content",
                "retrieval_key_n": len(raw_keys),
            }
        )

    def prepare_sample(self, sample) -> None:
        # Snapshot load restores the baseline post-evolution notes and vectors;
        # snapshot save preserves that same semantic snapshot. In either case,
        # only the in-memory reader index is replaced with raw content keys.
        super().prepare_sample(sample)
        self._rebuild_raw_key_retriever()

    def _retrieve_context(self, question: str):
        result = super()._retrieve_context(question)
        self._last_read_stats["retrieval_key_mode"] = "raw_content"
        self._last_read_stats["retrieval_key_field"] = "note.content"
        return result


class AMemRawKeyMethod(_AMemRawKeyMixin, AMemMemoryMethod):
    """I01 over conversation-memory A-MEM."""


class AMemRawKeyDocumentQAMethod(_AMemRawKeyMixin, AMemDocumentQAMethod):
    """I01 over document-QA A-MEM."""


class _AMemNoLinkReadMixin(_AMemSnapshotMixin):
    """Replace linked-neighbor reads with calibrated direct dense candidates."""

    def __init__(self, config, answer_llm) -> None:
        if config.expand_linked_neighbors:
            raise ValueError(
                "I02 No-Link-Read requires expand_linked_neighbors=false; "
                "otherwise it is not the declared read-only ablation."
            )
        if config.direct_candidate_limit is None:
            raise ValueError(
                "I02 requires an explicit, benchmark-calibrated direct_candidate_limit; "
                "do not use the theoretical link-cap maximum."
            )
        if config.direct_candidate_limit < config.top_k:
            raise ValueError("direct_candidate_limit must be at least top_k when provided")
        super().__init__(config, answer_llm)

    def _direct_candidate_limit(self) -> int:
        return int(self.config.direct_candidate_limit)

    def _retrieve_context(self, question: str):
        # Keep the baseline class completely unchanged. Its reader has one
        # top_k setting, so use a short-lived config copy only while delegating
        # to the inherited retrieval implementation.
        baseline_config = self.config
        self.config = replace(baseline_config, top_k=self._direct_candidate_limit())
        try:
            result = super()._retrieve_context(question)
        finally:
            self.config = baseline_config
        root_memories, context_memories, docs, context, source_id_groups, search_ms = result
        self._last_read_stats = {
            "read_mode": "direct_dense_fill_no_link",
            "root_top_k": self.config.top_k,
            "direct_candidate_limit": self._direct_candidate_limit(),
            "n_direct_candidates": len(root_memories),
            "direct_note_ids": [str(memory.id) for memory in root_memories],
            "direct_source_id_groups": self._source_groups(root_memories),
            "n_link_expanded": 0,
        }
        return root_memories, context_memories, docs, context, source_id_groups, search_ms

    def answer(self, query):
        answer, trace = super().answer(query)
        trace.extra.update(getattr(self, "_last_read_stats", {}))
        return answer, trace


class AMemSnapshotMethod(_AMemSnapshotMixin, AMemMemoryMethod):
    """Baseline A-MEM reader with optional post-evolution snapshot reuse."""


class AMemSnapshotDocumentQAMethod(_AMemSnapshotMixin, AMemDocumentQAMethod):
    """Baseline A-MEM document-QA reader with optional snapshot reuse."""


class AMemNoLinkReadMethod(_AMemNoLinkReadMixin, AMemMemoryMethod):
    """I02 over the conversation-memory A-MEM adapter."""


class AMemNoLinkReadDocumentQAMethod(_AMemNoLinkReadMixin, AMemDocumentQAMethod):
    """I02 over the document-QA A-MEM adapter."""
