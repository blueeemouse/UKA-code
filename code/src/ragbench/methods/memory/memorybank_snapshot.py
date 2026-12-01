"""Reusable, process-safe prepare-stage snapshots for MemoryBank variants."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ...core.types import Sample


class MemoryBankSnapshotMixin:
    """Persist post-ingestion MemoryBank state without persisting an LLM client.

    Snapshots support an explicit two-phase workflow: ``save`` builds an
    artifact, while ``load`` reuses one and never invokes ingestion.
    """

    _SNAPSHOT_VERSION = 1

    @staticmethod
    def _snapshot_input_fingerprint(sample: Sample) -> str:
        payload = {
            "sample_id": sample.sample_id or sample.qid,
            "context_docs": [
                {"doc_id": doc.doc_id, "title": doc.title, "text": doc.text, "metadata": doc.metadata}
                for doc in sample.context_docs
            ],
            "conversation_turns": sample.conversation_turns,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _snapshot_recipe(self) -> dict[str, Any]:
        """Only ingestion-affecting fields; selection knobs intentionally excluded."""
        config = self.config
        return {
            "artifact_kind": self._snapshot_kind(),
            "embedding_model": config.memory_embedding_model,
            "embedding_dim": config.memory_embedding_dim,
            "memory_llm_model": config.memory_llm_model,
            "memory_llm_temperature": config.memory_llm_temperature,
            "summary_prompt_template": config.summary_prompt_template,
            "personality_prompt_template": getattr(config, "personality_prompt_template", None),
            "summary_max_tokens": getattr(config, "summary_max_tokens", 400),
            "ingest_document_token_budget": getattr(config, "ingest_document_token_budget", None),
        }

    def _snapshot_kind(self) -> str:
        return "document_qa" if hasattr(self, "_memory_doc_types") else "conversation"

    def _snapshot_paths(self, sample: Sample) -> tuple[Path, Path]:
        root_value = getattr(self.config, "memory_snapshot_dir", None)
        if not root_value:
            raise ValueError("memory_snapshot_dir is required when memory_snapshot_mode is save or load")
        sample_id = str(sample.sample_id or sample.qid)
        safe_id = "".join(char if char.isalnum() or char in "-_" else "-" for char in sample_id)[:100]
        stem = f"{safe_id}__{self._snapshot_input_fingerprint(sample)[:16]}"
        root = Path(root_value)
        return root / f"{stem}.json", root / f"{stem}.npz"

    def _save_memorybank_snapshot(self, sample: Sample) -> None:
        metadata_path, vectors_path = self._snapshot_paths(sample)
        if self._doc_embeddings is None:
            raise RuntimeError("Cannot snapshot MemoryBank without document embeddings")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self._SNAPSHOT_VERSION,
            "sample_id": sample.sample_id or sample.qid,
            "input_fingerprint": self._snapshot_input_fingerprint(sample),
            "recipe": self._snapshot_recipe(),
            "vectors_file": vectors_path.name,
            "memory_docs": self._memory_docs,
            "memory_doc_source_ids": self._memory_doc_source_ids,
            "memory_doc_session_dates": [value.isoformat() if value else None for value in self._memory_doc_session_dates],
            "memory_doc_strengths": self._memory_doc_strengths,
            "latest_session_date": self._latest_session_date.isoformat() if self._latest_session_date else None,
            "memory_doc_types": getattr(self, "_memory_doc_types", None),
        }
        temporary_vectors = vectors_path.with_suffix(f".tmp-{os.getpid()}.npz")
        temporary_metadata = metadata_path.with_suffix(f".tmp-{os.getpid()}.json")
        np.savez_compressed(temporary_vectors, embeddings=np.asarray(self._doc_embeddings, dtype=np.float32))
        temporary_metadata.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary_vectors, vectors_path)
        os.replace(temporary_metadata, metadata_path)
        self._last_prepare_stats.update({
            "memory_snapshot_mode": "save",
            "memory_snapshot_path": str(metadata_path),
            "memory_snapshot_input_fingerprint": payload["input_fingerprint"],
        })

    def _load_memorybank_snapshot(self, sample: Sample) -> None:
        metadata_path, vectors_path = self._snapshot_paths(sample)
        if not metadata_path.is_file() or not vectors_path.is_file():
            raise FileNotFoundError(f"MemoryBank snapshot pair not found: {metadata_path}, {vectors_path}")
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if payload.get("format_version") != self._SNAPSHOT_VERSION:
            raise RuntimeError(f"Unsupported MemoryBank snapshot format: {metadata_path}")
        fingerprint = self._snapshot_input_fingerprint(sample)
        if payload.get("sample_id") != (sample.sample_id or sample.qid) or payload.get("input_fingerprint") != fingerprint:
            raise RuntimeError(f"MemoryBank snapshot does not match input sample: {metadata_path}")
        if payload.get("recipe") != self._snapshot_recipe():
            raise RuntimeError("MemoryBank snapshot recipe does not match the requested ingestion configuration")
        docs = [str(item) for item in payload.get("memory_docs") or []]
        source_ids = [[str(value) for value in values] for values in payload.get("memory_doc_source_ids") or []]
        vectors = np.load(vectors_path, allow_pickle=False)["embeddings"].astype(np.float32, copy=False)
        if vectors.ndim != 2 or len(docs) != len(source_ids) or len(vectors) != len(docs):
            raise RuntimeError(f"Invalid MemoryBank snapshot cardinality: {metadata_path}")
        dates = [dt.date.fromisoformat(value) if value else None for value in payload.get("memory_doc_session_dates") or []]
        if len(dates) != len(docs):
            raise RuntimeError(f"Invalid MemoryBank snapshot dates: {metadata_path}")
        self._current_sample_id = sample.sample_id or sample.qid
        self._memory_docs = docs
        self._memory_doc_source_ids = source_ids
        self._doc_embeddings = vectors
        self._memory_doc_session_dates = dates
        self._memory_doc_strengths = [float(value) for value in payload.get("memory_doc_strengths") or []]
        if len(self._memory_doc_strengths) != len(docs):
            self._memory_doc_strengths = [1.0] * len(docs)
        latest = payload.get("latest_session_date")
        self._latest_session_date = dt.date.fromisoformat(latest) if latest else None
        if hasattr(self, "_memory_doc_types"):
            types = payload.get("memory_doc_types") or []
            if len(types) != len(docs):
                raise RuntimeError(f"Invalid MemoryBank snapshot document types: {metadata_path}")
            self._memory_doc_types = [str(value) for value in types]
        self._session_analyses = []
        self._last_prepare_stats = {
            "prepare_latency_ms": 0.0,
            "n_memory_docs": len(docs),
            "summary_call_count": 0,
            "memory_snapshot_mode": "load",
            "memory_snapshot_path": str(metadata_path),
            "memory_snapshot_input_fingerprint": fingerprint,
        }

    def prepare_sample(self, sample: Sample) -> None:
        mode = getattr(self.config, "memory_snapshot_mode", "off")
        if mode == "off":
            super().prepare_sample(sample)
            return
        if mode not in {"save", "load"}:
            raise ValueError(f"Unsupported memory_snapshot_mode: {mode!r}")
        if mode == "load":
            self._load_memorybank_snapshot(sample)
            return
        if mode == "save":
            super().prepare_sample(sample)
            self._save_memorybank_snapshot(sample)
            return
