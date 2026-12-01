"""Mem0 variant for per-question document QA."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ...core.types import Answer, Document, Query, Sample, Trace
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS,
    DOCUMENT_QA_SYSTEM_PROMPT,
    format_document_qa_context,
    render_ingest_document,
    truncate_rendered_document,
)
from ._mem0_usage import format_mem0_ingest_stats
from .mem0 import Mem0Config, Mem0MemoryMethod


@dataclass
class Mem0DocumentQAConfig(Mem0Config):
    """Mem0 document-QA-only ingestion guard; disabled by default."""

    top_k: int = 5
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None
    ingest_custom_instructions: str = DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT


class Mem0DocumentQAMethod(Mem0MemoryMethod):
    """Ingest each source document directly through Mem0's text API.

    This mirrors the per-question isolation pattern used by the public
    Ori-Mnemos HotpotQA Mem0 benchmark, while preserving the framework trace
    format and local-vLLM configuration.
    """

    name = "mem0_docqa"

    def __init__(self, config: Mem0DocumentQAConfig, answer_llm):
        if config.method_name == "mem0":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)
        self._document_user_id: str | None = None

    def _ingest_tokenizer(self):
        budget = getattr(self.config, "ingest_document_token_budget", None)
        if budget is None:
            return None
        model = getattr(self.config, "ingest_tokenizer_model", None) or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def _sample_runtime_config(self, sample_id: str) -> Mem0Config:
        return replace(self.config, memory_dir=str(Path(self.config.memory_dir) / sample_id), reset_on_init=True)

    @staticmethod
    def _input_fingerprint(sample: Sample) -> str:
        payload = {
            "sample_id": sample.sample_id or sample.qid,
            "context_docs": [
                {
                    "doc_id": document.doc_id,
                    "title": document.title,
                    "text": document.text,
                    "metadata": document.metadata,
                }
                for document in sample.context_docs
            ],
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _docqa_snapshot_dir(self, sample: Sample, fingerprint: str) -> Path:
        state_root = getattr(self.config, "state_dir", None)
        root = Path(state_root).expanduser() if state_root else Path(self.config.memory_dir) / "snapshots"
        sample_id = str(sample.sample_id or sample.qid)
        safe_id = self._safe_state_component(sample_id)[:100]
        return root / f"{safe_id}__{fingerprint[:16]}"

    def _docqa_snapshot_ready(self, state_dir: Path, sample: Sample, fingerprint: str) -> bool:
        sample_id = str(sample.sample_id or sample.qid)
        if not self._snapshot_ready(state_dir, sample_id):
            return False
        try:
            manifest = json.loads(self._snapshot_manifest_path(state_dir).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return manifest.get("input_fingerprint") == fingerprint

    def _save_docqa_snapshot(self, state_dir: Path, sample: Sample, fingerprint: str) -> None:
        sample_id = str(sample.sample_id or sample.qid)
        self._save_snapshot(state_dir, sample_id)
        manifest_path = self._snapshot_manifest_path(state_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                "input_fingerprint": fingerprint,
                "input_mode": "document_qa",
                "ingest_prompt_policy": "document_qa_factual_source_v1",
                "memory_llm_model": self.config.memory_llm_model,
            }
        )
        temporary_path = manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary_path, manifest_path)

    def prepare_sample(self, sample: Sample) -> None:
        state_mode = self._state_mode()
        sample_id = str(sample.sample_id or sample.qid)
        if state_mode == "online":
            # Preserve the established per-question runtime lifecycle by default.
            state_dir = None
            fingerprint = None
            loaded_snapshot = False
        else:
            fingerprint = self._input_fingerprint(sample)
            state_dir = self._docqa_snapshot_dir(sample, fingerprint)
            snapshot_ready = self._docqa_snapshot_ready(state_dir, sample, fingerprint)
            if state_mode == "load" and not snapshot_ready:
                raise FileNotFoundError(
                    f"No complete Mem0 DocQA snapshot for sample {sample_id!r} at {state_dir}"
                )
            loaded_snapshot = state_mode in {"load", "build_or_load"} and snapshot_ready

        self._current_sample_id = sample_id
        self._document_user_id = f"{sample_id}::documents"
        self._close_memory_runtime()
        if state_mode == "online":
            self.memory = self._create_memory_runtime(self._sample_runtime_config(sample_id))
        else:
            runtime_config = replace(
                self.config,
                memory_dir=str(state_dir),
                reset_on_init=not loaded_snapshot,
            )
            self.memory = self._create_memory_runtime(runtime_config)

        if loaded_snapshot:
            self._load_snapshot_source_map(state_dir, sample_id)
            self._preserve_memory_on_close = True
            self._last_prepare_stats = {
                "prepare_latency_ms": 0.0,
                "memory_add_call_count": 0,
                "memory_add_batch_count": 0,
                "input_mode": "document_qa",
                "memory_state_mode": "load",
                "memory_state_dir": str(state_dir),
                "memory_snapshot_loaded": True,
                "memory_snapshot_path": str(state_dir),
                "memory_snapshot_input_fingerprint": fingerprint,
                "ingest_prompt_policy": "document_qa_factual_source_v1",
                **format_mem0_ingest_stats(self._memory_llm_usage()),
            }
            return

        t0 = time.perf_counter()
        add_count = 0
        truncations = []
        tokenizer = self._ingest_tokenizer()
        for source_rank, document in enumerate(sample.context_docs):
            if not document.text.strip():
                continue
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=getattr(self.config, "ingest_document_token_budget", None),
            )
            result = self.memory.add(
                render_ingest_document(prepared),
                user_id=self._document_user_id,
                metadata={
                    "sample_id": sample_id,
                    "source_id": document.doc_id,
                    "title": document.title or "",
                    "source_rank": source_rank,
                    "input_mode": "document_qa",
                },
                infer=self.config.infer,
                prompt=self.config.ingest_custom_instructions,
            )
            if truncation is not None:
                truncations.append(truncation)
            for item in self._normalize_add_results(result):
                memory_id = str(item.get("id") or "")
                if memory_id:
                    self._source_map[memory_id] = [document.doc_id]
            add_count += 1

        prepare_ms = (time.perf_counter() - t0) * 1000.0
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "memory_add_call_count": add_count,
            "memory_add_batch_count": add_count,
            "input_mode": "document_qa",
            "ingest_document_token_budget": getattr(self.config, "ingest_document_token_budget", None),
            "ingest_prompt_policy": "document_qa_factual_source_v1",
            "ingest_truncated_document_count": len(truncations),
            "ingest_truncations": truncations,
            **format_mem0_ingest_stats(self._memory_llm_usage()),
        }
        if state_dir is not None:
            self._save_docqa_snapshot(state_dir, sample, fingerprint)
            self._preserve_memory_on_close = True
            self._last_prepare_stats.update(
                {
                    "memory_state_mode": state_mode,
                    "memory_state_dir": str(state_dir),
                    "memory_snapshot_loaded": False,
                    "memory_snapshot_path": str(state_dir),
                    "memory_snapshot_input_fingerprint": fingerprint,
                }
            )

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.memory is None or self._document_user_id is None:
            raise RuntimeError("Mem0 document-QA method is not prepared.")

        t0 = time.perf_counter()
        search_t0 = time.perf_counter()
        payload = self.memory.search(
            query=query.question,
            filters={"user_id": self._document_user_id},
            top_k=self.config.top_k,
        )
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        results = self._extract_results(payload)
        docs = [self._memory_to_doc(item, self._document_user_id, index) for index, item in enumerate(results)]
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
                "llm_latency_ms": llm_ms,
                "n_retrieved": len(results),
                "document_user_id": self._document_user_id,
                **self._last_prepare_stats,
            },
        )
