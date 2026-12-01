"""Mem0-G variant for per-question document QA."""

from __future__ import annotations

import time
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ...core.types import Answer, Document, Query, Sample, Trace
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS,
    DOCUMENT_QA_GRAPH_RELATION_INSTRUCTIONS,
    DOCUMENT_QA_SYSTEM_PROMPT,
    format_document_qa_context,
    render_ingest_document,
    truncate_rendered_document,
)
from .mem0_g import Mem0GConfig, Mem0GMemoryMethod
from .mem0_g_state import safe_graph_state_id


@dataclass
class Mem0GDocumentQAConfig(Mem0GConfig):
    """Mem0-G document-QA-only settings; old Mem0-G defaults stay untouched."""

    top_k: int = 5
    ingest_document_token_budget: int | None = None
    ingest_tokenizer_model: str | None = None
    ingest_custom_instructions: str = DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS
    graph_custom_prompt: str = DOCUMENT_QA_GRAPH_RELATION_INSTRUCTIONS
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str = DOCUMENT_QA_ANSWER_PROMPT


class Mem0GDocumentQAMethod(Mem0GMemoryMethod):
    """Store a question or shared corpus's documents in one Mem0-G namespace.

    This is intentionally independent from the two-speaker conversation adapter.
    Vector facts and graph relations remain two upstream retrieval channels: the
    former is bounded by ``top_k`` and the latter is retained as supplementary
    graph evidence, matching Mem0-G's native retrieval structure.
    """

    name = "mem0_g_docqa"

    def __init__(self, config: Mem0GDocumentQAConfig, answer_llm):
        if config.method_name == "mem0_g":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)
        self._document_user_id: str | None = None

    def _ingest_tokenizer(self):
        budget = self.config.ingest_document_token_budget
        if budget is None:
            return None
        model = self.config.ingest_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_document_qa_ingest_tokenizer"):
            from transformers import AutoTokenizer

            self._document_qa_ingest_tokenizer = AutoTokenizer.from_pretrained(model)
        return self._document_qa_ingest_tokenizer

    def _sample_runtime_config(
        self,
        sample_id: str,
        *,
        reset_on_init: bool = True,
    ) -> Mem0GDocumentQAConfig:
        """Use an isolated vector runtime while keeping Neo4j externally shared."""
        return replace(
            self.config,
            memory_dir=str(Path(self.config.memory_dir) / "samples" / safe_graph_state_id(sample_id)),
            reset_on_init=reset_on_init,
        )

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
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _vector_snapshot_dir(self, sample: Sample) -> Path:
        """Locate the baseline Mem0 DocQA snapshot for this exact corpus input."""
        root = Path(str(self.config.vector_state_dir)).expanduser()
        sample_id = str(sample.sample_id or sample.qid)
        fingerprint = self._input_fingerprint(sample)
        return root / f"{self._mem0_state_component(sample_id)}__{fingerprint[:16]}"

    def _create_memory_runtime(
        self,
        config: Mem0GDocumentQAConfig,
        *,
        enable_graph: bool = True,
    ):
        """Configure upstream hooks only for this new document-QA runtime."""
        from mem0 import Memory

        memory_dir = Path(config.memory_dir)
        memory_dir.mkdir(parents=True, exist_ok=True)
        faiss_dir = memory_dir / "faiss"
        faiss_dir.mkdir(parents=True, exist_ok=True)

        memory_config = {
            "vector_store": {
                "provider": "faiss",
                "config": {
                    "collection_name": self._vector_collection_name(config),
                    "path": str(faiss_dir),
                    "embedding_model_dims": config.memory_embedding_dim,
                },
            },
            "llm": {"provider": config.memory_llm_provider, "config": self._llm_config(config)},
            "embedder": {"provider": "huggingface", "config": self._embedding_config(config)},
            "history_db_path": str(memory_dir / "history.db"),
            # Mem0-G's normal add(prompt=...) path does not consume prompt.
            # This is its documented runtime-level fact-extraction hook.
            "custom_instructions": config.ingest_custom_instructions,
        }
        if enable_graph and config.enable_graph:
            if config.graph_provider == "neo4j":
                graph_config: dict[str, Any] = {
                    "url": config.neo4j_url,
                    "username": config.neo4j_user,
                    "password": config.neo4j_password,
                }
                if config.neo4j_database:
                    graph_config["database"] = config.neo4j_database
                graph_store = {
                    "provider": "neo4j",
                    "config": graph_config,
                    "custom_prompt": config.graph_custom_prompt,
                    "llm": {
                        "provider": config.memory_llm_provider,
                        "config": self._graph_llm_config(config),
                    },
                }
            else:
                graph_store = {
                    "provider": "kuzu",
                    "config": {"db": config.graph_db_path},
                    "custom_prompt": config.graph_custom_prompt,
                    "llm": {
                        "provider": config.memory_llm_provider,
                        "config": self._graph_llm_config(config),
                    },
                }
            memory_config["graph_store"] = graph_store
        memory = Memory.from_config(memory_config)
        if config.reset_on_init and hasattr(memory, "reset"):
            memory.reset()
        self._install_mem0_usage_trackers(memory)
        self._install_graph_search_timer(memory)
        return memory

    def prepare_sample(self, sample: Sample) -> None:
        self._close_memory_runtime()
        sample_id = sample.sample_id or sample.qid
        vector_snapshot_dir: Path | None = None
        vector_loaded = self.config.vector_state_mode in {"load", "load_native"}
        if self.config.vector_state_mode == "load":
            vector_snapshot_dir = self._vector_snapshot_dir(sample)
            self._validate_vector_state(vector_snapshot_dir)
            self._load_vector_source_map(vector_snapshot_dir)
        if self.config.graph_state_mode == "load":
            self._ensure_graph_runtime()
            runtime_config = self._sample_runtime_config(sample_id, reset_on_init=not vector_loaded)
            if vector_snapshot_dir is not None:
                runtime_config = replace(
                    runtime_config,
                    memory_dir=str(self._materialize_vector_state(vector_snapshot_dir, cache_key=sample_id)),
                    reset_on_init=False,
                )
            self.memory = self._create_memory_runtime(
                runtime_config,
                enable_graph=False,
            )
            if self.config.vector_state_mode == "load_native":
                vector_snapshot_dir = Path(self._load_native_vector_state(self.memory, sample_id))
        elif self.config.graph_state_mode == "build":
            self.memory = self._create_memory_runtime(
                self._sample_runtime_config(sample_id, reset_on_init=False),
                enable_graph=True,
            )
        else:
            # Preserve the original combined vector+graph runtime for legacy
            # experiments and downstream subclasses using this call shape.
            self.memory = self._create_memory_runtime(self.config)
        self._current_sample_id = sample_id
        self._document_user_id = f"{sample_id}::documents"

        if vector_loaded:
            self._last_prepare_stats = {
                "prepare_latency_ms": 0.0,
                "memory_add_call_count": 0,
                "memory_add_batch_count": 0,
                "input_mode": "document_qa",
                "memory_state_mode": "load",
                "memory_state_dir": str(vector_snapshot_dir),
                "memory_snapshot_loaded": True,
                "vector_reused": True,
                "graph_reused": self.config.graph_state_mode == "load",
                "graph_ingest_skipped": self.config.graph_state_mode == "load",
                "vector_runtime_mode": "loaded_native_mem0_g" if self.config.vector_state_mode == "load_native" else "loaded_mem0_snapshot",
                **self._prepare_usage_metadata(),
            }
            return

        t0 = time.perf_counter()
        tokenizer = self._ingest_tokenizer()
        add_call_count = 0
        batch_count = 0
        failed_batch_count = 0
        failed_batch_error_types: set[str] = set()
        graph_entities_added = 0
        graph_prepare_stats: dict[str, int] = defaultdict(int)
        truncations: list[dict[str, object]] = []

        for source_rank, document in enumerate(sample.context_docs):
            if not document.text.strip():
                continue
            batch_count += 1
            prepared, truncation = truncate_rendered_document(
                document,
                tokenizer=tokenizer,
                token_budget=self.config.ingest_document_token_budget,
            )
            try:
                result = self.memory.add(
                    messages=[{"role": "user", "content": render_ingest_document(prepared)}],
                    user_id=self._document_user_id,
                    metadata={
                        "sample_id": sample_id,
                        "source_id": document.doc_id,
                        "title": document.title or "",
                        "source_rank": source_rank,
                        "input_mode": "document_qa",
                    },
                    infer=self.config.infer,
                )
            except Exception as error:
                # An upstream vector failure must only discard this one source,
                # never all later documents from the question-local corpus.
                failed_batch_count += 1
                failed_batch_error_types.add(type(error).__name__)
                continue

            if truncation is not None:
                truncations.append(truncation)
            for add_result in self._normalize_add_results(result):
                memory_id = str(add_result.get("id") or "").strip()
                if memory_id:
                    self._source_map[memory_id] = [document.doc_id]
            add_call_count += 1
            graph_entities_added += self._extract_add_relations(result)
            for key, value in self._extract_graph_prepare_stats(result).items():
                graph_prepare_stats[key] += value

        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "memory_add_call_count": add_call_count,
            "memory_add_batch_count": batch_count,
            "memory_add_failed_batches": failed_batch_count,
            "memory_add_failed_batch_error_types": sorted(failed_batch_error_types),
            "graph_entities_added": graph_entities_added,
            "input_mode": "document_qa",
            "ingest_prompt_policy": "document_qa_factual_source_v1",
            "graph_prompt_policy": "document_qa_graph_relation_v1",
            "ingest_document_token_budget": self.config.ingest_document_token_budget,
            "ingest_truncated_document_count": len(truncations),
            "ingest_truncations": truncations,
            "graph_reused": self.config.graph_state_mode == "load",
            "graph_ingest_skipped": self.config.graph_state_mode == "load",
            "vector_runtime_mode": "vector_only" if self.config.graph_state_mode == "load" else "full",
            **self._prepare_usage_metadata(),
            **dict(graph_prepare_stats),
        }

    def _memory_to_doc(self, item: dict[str, Any], user_id: str, index: int) -> Document:
        document = super()._memory_to_doc(item, user_id, index)
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        return Document(
            doc_id=document.doc_id,
            text=document.text,
            score=document.score,
            title=str(metadata.get("title") or metadata.get("source_id") or document.title or document.doc_id),
            metadata=metadata,
        )

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.memory is None or self._document_user_id is None:
            raise RuntimeError("Mem0-G document-QA method is not prepared.")

        t0 = time.perf_counter()
        self._reset_graph_search_timer()
        search_t0 = time.perf_counter()
        payload = self.memory.search(
            query=query.question,
            user_id=self._document_user_id,
            top_k=self.config.top_k,
        )
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        results = self._extract_results(payload)
        graph_search_ms = self._graph_search_latency_ms
        if self.config.graph_state_mode == "load":
            graph_payload = self.graph_memory.graph.search(
                query.question,
                {"user_id": self._document_user_id},
                self.config.top_k,
            )
            graph_search_ms = self._graph_search_latency_ms
            relations = self._extract_graph_relations(graph_payload)
        else:
            relations = self._extract_graph_relations(payload)
        docs = [self._memory_to_doc(item, self._document_user_id, index) for index, item in enumerate(results)]

        context = format_document_qa_context(docs) or "No retrieved documents."
        relation_context = self._format_graph_relations(relations)
        if relation_context:
            context = f"{context}\n\nSupplementary graph relations:\n{relation_context}"
        prompt = self.config.prompt_template.format(context=context, question=query.question)

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        query_usage = self._query_usage_metadata()
        query_prompt_tokens = int(query_usage["query_llm_prompt_tokens"] or 0)
        query_completion_tokens = int(query_usage["query_llm_completion_tokens"] or 0)
        return Answer(text=self._response_text(response.text)), Trace(
            retrieved_docs=docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens + query_prompt_tokens,
                "completion_tokens": response.completion_tokens + query_completion_tokens,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra={
                "input_mode": "document_qa",
                "document_user_id": self._document_user_id,
                "memory_search_latency_ms": search_ms,
                "graph_search_latency_ms": graph_search_ms,
                "llm_latency_ms": llm_ms,
                "n_vector_memories": len(results),
                "n_graph_relations": len(relations),
                "graph_reused": self.config.graph_state_mode == "load",
                "graph_ingest_skipped": self.config.graph_state_mode == "load",
                "graph_relations": relations,
                **query_usage,
                **self._last_prepare_stats,
            },
        )
