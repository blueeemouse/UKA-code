from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_ANSWER_PROMPT = """Based on the context: {memories}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.
Question: {question}
Short answer:"""


@dataclass
class AMemConfig:
    memory_dir: str
    source_path: str = "third_party/a-mem"
    method_name: str = "amem"
    top_k: int = 10
    retriever_type: str = "dense"
    memory_llm_backend: str = "openai"
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_llm_extra_body: dict[str, Any] | None = None
    memory_llm_temperature: float = 0.7
    memory_llm_max_tokens: int = 2000
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    # Optional reader-side fitting.  Keep disabled for historical A-MEM runs;
    # paired ablations may opt in with a shared tokenizer-aware input budget.
    answer_input_budget_tokens: int | None = None
    answer_tokenizer_model: str | None = None
    reset_on_init: bool = True
    expand_linked_neighbors: bool = True
    max_linked_neighbors: int = 10
    suppress_amem_stdout: bool = True
    # Optional post-evolution state reuse.  ``off`` is the baseline default,
    # preserving the normal A-MEM prepare path for all existing experiments.
    memory_snapshot_mode: Literal["off", "save", "load"] = "off"
    memory_snapshot_dir: str | None = None


def fit_amem_answer_prompt(
    documents: list[Document],
    *,
    question: str,
    prompt_template: str,
    tokenizer: object | None,
    input_budget_tokens: int | None,
) -> tuple[str, list[Document], dict[str, object]]:
    """Fit A-MEM reader evidence to an optional chat-request input budget.

    Retrieval remains unchanged: ``documents`` is always the full ranked
    result.  When enabled, only the answer-facing evidence is limited, in rank
    order, with at most one partially used final note.
    """

    def build_prompt(sent_documents: list[Document]) -> tuple[str, str]:
        context = "\n\n".join(
            f"[{index + 1}]\n{document.text}" for index, document in enumerate(sent_documents)
        ) or "No retrieved memories found."
        return prompt_template.format(memories=context, question=question), context

    def chat_token_count(user_prompt: str) -> int:
        if tokenizer is None:
            raise RuntimeError("An answer tokenizer is required when answer input budgeting is enabled.")
        encoded = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            [{"role": "user", "content": user_prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        token_ids = encoded.get("input_ids") if hasattr(encoded, "get") else encoded
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        return len(token_ids)

    def context_token_count(context: str) -> int:
        if tokenizer is None:
            return 0
        return len(tokenizer.encode(context, add_special_tokens=False))  # type: ignore[attr-defined]

    full_prompt, full_context = build_prompt(documents)
    before_request_tokens = chat_token_count(full_prompt) if input_budget_tokens is not None else None
    audit: dict[str, object] = {
        "answer_input_budget_tokens": input_budget_tokens,
        "answer_request_input_tokens_before_budget": before_request_tokens,
        "answer_request_input_tokens_sent": before_request_tokens,
        "answer_context_tokens_before_budget": context_token_count(full_context),
        "answer_context_tokens_sent": context_token_count(full_context),
        "answer_context_note_ranks_sent": list(range(1, len(documents) + 1)),
        "answer_context_note_ids_sent": [str(document.doc_id) for document in documents],
        "answer_context_partially_used_note": None,
        "answer_context_dropped_note_ranks": [],
    }
    if input_budget_tokens is None or before_request_tokens is None or before_request_tokens <= input_budget_tokens:
        return full_prompt, list(documents), audit
    if input_budget_tokens <= 0:
        raise ValueError("answer_input_budget_tokens must be positive or null")

    selected: list[Document] = []
    partial: dict[str, object] | None = None
    dropped_ranks: list[int] = []
    for rank, document in enumerate(documents, 1):
        candidate_prompt, _ = build_prompt([*selected, document])
        if chat_token_count(candidate_prompt) <= input_budget_tokens:
            selected.append(document)
            continue

        source_tokens = tokenizer.encode(document.text, add_special_tokens=False)  # type: ignore[attr-defined]
        low, high = 0, len(source_tokens)
        best_count = 0
        best_document: Document | None = None
        while low <= high:
            middle = (low + high) // 2
            prefix = tokenizer.decode(  # type: ignore[attr-defined]
                source_tokens[:middle],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            candidate_document = replace(document, text=prefix)
            candidate_prompt, _ = build_prompt([*selected, candidate_document])
            if chat_token_count(candidate_prompt) <= input_budget_tokens:
                best_count = middle
                best_document = candidate_document
                low = middle + 1
            else:
                high = middle - 1

        if best_document is not None and best_count > 0:
            selected.append(best_document)
            partial = {
                "rank": rank,
                "note_id": str(document.doc_id),
                "original_tokens": len(source_tokens),
                "used_tokens": best_count,
            }
            dropped_start = rank + 1
        else:
            dropped_start = rank
        dropped_ranks = list(range(dropped_start, len(documents) + 1))
        break

    sent_prompt, sent_context = build_prompt(selected)
    audit.update(
        {
            "answer_request_input_tokens_sent": chat_token_count(sent_prompt),
            "answer_context_tokens_sent": context_token_count(sent_context),
            "answer_context_note_ranks_sent": list(range(1, len(selected) + 1)),
            "answer_context_note_ids_sent": [str(document.doc_id) for document in selected],
            "answer_context_partially_used_note": partial,
            "answer_context_dropped_note_ranks": dropped_ranks,
        }
    )
    return sent_prompt, selected, audit


class _OpenAICompatibleJSONController:
    """Small adapter matching A-MEM's LLM controller interface for local vLLM."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        extra_body: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
    ):
        import httpx
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.extra_body = extra_body or {}
        self.max_tokens = max_tokens
        # A-MEM runs against a local OpenAI-compatible vLLM endpoint.  Do not
        # inherit environment proxy settings for that loopback connection; a
        # proxy route can make the upstream JSON-analysis call hang or fail
        # before A-MEM's own error handler reports the underlying exception.
        self.client = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=base_url.rstrip("/"),
            http_client=httpx.Client(timeout=120.0, trust_env=False),
        )
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0
        self.usage_call_count = 0
        self.latency_ms = 0.0

    def get_completion(
        self,
        prompt: str,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> str:
        started = time.perf_counter()
        self.call_count += 1
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature if self.temperature is not None else temperature,
            "max_tokens": self.max_tokens,
        }
        if self.extra_body:
            request_kwargs["extra_body"] = self.extra_body
        if response_format:
            request_kwargs["response_format"] = response_format
        try:
            try:
                response = self.client.chat.completions.create(**request_kwargs)
            except Exception:
                if response_format:
                    request_kwargs.pop("response_format", None)
                    response = self.client.chat.completions.create(**request_kwargs)
                else:
                    raise
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.usage_call_count += 1
                self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            return response.choices[0].message.content or "{}"
        finally:
            self.latency_ms += (time.perf_counter() - started) * 1000.0


class AMemMemoryMethod(RAGMethod):
    name = "amem"
    requires_corpus_index = False

    def __init__(self, config: AMemConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self.memory_system = None
        self._memory_layer_module = None
        self._current_sample_id: str | None = None
        self._note_source_map: dict[str, list[str]] = {}
        self._last_prepare_stats: dict[str, Any] = {}

    def _import_memory_layer(self):
        if self._memory_layer_module is not None:
            return self._memory_layer_module

        source_path = Path(self.config.source_path)
        if not source_path.is_absolute():
            cwd_candidate = Path.cwd() / source_path
            repo_candidate = Path(__file__).resolve().parents[4] / source_path
            source_path = cwd_candidate if cwd_candidate.exists() else repo_candidate
        if not source_path.exists():
            raise FileNotFoundError(f"A-MEM source_path does not exist: {source_path}")
        source_path_str = str(source_path.resolve())
        if source_path_str not in sys.path:
            sys.path.insert(0, source_path_str)

        import memory_layer  # type: ignore[import-not-found]

        # The vendored A-MEM revision uses ``re`` in ``MemoryNote`` but does
        # not import it.  Inject the standard-library module at the adapter
        # boundary so we preserve the third-party checkout while avoiding its
        # misleading fallback ``UnboundLocalError`` during prepare.
        if not hasattr(memory_layer, "re"):
            memory_layer.re = re

        self._memory_layer_module = memory_layer
        return memory_layer

    def _create_memory_system(self):
        if self.config.retriever_type != "dense":
            raise ValueError("A-MEM first implementation supports only retriever_type='dense'.")

        memory_layer = self._import_memory_layer()
        memory_system = memory_layer.AgenticMemorySystem(
            model_name=self.config.memory_embedding_model,
            llm_backend=self.config.memory_llm_backend,
            llm_model=self.config.memory_llm_model,
            api_key=self.config.memory_llm_api_key,
            api_base=self.config.memory_llm_base_url,
        )
        if self.config.memory_llm_backend == "openai" and self.config.memory_llm_base_url:
            memory_system.llm_controller.llm = _OpenAICompatibleJSONController(
                model=self.config.memory_llm_model,
                api_key=self.config.memory_llm_api_key,
                base_url=self.config.memory_llm_base_url,
                extra_body=self.config.memory_llm_extra_body,
                temperature=self.config.memory_llm_temperature,
                max_tokens=self.config.memory_llm_max_tokens,
            )
        return memory_system

    def _source_ids_for_turn(self, sample: Sample, turn: dict[str, Any], turn_index: int) -> list[str]:
        dataset = str(sample.metadata.get("dataset") or "")
        session_id = str(turn.get("session_id") or "session")
        turn_id = str(turn.get("turn_id") or f"{session_id}:{turn_index}")
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}

        source_ids = []
        for key in ("source_ids", "supporting_doc_ids", "evidence"):
            value = metadata.get(key) or turn.get(key)
            if isinstance(value, list):
                source_ids.extend(str(item) for item in value)
            elif value:
                source_ids.append(str(value))

        if dataset == "longmemeval":
            # LongMemEval recall is session-level; answer_session_ids are the gold labels.
            source_ids.append(session_id)
        elif dataset == "locomo":
            source_ids.append(turn_id)
        else:
            source_ids.append(turn_id)

        deduped = []
        seen = set()
        for source_id in source_ids:
            if source_id not in seen:
                deduped.append(source_id)
                seen.add(source_id)
        return deduped

    def _format_turn(self, turn: dict[str, Any]) -> str:
        speaker = str(turn.get("speaker") or turn.get("role") or "Unknown")
        content = str(turn.get("content") or "").strip()
        return f"{speaker}: {content}"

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
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _snapshot_paths(self, sample: Sample) -> tuple[Path, Path]:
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

    def _save_memory_snapshot(self, sample: Sample) -> None:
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

    def _load_memory_snapshot(self, sample: Sample) -> None:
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

    def prepare_sample(self, sample: Sample) -> None:
        mode = self.config.memory_snapshot_mode
        if mode == "load":
            self._load_memory_snapshot(sample)
            return
        if mode not in {"off", "save"}:
            raise ValueError(f"Unsupported memory_snapshot_mode: {mode!r}")
        self._prepare_sample_without_snapshot(sample)
        if mode == "save":
            self._save_memory_snapshot(sample)

    def _prepare_sample_without_snapshot(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        self.memory_system = self._create_memory_system()
        self._note_source_map = {}
        self._current_sample_id = sample.sample_id or sample.qid

        add_count = 0
        from tqdm import tqdm

        turns = list(enumerate(sample.conversation_turns))
        for turn_index, turn in tqdm(
            turns,
            desc=f"Ingest {self._current_sample_id}",
            unit="turn",
            leave=False,
        ):
            content = str(turn.get("content") or "").strip()
            if not content:
                continue
            source_ids = self._source_ids_for_turn(sample, turn, turn_index)
            memory_text = self._format_turn(turn)
            output_buffer = StringIO()
            stdout_context = redirect_stdout(output_buffer) if self.config.suppress_amem_stdout else nullcontext()
            stderr_context = redirect_stderr(output_buffer) if self.config.suppress_amem_stdout else nullcontext()
            with stdout_context, stderr_context:
                note_id = self.memory_system.add_note(
                    memory_text,
                    time=str(turn.get("timestamp") or ""),
                )
            self._note_source_map[str(note_id)] = source_ids
            add_count += 1

        prepare_ms = (time.perf_counter() - t0) * 1000.0
        memory_llm = getattr(getattr(self.memory_system, "llm_controller", None), "llm", None)
        memory_prompt_tokens = int(getattr(memory_llm, "prompt_tokens", 0) or 0)
        memory_completion_tokens = int(getattr(memory_llm, "completion_tokens", 0) or 0)
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "memory_add_count": add_count,
            "n_memories": self._memory_count(),
            "prepare_token_usage_available": True,
            "memory_llm_prompt_tokens": memory_prompt_tokens,
            "memory_llm_completion_tokens": memory_completion_tokens,
            "memory_llm_total_tokens": memory_prompt_tokens + memory_completion_tokens,
        }

    def _memory_count(self) -> int:
        memories = getattr(self.memory_system, "memories", None)
        return len(memories) if isinstance(memories, dict) else 0

    def _all_memories(self) -> list[Any]:
        memories = getattr(self.memory_system, "memories", None)
        if isinstance(memories, dict):
            return list(memories.values())
        return []

    def _memory_by_id(self) -> dict[str, Any]:
        memories = getattr(self.memory_system, "memories", None)
        if not isinstance(memories, dict):
            return {}
        return {str(key): value for key, value in memories.items()}

    def _format_memory_note(self, memory: Any) -> str:
        return (
            "talk start time:" + str(getattr(memory, "timestamp", "") or "")
            + "memory content: " + str(getattr(memory, "content", "") or "").strip()
            + "memory context: " + str(getattr(memory, "context", "") or "").strip()
            + "memory keywords: " + str(getattr(memory, "keywords", None) or [])
            + "memory tags: " + str(getattr(memory, "tags", None) or [])
        )

    def _answer_tokenizer(self):
        if self.config.answer_input_budget_tokens is None:
            return None
        model = self.config.answer_tokenizer_model or self.config.memory_llm_model
        if not hasattr(self, "_amem_answer_tokenizer"):
            from transformers import AutoTokenizer

            self._amem_answer_tokenizer = AutoTokenizer.from_pretrained(
                model, local_files_only=True
            )
        return self._amem_answer_tokenizer

    def _source_ids_for_memory(self, memory: Any) -> list[str]:
        note_id = str(getattr(memory, "id", "") or "")
        if note_id and note_id in self._note_source_map:
            return list(self._note_source_map[note_id])
        return []

    def _retrieve_context(self, question: str) -> tuple[list[Any], list[Any], list[Document], str, list[list[str]], float]:
        if self.memory_system is None:
            raise RuntimeError("A-MEM method is not prepared. Call prepare_sample first.")

        search_t0 = time.perf_counter()
        all_memories = self._all_memories()
        memories_by_id = self._memory_by_id()
        if not all_memories:
            return [], [], [], "", [], (time.perf_counter() - search_t0) * 1000.0

        indices = self.memory_system.retriever.search(question, self.config.top_k)
        root_memories = []
        context_memories = []
        seen_note_ids = set()

        def add_memory(memory: Any) -> None:
            note_id = str(getattr(memory, "id", id(memory)))
            if note_id in seen_note_ids:
                return
            context_memories.append(memory)
            seen_note_ids.add(note_id)

        for index in indices:
            if index < 0 or index >= len(all_memories):
                continue
            root_memory = all_memories[index]
            root_memories.append(root_memory)
            add_memory(root_memory)

            if not self.config.expand_linked_neighbors:
                continue

            linked_count = 0
            for neighbor in getattr(root_memory, "links", None) or []:
                if linked_count >= self.config.max_linked_neighbors:
                    break
                neighbor_memory = None
                if isinstance(neighbor, int):
                    if 0 <= neighbor < len(all_memories):
                        neighbor_memory = all_memories[neighbor]
                else:
                    neighbor_memory = memories_by_id.get(str(neighbor))
                if neighbor_memory is not None:
                    add_memory(neighbor_memory)
                    linked_count += 1

        docs = []
        source_id_groups = []
        for index, memory in enumerate(context_memories):
            source_ids = self._source_ids_for_memory(memory)
            if source_ids:
                source_id_groups.append(source_ids)
            note_id = str(getattr(memory, "id", f"amem:{index}"))
            docs.append(
                Document(
                    doc_id=note_id,
                    text=self._format_memory_note(memory),
                    title="amem_memory_note",
                    score=None,
                    metadata={
                        "source": "amem",
                        "sample_id": self._current_sample_id,
                        "source_ids": source_ids,
                        "is_root_retrieval": memory in root_memories,
                        "links": list(getattr(memory, "links", None) or []),
                    },
                )
            )

        context = "\n\n".join(f"[{index + 1}]\n{doc.text}" for index, doc in enumerate(docs))
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        return root_memories, context_memories, docs, context, source_id_groups, search_ms

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        root_memories, context_memories, docs, context, source_id_groups, search_ms = self._retrieve_context(
            query.question
        )
        prompt, sent_docs, answer_budget_audit = fit_amem_answer_prompt(
            docs,
            question=query.question,
            prompt_template=self.config.prompt_template,
            tokenizer=self._answer_tokenizer(),
            input_budget_tokens=self.config.answer_input_budget_tokens,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=docs,
            reasoning_steps=[
                f"A-MEM dense root search returned {len(root_memories)} notes",
                f"A-MEM context contains {len(context_memories)} notes",
                f"A-MEM answer sends {len(sent_docs)} context notes",
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "retriever_type": self.config.retriever_type,
                "expand_linked_neighbors": self.config.expand_linked_neighbors,
                "n_retrieved": len(root_memories),
                "n_context_memories": len(context_memories),
                "retrieved_source_id_groups": source_id_groups,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **answer_budget_audit,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text.strip()), trace
