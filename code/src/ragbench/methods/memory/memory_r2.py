"""Memory-R2 adapter using the released LoGo-GRPO memory-manager checkpoint.

The manager is served through an :class:`LLMClient`; configure that client with
``ahmedehabb/Memory-R2`` (or a local copy). The final answer is a separate call
through the framework-injected answer client; experiment configs may point both
clients at the same model service.
"""

from __future__ import annotations

import json
import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    MSRS_STORY_ANSWER_PROMPT,
    MSRS_STORY_ANSWER_SYSTEM_PROMPT,
    format_document_qa_context,
)
from .memory_r2_upstream_prompts import MEMORY_EXECUTOR_PROMPT, MEMORY_REASONER_PROMPT

MEMORY_BENCH_ANSWER_SYSTEM = (
    "You are a helpful assistant that can read the context and memorize it "
    "for future retrieval."
)
MEMORY_BENCH_ANSWER_PROMPT = (
    "The retrieved memories below are chat history between you and a user. "
    "Based on that history, answer the question as concisely as you can, "
    "using a single phrase if possible.\n\n"
    "Retrieved memories:\n{memories}\n\n{question}\n\nAnswer:"
)
DOCUMENT_QA_REASONER_PROMPT = """You are extracting reference facts for downstream question answering, not personal memories from a conversation.

Input is a JSON list of source records. Each record has `speaker` (the document/source label), `text` (reference content), and `dia_id` (source identifier).

Extract explicit, useful facts from the source text. Preserve names, dates, quantities, relations, and qualifiers. Each fact must be self-contained, atomic, supported by the source, and no more than 20 words. Do not infer facts or create user preferences. Copy `speaker` and `dia_id` exactly from the source record. If a record contains no useful facts, skip it.

Return only valid JSON in this form: {\"facts\":[{\"speaker\":\"source label\",\"dia_id\":\"source id\",\"fact\":\"one explicit source-supported fact\"}]}"""


@dataclass
class MemoryR2Config:
    method_name: str = "memory_r2"
    manager_model: str = "/raid5/lhz/models/Memory-R2"
    manager_base_url: str = "http://localhost:8015/v1"
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_device: str = "cuda"
    chunk_turns: int = 0
    # Manager-stage candidate budget.  This is deliberately independent of
    # ``top_k``, which only controls answer-stage retrieval.
    candidate_per_fact_top_k: int = 5
    candidate_top_k: int = 20
    operation_similarity_threshold: float = 0.1
    memory_dir: str = ""
    memory_snapshot_mode: str = "off"  # off | save | load
    # Optional shared snapshot root.  When unset, snapshots stay under the
    # run-local ``memory_dir``.
    memory_snapshot_dir: str = ""
    operation_candidate_scope: str = "auto"  # auto | same_speaker | all_memories
    # Shared answer-stage retrieval budget; keep this aligned with other memory methods.
    top_k: int = 10
    retrieval_similarity_threshold: float = 0.0
    extraction_max_tokens: int = 2048
    operation_max_tokens: int = 1024
    answer_max_tokens: int = 128
    answer_prompt_profile: str = "memory_benchmark"
    temperature: float = 0.0
    show_ingest_progress: bool = True
    # Match the served checkpoint's configured context window.
    context_window_tokens: int | None = 32768


def _json_object(text: str) -> dict[str, Any]:
    """Parse a model JSON object while tolerating fenced output."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    if start < 0:
        return {}
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(raw[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(raw[start : index + 1])
                    return value if isinstance(value, dict) else {}
                except json.JSONDecodeError:
                    return {}
    return {}


class MemoryR2MemoryMethod(RAGMethod):
    """Run the released Memory-R2 manager and use its memory store for QA."""

    name = "memory_r2"
    requires_corpus_index = False
    requires_manager_llm = True
    # This adapter consumes the released RL checkpoint; no training occurs at runtime.
    requires_training = False

    def __init__(self, config: MemoryR2Config, answer_llm: LLMClient, manager_llm: LLMClient, embedder: Any | None = None):
        self.config = config
        self.answer_llm = answer_llm
        self.manager_llm = manager_llm
        self._embedder = embedder
        self._memories: list[dict[str, Any]] = []
        # Memory-R2's upstream Memory object retains an embedding matrix and
        # updates it only on INSERT/UPDATE.  Keep the same invariant here.
        self._memory_embeddings: dict[str, np.ndarray] = {}
        self._current_sample_id: str | None = None
        self._manager_prompt_tokens = 0
        self._manager_completion_tokens = 0
        self._manager_call_count = 0
        self._manager_latency_ms = 0.0
        self._last_prepare_stats: dict[str, Any] = {}
        self._context_tokenizer = None

    def _tokenizer(self):
        if self._context_tokenizer is None:
            from transformers import AutoTokenizer
            self._context_tokenizer = AutoTokenizer.from_pretrained(
                self.config.manager_model, local_files_only=True
            )
        return self._context_tokenizer

    def _request_tokens(self, prompt: str, system: str) -> int:
        tokenizer = self._tokenizer()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        if getattr(tokenizer, "chat_template", None):
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            # Recent Transformers versions return a BatchEncoding here. Its
            # ``len`` is the number of fields (input_ids, attention_mask), not
            # the number of tokens. Counting fields silently disabled the
            # context check for real requests.
            try:
                token_ids = encoded["input_ids"]
            except (KeyError, TypeError, IndexError):
                token_ids = encoded
            return len(token_ids)
        return len(tokenizer.encode(system + "\n" + prompt, add_special_tokens=True))

    def _fits_context(self, prompt: str, system: str, max_tokens: int) -> bool:
        if self.config.context_window_tokens is None:
            return True
        used = self._request_tokens(prompt, system) + max_tokens
        return used <= self.config.context_window_tokens

    def _assert_fits_context(self, prompt: str, system: str, max_tokens: int, stage: str) -> None:
        if self.config.context_window_tokens is None:
            return
        input_tokens = self._request_tokens(prompt, system)
        total = input_tokens + max_tokens
        if total > self.config.context_window_tokens:
            raise ValueError(
                f"Memory-R2 {stage} request exceeds context budget before sending: "
                f"input={input_tokens}, max_tokens={max_tokens}, "
                f"context_window={self.config.context_window_tokens}"
            )

    def _manager_complete(self, prompt: str, system: str, max_tokens: int) -> str:
        self._assert_fits_context(prompt, system, max_tokens, "manager")
        started = time.perf_counter()
        response = self.manager_llm.complete(prompt, system=system, max_tokens=max_tokens, temperature=self.config.temperature)
        self._manager_call_count += 1
        self._manager_latency_ms += (time.perf_counter() - started) * 1000.0
        self._manager_prompt_tokens += int(response.prompt_tokens or 0)
        self._manager_completion_tokens += int(response.completion_tokens or 0)
        return response.text or ""

    @staticmethod
    def _turn(turn: dict[str, Any], index: int) -> dict[str, str]:
        session_id = str(turn.get("session_id") or "session")
        dia_id = str(turn.get("turn_id") or f"{session_id}:{index}")
        return {
            "speaker": str(turn.get("speaker") or turn.get("role") or "Unknown"),
            "text": str(turn.get("content") or "").strip(),
            "dia_id": dia_id,
            "session_id": session_id,
            "session_time": str(turn.get("timestamp") or ""),
        }

    def _encode(self, texts: list[str]):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.config.memory_embedding_model,
                device=self.config.memory_embedding_device,
            )
        vectors = self._embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def _candidate_scope(self) -> str:
        scope = self.config.operation_candidate_scope
        if scope == "auto":
            return "same_speaker" if self.config.answer_prompt_profile == "memory_benchmark" else "all_memories"
        if scope not in {"same_speaker", "all_memories"}:
            raise ValueError(f"Unsupported Memory-R2 operation_candidate_scope: {scope!r}")
        return scope

    def _embedding_for(self, memory: dict[str, Any]) -> np.ndarray:
        memory_id = str(memory["memory_id"])
        vector = self._memory_embeddings.get(memory_id)
        if vector is None:
            vector = self._encode([str(memory["content"])])[0]
            self._memory_embeddings[memory_id] = vector
        return vector

    def _annotate_operation_candidates(self, facts: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Match upstream candidate retrieval: speaker filter, per-fact top-5,
        then global deduplication and a total candidate-memory budget.
        """
        if not facts:
            return []
        per_fact_limit = min(self.config.candidate_per_fact_top_k, self.config.candidate_top_k)
        scope = self._candidate_scope()
        global_scores: dict[str, float] = {}
        per_fact: list[tuple[dict[str, str], list[str]]] = []
        for fact in facts:
            candidates = self._memories
            if scope == "same_speaker":
                candidates = [memory for memory in candidates if memory.get("speaker") == fact["speaker"]]
            if not candidates:
                per_fact.append((fact, []))
                continue
            query = self._encode([fact["fact"]])[0]
            ranked = sorted(
                ((float(query @ self._embedding_for(memory)), str(memory["memory_id"])) for memory in candidates),
                reverse=True,
            )
            ids = [memory_id for score, memory_id in ranked[:per_fact_limit] if score >= self.config.operation_similarity_threshold]
            for score, memory_id in ranked[:per_fact_limit]:
                if memory_id in ids:
                    global_scores[memory_id] = max(global_scores.get(memory_id, float("-inf")), score)
            per_fact.append((fact, ids))
        allowed = {
            memory_id for memory_id, _score in sorted(global_scores.items(), key=lambda item: item[1], reverse=True)[: self.config.candidate_top_k]
        }
        return [{**fact, "related_memory_ids": [memory_id for memory_id in ids if memory_id in allowed]} for fact, ids in per_fact]

    def _extract_facts(self, turns: list[dict[str, str]]) -> list[dict[str, str]]:
        reasoner_prompt = (
            MEMORY_REASONER_PROMPT
            if self.config.answer_prompt_profile == "memory_benchmark"
            else DOCUMENT_QA_REASONER_PROMPT
        )
        payload = _json_object(self._manager_complete(json.dumps(turns, ensure_ascii=False), reasoner_prompt, self.config.extraction_max_tokens))
        facts: list[dict[str, str]] = []
        known_ids = {turn["dia_id"] for turn in turns}
        for item in payload.get("facts", []):
            if not isinstance(item, dict):
                continue
            fact, speaker, dia_id = (str(item.get(key) or "").strip() for key in ("fact", "speaker", "dia_id"))
            if fact and speaker and dia_id in known_ids:
                facts.append({"speaker": speaker, "dia_id": dia_id, "fact": fact})
        return facts

    def _executor_batches(self, facts: list[dict[str, Any]]):
        """Batch facts with only their retrieved candidate memories to bound prompts."""
        batch: list[dict[str, Any]] = []
        for fact in facts:
            trial = batch + [fact]
            candidate_ids = {mid for row in trial for mid in row["related_memory_ids"]}
            memories = [m for m in self._memories if m["memory_id"] in candidate_ids]
            prompt = json.dumps({"memories": memories, "facts": trial}, ensure_ascii=False)
            if batch and not self._fits_context(prompt, MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens):
                yield batch
                batch = [fact]
                # A single fact can have many candidates. Drop lowest ranked candidates
                # until the executor request fits; the fact still carries its full text.
                while True:
                    candidate_ids = {mid for row in batch for mid in row["related_memory_ids"]}
                    memories = [m for m in self._memories if m["memory_id"] in candidate_ids]
                    prompt = json.dumps({"memories": memories, "facts": batch}, ensure_ascii=False)
                    if self._fits_context(prompt, MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens):
                        break
                    if not batch[0]["related_memory_ids"]:
                        self._assert_fits_context(prompt, MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens, "executor")
                    batch[0]["related_memory_ids"].pop()
            else:
                batch = trial
                if len(batch) == 1:
                    candidate_ids = set(batch[0]["related_memory_ids"])
                    while True:
                        memories = [m for m in self._memories if m["memory_id"] in candidate_ids]
                        prompt = json.dumps({"memories": memories, "facts": batch}, ensure_ascii=False)
                        if self._fits_context(prompt, MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens):
                            break
                        if not batch[0]["related_memory_ids"]:
                            self._assert_fits_context(prompt, MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens, "executor")
                        batch[0]["related_memory_ids"].pop()
                        candidate_ids = set(batch[0]["related_memory_ids"])
        if batch:
            yield batch

    def _apply_operations(self, operations: list[Any], turns: list[dict[str, str]]) -> int:
        existing = {str(memory["memory_id"]): memory for memory in self._memories}
        timestamp_by_id = {turn["dia_id"]: turn["session_time"] for turn in turns}
        applied = 0
        for item in operations:
            if not isinstance(item, dict):
                continue
            operation = str(item.get("operation") or "").upper()
            memory_id = str(item.get("memory_id") or "")
            content = " ".join(str(item.get("content") or "").split())
            dia_id = str(item.get("dia_id") or "")
            if operation == "INSERT" and content and item.get("speaker") and len(content.split()) <= 20:
                session_time = timestamp_by_id.get(dia_id, "")
                speaker = str(item["speaker"])
                duplicate = next((memory for memory in self._memories if memory["speaker"] == speaker and memory["content"] == content), None)
                if duplicate is not None:
                    if dia_id and dia_id not in duplicate["dia_ids"]:
                        duplicate["dia_ids"].append(dia_id)
                    if session_time and session_time not in duplicate.setdefault("session_times", []):
                        duplicate["session_times"].append(session_time)
                    applied += 1
                    continue
                memory = {"memory_id": uuid.uuid4().hex[:12], "speaker": speaker, "content": content, "dia_ids": [dia_id] if dia_id else [], "session_time": session_time, "session_times": [session_time] if session_time else []}
                self._memories.append(memory)
                self._memory_embeddings[str(memory["memory_id"])] = self._encode([content])[0]
                existing[str(memory["memory_id"])] = memory
                applied += 1
            elif operation == "UPDATE" and memory_id in existing and content and len(content.split()) <= 20:
                memory = existing[memory_id]
                memory["content"] = content
                if dia_id and dia_id not in memory["dia_ids"]:
                    memory["dia_ids"].append(dia_id)
                session_time = timestamp_by_id.get(dia_id, "")
                if session_time:
                    memory.setdefault("session_times", [memory.get("session_time", "")] if memory.get("session_time") else [])
                    if session_time not in memory["session_times"]:
                        memory["session_times"].append(session_time)
                self._memory_embeddings[memory_id] = self._encode([content])[0]
                applied += 1
            elif operation == "DELETE" and memory_id in existing:
                self._memories.remove(existing[memory_id])
                existing.pop(memory_id)
                self._memory_embeddings.pop(memory_id, None)
                applied += 1
        return applied

    def _snapshot_payload(self, sample: Sample) -> dict[str, Any]:
        return {
            "sample_id": sample.sample_id or sample.qid,
            "turns": self._sample_turns(sample),
            "config": {
                "manager_model": self.config.manager_model,
                "memory_embedding_model": self.config.memory_embedding_model,
                "chunk_turns": self.config.chunk_turns,
                "candidate_per_fact_top_k": self.config.candidate_per_fact_top_k,
                "candidate_top_k": self.config.candidate_top_k,
                "operation_similarity_threshold": self.config.operation_similarity_threshold,
                "operation_candidate_scope": self.config.operation_candidate_scope,
                "answer_prompt_profile": self.config.answer_prompt_profile,
            },
        }

    def _snapshot_path(self, sample: Sample) -> Path:
        state_root = self.config.memory_snapshot_dir or self.config.memory_dir
        if not state_root:
            raise ValueError("Memory-R2 memory_dir or memory_snapshot_dir is required when snapshots are enabled")
        payload = json.dumps(self._snapshot_payload(sample), ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", str(sample.sample_id or sample.qid))[:100]
        return Path(state_root) / "snapshots" / f"{safe_id}__{fingerprint[:16]}"

    def _save_snapshot(self, sample: Sample) -> str:
        path = self._snapshot_path(sample)
        path.mkdir(parents=True, exist_ok=True)
        memory_ids = [str(memory["memory_id"]) for memory in self._memories]
        vectors = np.vstack([self._embedding_for(memory) for memory in self._memories]) if self._memories else np.empty((0, 0), dtype=np.float32)
        np.savez_compressed(path / "embeddings.npz", memory_ids=np.asarray(memory_ids), vectors=vectors)
        metadata = {
            "format_version": 1,
            "fingerprint": hashlib.sha256(json.dumps(self._snapshot_payload(sample), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
            "memories": self._memories,
        }
        (path / "memory_state.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        return str(path)

    def _load_snapshot(self, sample: Sample) -> str:
        path = self._snapshot_path(sample)
        state_path, embeddings_path = path / "memory_state.json", path / "embeddings.npz"
        if not state_path.is_file() or not embeddings_path.is_file():
            raise FileNotFoundError(f"Memory-R2 snapshot not found: {path}")
        metadata = json.loads(state_path.read_text(encoding="utf-8"))
        fingerprint = hashlib.sha256(json.dumps(self._snapshot_payload(sample), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if metadata.get("format_version") != 1 or metadata.get("fingerprint") != fingerprint:
            raise RuntimeError(f"Memory-R2 snapshot does not match requested sample/configuration: {path}")
        data = np.load(embeddings_path, allow_pickle=False)
        ids, vectors = [str(value) for value in data["memory_ids"].tolist()], np.asarray(data["vectors"], dtype=np.float32)
        memories = metadata.get("memories")
        if not isinstance(memories, list) or len(ids) != len(memories) or vectors.shape[0] != len(memories):
            raise RuntimeError(f"Invalid Memory-R2 snapshot: {path}")
        self._memories = memories
        self._memory_embeddings = {memory_id: vectors[index] for index, memory_id in enumerate(ids)}
        return str(path)

    def prepare_sample(self, sample: Sample) -> None:
        started = time.perf_counter()
        self._current_sample_id = sample.sample_id or sample.qid
        self._memories = []
        self._memory_embeddings = {}
        self._manager_prompt_tokens = self._manager_completion_tokens = 0
        self._manager_call_count = 0
        self._manager_latency_ms = 0.0
        mode = str(self.config.memory_snapshot_mode).lower()
        if mode not in {"off", "save", "load"}:
            raise ValueError(f"Unsupported Memory-R2 memory_snapshot_mode: {self.config.memory_snapshot_mode!r}")
        if mode == "load":
            snapshot_path = self._load_snapshot(sample)
            self._last_prepare_stats = {
                "prepare_latency_ms": (time.perf_counter() - started) * 1000.0,
                "n_memories": len(self._memories), "memory_operations_applied": 0,
                "prepare_token_usage_available": True, "prepare_llm_call_count": 0,
                "prepare_llm_latency_ms": 0.0, "prepare_llm_prompt_tokens": 0,
                "prepare_llm_completion_tokens": 0, "prepare_llm_total_tokens": 0,
                "memory_snapshot_mode": "load", "memory_snapshot_path": snapshot_path,
            }
            return
        turns = self._sample_turns(sample)
        operations_applied = 0
        for session_turns in self._sessions(turns):
            chunks = self._chunks(session_turns)
            for chunk in chunks:
                facts = self._extract_facts(chunk)
                if not facts:
                    continue
                executor_facts = self._annotate_operation_candidates(facts)
                for batch in self._executor_batches(executor_facts):
                    candidate_ids = {mid for fact in batch for mid in fact["related_memory_ids"]}
                    memories = [m for m in self._memories if m["memory_id"] in candidate_ids]
                    request = {"memories": memories, "facts": batch}
                    payload = _json_object(self._manager_complete(json.dumps(request, ensure_ascii=False), MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens))
                    operations_applied += self._apply_operations(payload.get("operations", []), chunk)
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - started) * 1000.0,
            "n_memories": len(self._memories),
            "memory_operations_applied": operations_applied,
            "prepare_token_usage_available": True,
            "prepare_llm_call_count": self._manager_call_count,
            "prepare_llm_latency_ms": self._manager_latency_ms,
            "prepare_llm_prompt_tokens": self._manager_prompt_tokens,
            "prepare_llm_completion_tokens": self._manager_completion_tokens,
            "prepare_llm_total_tokens": self._manager_prompt_tokens + self._manager_completion_tokens,
            # Keep method-specific names for existing trace consumers.
            "memory_llm_prompt_tokens": self._manager_prompt_tokens,
            "memory_llm_completion_tokens": self._manager_completion_tokens,
            "memory_llm_total_tokens": self._manager_prompt_tokens + self._manager_completion_tokens,
            "reasoner_prompt_profile": (
                "memory_r2_upstream"
                if self.config.answer_prompt_profile == "memory_benchmark"
                else "document_qa_source_facts"
            ),
        }
        if mode == "save":
            self._last_prepare_stats.update({"memory_snapshot_mode": "save", "memory_snapshot_path": self._save_snapshot(sample)})

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        query_vector = self._encode([query.question])[0] if self._memories else None
        ranked = sorted(((float(query_vector @ self._embedding_for(memory)), memory) for memory in self._memories), key=lambda value: value[0], reverse=True) if query_vector is not None else []
        selected = [memory for score, memory in ranked[: self.config.top_k] if score >= self.config.retrieval_similarity_threshold]
        if not selected:
            selected = [memory for _score, memory in ranked[: self.config.top_k]]
        docs = [Document(doc_id=str(memory["memory_id"]), text=str(memory["content"]), metadata={"source": "memory_r2", "speaker": memory["speaker"], "dia_ids": list(memory["dia_ids"]), "session_time": memory["session_time"], "session_times": list(memory.get("session_times") or [])}) for memory in selected]
        profile = self.config.answer_prompt_profile
        if profile == "memory_benchmark":
            context_parts = []
            for index, doc in enumerate(docs, start=1):
                metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
                speaker = str(metadata.get("speaker") or "Unknown")
                times = metadata.get("session_times") or ([metadata["session_time"]] if metadata.get("session_time") else [])
                time_label = f"; Session time: {', '.join(str(value) for value in times)}" if times else ""
                context_parts.append(f"[{index}] Speaker: {speaker}{time_label}\nMemory: {doc.text}")
            context = "\n\n".join(context_parts)
            prompt = MEMORY_BENCH_ANSWER_PROMPT.format(memories=context, question=query.question)
            system = MEMORY_BENCH_ANSWER_SYSTEM
        elif profile in {"document_qa", "msrs_story_long_form"}:
            context = format_document_qa_context(docs)
            if profile == "msrs_story_long_form":
                prompt = MSRS_STORY_ANSWER_PROMPT.format(context=context, question=query.question)
                system = MSRS_STORY_ANSWER_SYSTEM_PROMPT
            else:
                prompt = DOCUMENT_QA_ANSWER_PROMPT.format(context=context, question=query.question)
                system = DOCUMENT_QA_SYSTEM_PROMPT
        else:
            raise ValueError(f"Unsupported Memory-R2 answer_prompt_profile: {profile!r}")
        self._assert_fits_context(prompt, system, self.config.answer_max_tokens, "answer")
        response = self.answer_llm.complete(prompt, system=system, max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature)
        trace = Trace(retrieved_docs=docs, prompt=prompt, raw_completion=response.text, token_usage={"prompt_tokens": int(response.prompt_tokens or 0), "completion_tokens": int(response.completion_tokens or 0)}, latency_ms=(time.perf_counter() - started) * 1000.0, reasoning_steps=[f"Memory-R2 retrieved {len(docs)} stored facts"], extra={"n_retrieved": len(docs), "answer_prompt_profile": profile, **self._last_prepare_stats})
        return Answer(text=(response.text or "").strip()), trace

    @staticmethod
    def _sessions(turns: list[dict[str, str]]) -> list[list[dict[str, str]]]:
        sessions: dict[str, list[dict[str, str]]] = {}
        for turn in turns:
            sessions.setdefault(turn["session_id"], []).append(turn)
        return list(sessions.values())

    def _chunks(self, turns: list[dict[str, str]]) -> list[list[dict[str, str]]]:
        # Match benchmark ingestion units: one conversation turn for memory
        # benchmarks, one source document for DocQA. Group turns only when the
        # memory benchmark explicitly configures chunk_turns > 1.
        if self.config.answer_prompt_profile != "memory_benchmark":
            initial = [[turn] for turn in turns]
        elif self.config.chunk_turns > 0:
            initial = [turns[index:index + self.config.chunk_turns] for index in range(0, len(turns), self.config.chunk_turns)]
        else:
            initial = [[turn] for turn in turns]
        if self.config.context_window_tokens is None:
            return initial
        system = MEMORY_REASONER_PROMPT if self.config.answer_prompt_profile == "memory_benchmark" else DOCUMENT_QA_REASONER_PROMPT
        result: list[list[dict[str, str]]] = []
        for chunk in initial:
            current: list[dict[str, str]] = []
            for turn in chunk:
                pieces = self._split_turn_to_fit(turn, system)
                for piece in pieces:
                    trial = current + [piece]
                    if current and not self._fits_context(json.dumps(trial, ensure_ascii=False), system, self.config.extraction_max_tokens):
                        result.append(current)
                        current = [piece]
                    else:
                        current = trial
            if current:
                result.append(current)
        return result

    def _split_turn_to_fit(self, turn: dict[str, str], system: str) -> list[dict[str, str]]:
        """Split a single long source record when even that record exceeds the budget."""
        serialized = json.dumps([turn], ensure_ascii=False)
        if self._fits_context(serialized, system, self.config.extraction_max_tokens):
            return [turn]
        tokenizer = self._tokenizer()
        token_ids = tokenizer.encode(turn["text"], add_special_tokens=False)
        if not token_ids:
            self._assert_fits_context(serialized, system, self.config.extraction_max_tokens, "extractor")
        pieces: list[dict[str, str]] = []
        start = 0
        while start < len(token_ids):
            low, high = start + 1, len(token_ids)
            best = start
            while low <= high:
                middle = (low + high) // 2
                candidate = {**turn, "text": tokenizer.decode(token_ids[start:middle], skip_special_tokens=False)}
                prompt = json.dumps([candidate], ensure_ascii=False)
                if self._fits_context(prompt, system, self.config.extraction_max_tokens):
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if best == start:
                candidate = {**turn, "text": tokenizer.decode(token_ids[start:start + 1], skip_special_tokens=False)}
                self._assert_fits_context(json.dumps([candidate], ensure_ascii=False), system, self.config.extraction_max_tokens, "extractor")
            pieces.append({**turn, "text": tokenizer.decode(token_ids[start:best], skip_special_tokens=False)})
            start = best
        return pieces

    def _sample_turns(self, sample: Sample) -> list[dict[str, str]]:
        """Use dialogue turns for memory benchmarks and source documents for document QA."""
        if sample.conversation_turns:
            return [
                self._turn(turn, index)
                for index, turn in enumerate(sample.conversation_turns)
                if str(turn.get("content") or "").strip()
            ]
        turns = []
        for index, document in enumerate(sample.context_docs):
            text = str(document.text or "").strip()
            if not text:
                continue
            metadata = document.metadata or {}
            turns.append(
                {
                    "speaker": str(metadata.get("speaker") or document.title or "Document"),
                    "text": text,
                    "dia_id": str(document.doc_id or f"{sample.qid}:doc:{index}"),
                    "session_id": str(metadata.get("session_id") or "documents"),
                    "session_time": str(metadata.get("timestamp") or ""),
                }
            )
        return turns
