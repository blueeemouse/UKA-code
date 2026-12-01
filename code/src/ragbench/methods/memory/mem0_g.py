from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, replace
import json
import re
import pickle
import shutil
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ._mem0_usage import (
    empty_mem0_usage,
    format_mem0_ingest_stats,
    install_mem0_usage_tracker,
    subtract_mem0_usage,
)
from .mem0_g_state import safe_graph_state_id

DEFAULT_ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

# CONTEXT:
You have access to memories from two speakers in a conversation. These memories contain timestamped information that may be relevant to answering the question. Additionally, knowledge graph relations are provided to help identify connections between entities.

# INSTRUCTIONS:
1. Carefully analyze all provided memories from both speakers.
2. Pay special attention to timestamps to determine the answer.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If memories contain contradictory information, prioritize the most recent memory.
5. If the answer involves a relative time reference, convert it to a concrete date or year.
6. Use graph relations only as supporting context for entity relationships.
7. Focus only on the content of the memories from both speakers.
8. The answer should be less than 5-6 words. Do not include reasoning.

Memories for user {speaker_a}:

{speaker_a_memories}

Relations for user {speaker_a}:

{speaker_a_relations}

Memories for user {speaker_b}:

{speaker_b_memories}

Relations for user {speaker_b}:

{speaker_b_relations}

Question: {question}

Answer:"""


@dataclass
class Mem0GConfig:
    memory_dir: str
    top_k: int = 10
    batch_size: int = 2
    infer: bool = True
    enable_graph: bool = True
    graph_provider: str = "kuzu"
    graph_db_path: str = ":memory:"
    neo4j_url: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j"
    neo4j_database: str = ""
    method_name: str = "mem0_g"
    memory_llm_provider: str = "vllm"
    memory_llm_model: str = "Qwen/Qwen2.5-72B-Instruct-AWQ"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    # Retained only for config provenance.  The pinned pre-v3 Mem0-G vLLM
    # provider does not accept OpenAI ``extra_body``; the answer client handles
    # Qwen chat-template options independently.
    memory_llm_extra_body: dict[str, Any] | None = None
    memory_llm_max_tokens: int = 2000
    graph_llm_max_tokens: int = 2000
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_dim: int = 384
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    reset_on_init: bool = False
    graph_state_mode: str = "legacy"  # "legacy", "build", or "load"
    graph_state_path: str | None = None
    loaded_graph_state: dict[str, Any] | None = None
    # Optional read-only Mem0 vector artifact.  This is deliberately distinct
    # from graph_state_mode: the artifact contains only FAISS/docstore/history
    # plus source provenance, whereas graph state remains in Neo4j.
    vector_state_mode: str = "online"  # "online", "load", or "load_native"
    vector_state_dir: str | None = None
    vector_state_collection_name: str | None = None


class Mem0GMemoryMethod(RAGMethod):
    name = "mem0_g"
    requires_corpus_index = False

    def __init__(self, config: Mem0GConfig, answer_llm: LLMClient):
        self.config = config
        self.memory = None
        self.graph_memory = None
        self.answer_llm = answer_llm
        self._current_sample_id: str | None = None
        self._current_speaker_a: str | None = None
        self._current_speaker_b: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._source_map: dict[str, list[str]] = {}
        self._memory_llm_usage_tracker = None
        self._graph_llm_usage_tracker = None
        self._prepare_usage_snapshot: dict[str, dict[str, int | float]] = {}
        self._graph_search_latency_ms = 0.0
        if self.config.graph_state_mode not in {"legacy", "build", "load"}:
            raise ValueError(f"Unsupported Mem0-G graph_state_mode: {self.config.graph_state_mode!r}")
        if self.config.graph_state_mode in {"build", "load"} and not self.config.enable_graph:
            raise ValueError("Mem0-G graph state modes require enable_graph=True")
        if self.config.graph_state_mode == "load" and self.config.loaded_graph_state is None:
            raise ValueError("graph_state_mode='load' requires loaded_graph_state")
        if self.config.vector_state_mode not in {"online", "load", "load_native"}:
            raise ValueError(f"Unsupported Mem0-G vector_state_mode: {self.config.vector_state_mode!r}")
        if self.config.vector_state_mode in {"load", "load_native"} and not self.config.vector_state_dir:
            raise ValueError("Vector loading requires vector_state_dir")
        if self.config.vector_state_mode == "load_native" and self.config.graph_state_mode != "load":
            raise ValueError("Native vector reuse requires graph_state_mode='load'")

    def _load_native_vector_state(self, memory: Any, sample_id: str) -> str:
        """Load trusted legacy Mem0-G files into a separate, disposable runtime.

        vector_state_dir names a JSON mapping of sample IDs to original runtime
        directories. Original FAISS, pickle, and SQLite files are never opened
        for writing. Legacy runtime directories do not have snapshot manifests.
        """
        import faiss

        mapping_path = Path(str(self.config.vector_state_dir))
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or sample_id not in mapping:
            raise ValueError(f"Native vector mapping has no sample {sample_id!r}")
        state_dir = Path(mapping[sample_id])
        collection = self._vector_collection_name(self.config)
        index_path = state_dir / "faiss" / f"{collection}.faiss"
        store_path = state_dir / "faiss" / f"{collection}.pkl"
        index = faiss.read_index(str(index_path))
        with store_path.open("rb") as handle:
            docstore, index_to_id = pickle.load(handle)
        if index.d != self.config.memory_embedding_dim or index.ntotal == 0:
            raise ValueError(f"Invalid or empty native FAISS index: {index_path}")
        if not isinstance(docstore, dict) or not isinstance(index_to_id, dict):
            raise ValueError(f"Invalid native vector docstore: {store_path}")
        if len(index_to_id) != index.ntotal or any(v not in docstore for v in index_to_id.values()):
            raise ValueError(f"Native vector index/docstore mismatch: {store_path}")
        if any(str(v.get("sample_id", sample_id)) != sample_id for v in docstore.values()):
            raise ValueError(f"Native vector sample mismatch: {store_path}")
        memory.vector_store.index = index
        memory.vector_store.docstore = docstore
        memory.vector_store.index_to_id = index_to_id
        self._source_map = {
            str(k): [str(v["source_id"])] for k, v in docstore.items() if v.get("source_id")
        }
        return str(state_dir)

    def _vector_collection_name(self, config: Mem0GConfig) -> str:
        """Use the producer's FAISS collection name when loading Mem0 state."""
        return str(config.vector_state_collection_name or config.method_name)

    @staticmethod
    def _mem0_state_component(value: str) -> str:
        """Match ``Mem0MemoryMethod._safe_state_component`` exactly."""
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
        return safe or "sample"

    def _load_vector_source_map(self, state_dir: Path) -> None:
        source_path = state_dir / "source_map.json"
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid Mem0 vector snapshot source_map: {source_path}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid Mem0 vector snapshot source_map: {source_path}")
        self._source_map = {
            str(memory_id): [str(source_id) for source_id in source_ids]
            for memory_id, source_ids in payload.items()
            if isinstance(source_ids, list)
        }

    def _validate_vector_state(self, state_dir: Path, *, sample_id: str | None = None) -> None:
        collection = self._vector_collection_name(self.config)
        required = (
            state_dir / "manifest.json",
            state_dir / "history.db",
            state_dir / "source_map.json",
            state_dir / "faiss" / f"{collection}.faiss",
            state_dir / "faiss" / f"{collection}.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Incomplete Mem0 vector snapshot: " + ", ".join(missing))
        try:
            manifest = json.loads((state_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid Mem0 vector snapshot manifest: {state_dir}") from error
        if manifest.get("method_name") != collection:
            raise ValueError(
                f"Mem0 vector collection mismatch at {state_dir}: "
                f"manifest={manifest.get('method_name')!r}, expected={collection!r}"
            )
        if sample_id is not None and manifest.get("sample_id") != sample_id:
            raise ValueError(
                f"Mem0 vector sample mismatch at {state_dir}: "
                f"manifest={manifest.get('sample_id')!r}, expected={sample_id!r}"
            )
        if manifest.get("embedding_model") != self.config.memory_embedding_model:
            raise ValueError(f"Mem0 vector embedding model mismatch at {state_dir}")
        if int(manifest.get("embedding_dim", -1)) != int(self.config.memory_embedding_dim):
            raise ValueError(f"Mem0 vector embedding dimension mismatch at {state_dir}")

    def _materialize_vector_state(self, state_dir: Path, *, cache_key: str) -> Path:
        """Convert current Mem0 JSON state to the legacy Mem0-G pickle layout.

        Mem0-G is pinned to the pre-v3 graph implementation, whose FAISS store
        reads ``.pkl``; current Mem0 snapshots store the identical docstore and
        ID mapping as JSON.  The source artifact is never touched.  A private
        per-run cache holds a copied FAISS index and a lossless pickle view.
        """
        collection = self._vector_collection_name(self.config)
        cache_dir = Path(self.config.memory_dir) / "vector_state_cache" / self._mem0_state_component(cache_key)
        cache_faiss = cache_dir / "faiss"
        index_out = cache_faiss / f"{collection}.faiss"
        pkl_out = cache_faiss / f"{collection}.pkl"
        history_out = cache_dir / "history.db"
        marker = cache_dir / "manifest.json"
        if all(path.is_file() for path in (index_out, pkl_out, history_out, marker)):
            try:
                existing = json.loads(marker.read_text(encoding="utf-8"))
                if existing.get("source_state_dir") == str(state_dir.resolve()):
                    return cache_dir
            except (OSError, json.JSONDecodeError):
                pass
        cache_faiss.mkdir(parents=True, exist_ok=True)
        with (state_dir / "faiss" / f"{collection}.json").open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        docstore = payload.get("docstore")
        index_to_id = payload.get("index_to_id")
        if not isinstance(docstore, dict) or not isinstance(index_to_id, dict):
            raise ValueError(f"Invalid Mem0 JSON FAISS docstore: {state_dir}")
        converted_ids = {int(index): str(memory_id) for index, memory_id in index_to_id.items()}
        shutil.copy2(state_dir / "faiss" / f"{collection}.faiss", index_out)
        shutil.copy2(state_dir / "history.db", history_out)
        tmp_pkl = pkl_out.with_suffix(".pkl.tmp")
        with tmp_pkl.open("wb") as handle:
            pickle.dump((docstore, converted_ids), handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_pkl.replace(pkl_out)
        marker.write_text(
            json.dumps(
                {
                    "source_state_dir": str(state_dir.resolve()),
                    "collection_name": collection,
                    "format": "mem0-json-to-mem0-g-pickle-v1",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return cache_dir

    def _create_memory_runtime(self, config: Mem0GConfig, *, enable_graph: bool = True):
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
            "llm": {
                "provider": config.memory_llm_provider,
                "config": self._llm_config(config),
            },
            "embedder": {
                "provider": "huggingface",
                "config": self._embedding_config(config),
            },
            "history_db_path": str(memory_dir / "history.db"),
        }
        if enable_graph and config.enable_graph:
            if config.graph_provider == "neo4j":
                graph_store = {
                    "provider": "neo4j",
                    "config": {
                        "url": config.neo4j_url,
                        "username": config.neo4j_user,
                        "password": config.neo4j_password,
                    },
                    "llm": {
                        "provider": config.memory_llm_provider,
                        "config": self._graph_llm_config(config),
                    },
                }
                if config.neo4j_database:
                    graph_store["config"]["database"] = config.neo4j_database
            else:
                graph_store = {
                    "provider": "kuzu",
                    "config": {"db": config.graph_db_path},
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

    def _install_graph_search_timer(self, memory: Any) -> None:
        """Measure graph search even when Mem0 calls it inside ``Memory.search``."""
        graph = getattr(memory, "graph", None)
        search = getattr(graph, "search", None)
        if graph is None or not callable(search):
            return
        if getattr(graph, "_ragbench_graph_search_timer_installed", False):
            return

        def timed_search(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return search(*args, **kwargs)
            finally:
                self._graph_search_latency_ms += (time.perf_counter() - started) * 1000.0

        try:
            setattr(graph, "search", timed_search)
            setattr(graph, "_ragbench_graph_search_timer_installed", True)
        except Exception:
            # Some third-party graph implementations may disallow instance
            # attributes. Token tracking remains available in that case.
            return

    def _reset_graph_search_timer(self) -> None:
        self._graph_search_latency_ms = 0.0

    def _install_mem0_usage_trackers(self, memory: Any) -> None:
        """Track the separate vector and graph LLM clients created by Mem0-G."""
        memory_tracker = install_mem0_usage_tracker(
            getattr(memory, "llm", None)
        )
        if memory_tracker is not None or getattr(memory, "llm", None) is not None:
            self._memory_llm_usage_tracker = memory_tracker
        graph = getattr(memory, "graph", None)
        if graph is not None:
            self._graph_llm_usage_tracker = install_mem0_usage_tracker(
                getattr(graph, "llm", None)
            )

    def _prepare_usage_metadata(self) -> dict[str, Any]:
        """Return aggregate and vector/graph-specific prepare LLM usage."""
        vector = (
            self._memory_llm_usage_tracker.snapshot()
            if self._memory_llm_usage_tracker is not None
            else empty_mem0_usage()
        )
        # In graph-state load mode, graph_memory is used only for answer-time
        # retrieval. Its calls must not be attributed to this vector prepare.
        graph_all = (
            self._graph_llm_usage_tracker.snapshot()
            if self._graph_llm_usage_tracker is not None
            else empty_mem0_usage()
        )
        graph = graph_all if self.config.graph_state_mode != "load" else empty_mem0_usage()
        aggregate = {
            key: vector.get(key, 0) + graph.get(key, 0)
            for key in (
                "call_count",
                "successful_call_count",
                "failed_call_count",
                "usage_call_count",
                "prompt_tokens",
                "completion_tokens",
                "latency_ms",
            )
        }
        metadata = format_mem0_ingest_stats(aggregate)
        # Keep the real graph baseline even in load mode. It is excluded from
        # prepare totals, but subsequent graph retrieval must be measured as a
        # query delta rather than re-counting earlier answers.
        self._prepare_usage_snapshot = {"vector": dict(vector), "graph": dict(graph_all)}
        for label, usage in (("vector", vector), ("graph", graph)):
            label_stats = format_mem0_ingest_stats(usage)
            prefix = f"prepare_{label}_llm_"
            metadata.update(
                {
                    f"{prefix}call_count": label_stats["prepare_llm_call_count"],
                    f"{prefix}latency_ms": label_stats["prepare_llm_latency_ms"],
                    f"{prefix}prompt_tokens": label_stats["prepare_llm_prompt_tokens"],
                    f"{prefix}completion_tokens": label_stats["prepare_llm_completion_tokens"],
                    f"{prefix}total_tokens": label_stats["prepare_llm_total_tokens"],
                    f"{prefix}successful_call_count": label_stats["prepare_llm_successful_call_count"],
                    f"{prefix}failed_call_count": label_stats["prepare_llm_failed_call_count"],
                    f"prepare_{label}_token_usage_available": label_stats[
                        "prepare_token_usage_available"
                    ],
                }
            )
        return metadata

    def _query_usage_metadata(self) -> dict[str, Any]:
        """Return graph-retrieval LLM usage since the previous answer."""
        current = (
            self._graph_llm_usage_tracker.snapshot()
            if self._graph_llm_usage_tracker is not None
            else empty_mem0_usage()
        )
        baseline = self._prepare_usage_snapshot.get("graph")
        usage = subtract_mem0_usage(current, baseline)
        self._prepare_usage_snapshot["graph"] = dict(current)
        stats = format_mem0_ingest_stats(usage)
        return {
            "query_llm_call_count": stats["prepare_llm_call_count"],
            "query_llm_latency_ms": stats["prepare_llm_latency_ms"],
            "query_llm_prompt_tokens": stats["prepare_llm_prompt_tokens"],
            "query_llm_completion_tokens": stats["prepare_llm_completion_tokens"],
            "query_llm_total_tokens": stats["prepare_llm_total_tokens"],
            "query_llm_successful_call_count": stats["prepare_llm_successful_call_count"],
            "query_llm_failed_call_count": stats["prepare_llm_failed_call_count"],
            "query_token_usage_available": stats["prepare_token_usage_available"],
            "graph_query_llm_call_count": stats["prepare_llm_call_count"],
            "graph_query_llm_latency_ms": stats["prepare_llm_latency_ms"],
            "graph_query_llm_prompt_tokens": stats["prepare_llm_prompt_tokens"],
            "graph_query_llm_completion_tokens": stats["prepare_llm_completion_tokens"],
            "graph_query_llm_total_tokens": stats["prepare_llm_total_tokens"],
        }

    def _sample_runtime_config(self, sample_id: str, *, reset_on_init: bool) -> Mem0GConfig:
        """Use sample-local vector storage for graph-cache modes."""
        if self.config.vector_state_mode == "load":
            state_dir = Path(str(self.config.vector_state_dir)).expanduser() / self._mem0_state_component(sample_id)
            self._validate_vector_state(state_dir, sample_id=sample_id)
            self._load_vector_source_map(state_dir)
            return replace(
                self.config,
                memory_dir=str(self._materialize_vector_state(state_dir, cache_key=sample_id)),
                reset_on_init=False,
            )
        if self.config.vector_state_mode == "load_native":
            sample_dir = Path(self.config.memory_dir) / "native_runtime" / safe_graph_state_id(sample_id)
            return replace(self.config, memory_dir=str(sample_dir), reset_on_init=False)
        if self.config.graph_state_mode == "legacy":
            return self.config
        sample_dir = Path(self.config.memory_dir) / "samples" / safe_graph_state_id(sample_id)
        return replace(self.config, memory_dir=str(sample_dir), reset_on_init=reset_on_init)

    def _ensure_graph_runtime(self) -> None:
        if self.graph_memory is not None:
            return
        graph_dir = Path(self.config.memory_dir) / "graph_runtime"
        graph_config = replace(self.config, memory_dir=str(graph_dir), reset_on_init=False)
        self.graph_memory = self._create_memory_runtime(graph_config, enable_graph=True)

    def _close_memory_runtime(self) -> None:
        if self.memory is not None:
            if self.config.graph_state_mode == "legacy" and hasattr(self.memory, "reset"):
                self.memory.reset()
            if hasattr(self.memory, "close"):
                self.memory.close()
        self.memory = None
        if self.config.graph_state_mode != "load" and self.graph_memory is not None:
            if hasattr(self.graph_memory, "close"):
                self.graph_memory.close()
            self.graph_memory = None
        self._source_map = {}
        self._memory_llm_usage_tracker = None
        self._prepare_usage_snapshot = {}
        self._reset_graph_search_timer()
        if self.config.graph_state_mode != "load":
            self._graph_llm_usage_tracker = None

    def _llm_config(self, config: Mem0GConfig, *, max_tokens: int | None = None) -> dict[str, Any]:
        llm_config: dict[str, Any] = {
            "api_key": config.memory_llm_api_key,
            "model": config.memory_llm_model,
            "max_tokens": config.memory_llm_max_tokens if max_tokens is None else max_tokens,
            "temperature": config.temperature,
        }
        if config.memory_llm_provider == "vllm":
            llm_config["vllm_base_url"] = config.memory_llm_base_url.rstrip("/")
        elif config.memory_llm_provider == "openai":
            llm_config["openai_base_url"] = config.memory_llm_base_url.rstrip("/")
        else:
            llm_config["base_url"] = config.memory_llm_base_url.rstrip("/")
        return llm_config

    def _graph_llm_config(self, config: Mem0GConfig) -> dict[str, Any]:
        """Build the graph-only LLM config, separate from vector extraction."""
        return self._llm_config(config, max_tokens=config.graph_llm_max_tokens)

    def _embedding_config(self, config: Mem0GConfig) -> dict[str, Any]:
        return {
            "model": config.memory_embedding_model,
            "embedding_dims": config.memory_embedding_dim,
        }

    def _user_ids(self, sample_id: str) -> tuple[str, str]:
        return f"{sample_id}::speaker_a", f"{sample_id}::speaker_b"

    def _build_perspective_messages(
        self,
        sample: Sample,
        speaker_a: str,
        speaker_b: str,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
        speaker_a_messages: list[dict[str, str]] = []
        speaker_b_messages: list[dict[str, str]] = []
        turn_ids: list[str] = []
        for turn in sample.conversation_turns:
            speaker = str(turn.get("speaker") or "")
            timestamp = str(turn.get("timestamp") or "unknown time")
            content = str(turn.get("content") or "").strip()
            if not speaker or not content:
                continue
            message_content = f"{speaker} at {timestamp}: {content}"
            if speaker == speaker_a:
                speaker_a_messages.append({"role": "user", "content": message_content})
                speaker_b_messages.append({"role": "assistant", "content": message_content})
            elif speaker == speaker_b:
                speaker_a_messages.append({"role": "assistant", "content": message_content})
                speaker_b_messages.append({"role": "user", "content": message_content})
            else:
                raise ValueError(f"Unknown speaker in sample {sample.sample_id or sample.qid}: {speaker}")
            turn_ids.append(str(turn.get("turn_id") or ""))
        return speaker_a_messages, speaker_b_messages, turn_ids

    def _session_batches(
        self,
        sample: Sample,
        messages: list[dict[str, str]],
        turn_ids: list[str],
    ) -> list[tuple[str | None, str | None, list[dict[str, str]], list[str]]]:
        turns_by_session: dict[str | None, list[int]] = defaultdict(list)
        message_index = 0
        for turn in sample.conversation_turns:
            if not str(turn.get("speaker") or "") or not str(turn.get("content") or "").strip():
                continue
            turns_by_session[turn.get("session_id")].append(message_index)
            message_index += 1

        batches: list[tuple[str | None, str | None, list[dict[str, str]], list[str]]] = []
        for session_id, indexes in turns_by_session.items():
            session_messages = [messages[index] for index in indexes]
            session_turn_ids = [turn_ids[index] for index in indexes if index < len(turn_ids)]
            timestamp = None
            for turn in sample.conversation_turns:
                if turn.get("session_id") == session_id:
                    timestamp = turn.get("timestamp")
                    break
            for start in range(0, len(session_messages), self.config.batch_size):
                batch = session_messages[start : start + self.config.batch_size]
                batch_turn_ids = session_turn_ids[start : start + self.config.batch_size]
                if batch:
                    batches.append((session_id, timestamp, batch, batch_turn_ids))
        return batches

    def _extract_add_relations(self, add_result: Any) -> int:
        if isinstance(add_result, dict):
            relations = add_result.get("relations")
            if isinstance(relations, dict):
                added = relations.get("added_entities", [])
                if isinstance(added, list):
                    return len(added)
        return 0

    def _extract_graph_prepare_stats(self, add_result: Any) -> dict[str, int]:
        if not isinstance(add_result, dict):
            return {}
        relations = add_result.get("relations")
        if not isinstance(relations, dict):
            return {}
        stats = relations.get("stats")
        if not isinstance(stats, dict):
            stats = {}
        extracted = {
            key: int(value)
            for key, value in stats.items()
            if key in {
                "entity_type_fallbacks",
                "invalid_entity_items_skipped",
                "invalid_relations_skipped",
                "edge_write_failures",
            }
            and isinstance(value, int)
        }
        if relations.get("graph_degraded"):
            extracted["graph_degraded_batches"] = 1
        return extracted

    def _normalize_add_results(self, payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("results", "memory", "memories"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            if payload.get("id") is not None:
                return [payload]
        return []

    def prepare_sample(self, sample: Sample) -> None:
        self._close_memory_runtime()

        sample_id = sample.sample_id or sample.qid
        vector_loaded = self.config.vector_state_mode in {"load", "load_native"}
        if self.config.graph_state_mode == "load":
            self._ensure_graph_runtime()
            runtime_config = self._sample_runtime_config(sample_id, reset_on_init=True)
            self.memory = self._create_memory_runtime(runtime_config, enable_graph=False)
            if self.config.vector_state_mode == "load_native":
                self._load_native_vector_state(self.memory, sample_id)
        elif self.config.graph_state_mode == "build":
            runtime_config = self._sample_runtime_config(sample_id, reset_on_init=False)
            self.memory = self._create_memory_runtime(runtime_config, enable_graph=True)
        else:
            # Keep the legacy call shape intact for existing test doubles and
            # downstream subclasses that override this hook.
            self.memory = self._create_memory_runtime(self.config)

        speaker_a = str(sample.metadata.get("speaker_a") or "speaker_a")
        speaker_b = str(sample.metadata.get("speaker_b") or "speaker_b")
        speaker_a_user_id, speaker_b_user_id = self._user_ids(sample_id)
        speaker_a_messages, speaker_b_messages, turn_ids = self._build_perspective_messages(
            sample, speaker_a, speaker_b
        )

        self._current_sample_id = sample_id
        self._current_speaker_a = speaker_a
        self._current_speaker_b = speaker_b
        if vector_loaded:
            self._last_prepare_stats = {
                "prepare_latency_ms": 0.0,
                "memory_add_call_count": 0,
                "memory_add_batch_count": 0,
                "memory_state_mode": "load",
                "memory_state_dir": str(self.config.vector_state_dir),
                "memory_snapshot_loaded": True,
                "vector_reused": True,
                "graph_reused": self.config.graph_state_mode == "load",
                "graph_ingest_skipped": self.config.graph_state_mode == "load",
                "vector_runtime_mode": "loaded_native_mem0_g" if self.config.vector_state_mode == "load_native" else "loaded_mem0_snapshot",
                **self._prepare_usage_metadata(),
            }
            return

        t0 = time.perf_counter()
        add_call_count = 0
        batch_count = 0
        total_graph_entities = 0
        graph_prepare_stats: dict[str, int] = defaultdict(int)
        failed_batch_count = 0
        failed_batch_error_types: set[str] = set()
        for user_id, speaker, messages in (
            (speaker_a_user_id, speaker_a, speaker_a_messages),
            (speaker_b_user_id, speaker_b, speaker_b_messages),
        ):
            for session_id, timestamp, batch, batch_turn_ids in self._session_batches(sample, messages, turn_ids):
                try:
                    result = self.memory.add(
                        messages=batch,
                        user_id=user_id,
                        metadata={
                            "sample_id": sample_id,
                            "speaker": speaker,
                            "session_id": session_id,
                            "timestamp": timestamp,
                        },
                        infer=self.config.infer,
                    )
                except Exception as error:
                    # A vector-side failure leaves this batch's memory state
                    # uncertain. Keep the loss local and ingest later batches.
                    failed_batch_count += 1
                    failed_batch_error_types.add(type(error).__name__)
                    batch_count += 1
                    continue
                for add_result in self._normalize_add_results(result):
                    memory_id = str(add_result.get("id", "")).strip()
                    if memory_id and batch_turn_ids:
                        self._source_map[memory_id] = [tid for tid in batch_turn_ids if tid]
                add_call_count += 1
                batch_count += 1
                total_graph_entities += self._extract_add_relations(result)
                for key, value in self._extract_graph_prepare_stats(result).items():
                    graph_prepare_stats[key] += value

        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "memory_add_call_count": add_call_count,
            "memory_add_batch_count": batch_count,
            "graph_entities_added": total_graph_entities,
            "graph_reused": self.config.graph_state_mode == "load",
            "graph_ingest_skipped": self.config.graph_state_mode == "load",
            "vector_runtime_mode": "vector_only" if self.config.graph_state_mode == "load" else "full",
            "memory_add_failed_batches": failed_batch_count,
            "memory_add_failed_batch_error_types": sorted(failed_batch_error_types),
            **self._prepare_usage_metadata(),
            **dict(graph_prepare_stats),
        }

    def _extract_results(self, search_result: Any) -> list[dict[str, Any]]:
        if isinstance(search_result, dict):
            if isinstance(search_result.get("results"), list):
                return [item for item in search_result["results"] if isinstance(item, dict)]
            return list(search_result.values()) if search_result else []
        if isinstance(search_result, list):
            return [item for item in search_result if isinstance(item, dict)]
        return []

    def _extract_graph_relations(self, search_result: Any) -> list[dict[str, str]]:
        if isinstance(search_result, list):
            return [r for r in search_result if isinstance(r, dict)]
        if isinstance(search_result, dict):
            relations = search_result.get("relations")
            if isinstance(relations, list):
                return [r for r in relations if isinstance(r, dict)]
        return []

    def _memory_text(self, item: dict[str, Any]) -> str:
        memory = item.get("memory")
        if isinstance(memory, dict):
            memory = memory.get("text") or memory.get("memory") or memory.get("data")
        if memory is None:
            memory = item.get("text") or item.get("data")
        return str(memory or "")

    def _memory_to_doc(self, item: dict[str, Any], user_id: str, index: int) -> Document:
        memory_id = str(item.get("id") or f"{user_id}:memory:{index}")
        metadata = dict(item.get("metadata") or {})
        metadata.update(
            {
                "source": "mem0_g",
                "user_id": user_id,
                "hash": item.get("hash"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
                "source_ids": self._source_map.get(memory_id, []),
            }
        )
        return Document(
            doc_id=str(item.get("id") or f"{user_id}:memory:{index}"),
            text=self._memory_text(item),
            score=float(item["score"]) if item.get("score") is not None else None,
            title=metadata.get("speaker"),
            metadata=metadata,
        )

    def _format_memories(self, items: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for item in items:
            metadata = item.get("metadata") or {}
            timestamp = metadata.get("timestamp") or item.get("created_at") or ""
            speaker = metadata.get("speaker") or ""
            memory = self._memory_text(item).strip()
            if not memory:
                continue
            if speaker and timestamp:
                lines.append(f"{speaker} at {timestamp}: {memory}")
            elif timestamp:
                lines.append(f"[{timestamp}] {memory}")
            else:
                lines.append(memory)
        return "\n".join(lines)

    def _format_graph_relations(self, relations: list[dict[str, str]]) -> str:
        lines: list[str] = []
        seen: set[tuple[str, str, str]] = set()
        for r in relations:
            src = str(r.get("source") or "").strip()
            rel = str(r.get("relationship") or "").strip()
            dst = str(r.get("destination") or r.get("target") or "").strip()
            if src and rel and dst:
                key = (src.lower(), rel.lower(), dst.lower())
                if key not in seen:
                    seen.add(key)
                    lines.append(f"{src} --[{rel}]--> {dst}")
        return "\n".join(lines)

    def _response_text(self, response: Any) -> str:
        if isinstance(response, str):
            return response
        if isinstance(response, dict) and "content" in response:
            return str(response["content"])
        return str(response)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        self._reset_graph_search_timer()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        speaker_a = str(query.metadata.get("speaker_a") or self._current_speaker_a or "speaker_a")
        speaker_b = str(query.metadata.get("speaker_b") or self._current_speaker_b or "speaker_b")
        speaker_a_user_id, speaker_b_user_id = self._user_ids(sample_id)

        search_t0 = time.perf_counter()
        speaker_a_t0 = time.perf_counter()
        speaker_a_search = self.memory.search(
            query=query.question,
            user_id=speaker_a_user_id,
            top_k=self.config.top_k,
        )
        speaker_a_search_ms = (time.perf_counter() - speaker_a_t0) * 1000.0

        speaker_a_graph_ms = 0.0
        speaker_b_graph_ms = 0.0
        if self.config.graph_state_mode == "load":
            graph_before = self._graph_search_latency_ms
            speaker_a_graph_search = self.graph_memory.graph.search(
                query.question,
                {"user_id": speaker_a_user_id},
                self.config.top_k,
            )
            speaker_a_graph_ms = self._graph_search_latency_ms - graph_before
        else:
            speaker_a_graph_search = speaker_a_search
            speaker_a_graph_ms = self._graph_search_latency_ms

        speaker_b_t0 = time.perf_counter()
        speaker_b_search = self.memory.search(
            query=query.question,
            user_id=speaker_b_user_id,
            top_k=self.config.top_k,
        )
        speaker_b_search_ms = (time.perf_counter() - speaker_b_t0) * 1000.0

        if self.config.graph_state_mode == "load":
            graph_before = self._graph_search_latency_ms
            speaker_b_graph_search = self.graph_memory.graph.search(
                query.question,
                {"user_id": speaker_b_user_id},
                self.config.top_k,
            )
            speaker_b_graph_ms = self._graph_search_latency_ms - graph_before
        else:
            speaker_b_graph_search = speaker_b_search
            speaker_b_graph_ms = self._graph_search_latency_ms - speaker_a_graph_ms
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        speaker_a_results = self._extract_results(speaker_a_search)
        speaker_b_results = self._extract_results(speaker_b_search)
        speaker_a_relations = self._extract_graph_relations(speaker_a_graph_search)
        speaker_b_relations = self._extract_graph_relations(speaker_b_graph_search)

        retrieved_docs = [
            self._memory_to_doc(item, speaker_a_user_id, index)
            for index, item in enumerate(speaker_a_results)
        ] + [
            self._memory_to_doc(item, speaker_b_user_id, index)
            for index, item in enumerate(speaker_b_results)
        ]

        prompt = self.config.prompt_template.format(
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            speaker_a_memories=self._format_memories(speaker_a_results),
            speaker_b_memories=self._format_memories(speaker_b_results),
            speaker_a_relations=self._format_graph_relations(speaker_a_relations) or "(none)",
            speaker_b_relations=self._format_graph_relations(speaker_b_relations) or "(none)",
            question=query.question,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        query_usage = self._query_usage_metadata()
        query_prompt_tokens = int(query_usage["query_llm_prompt_tokens"] or 0)
        query_completion_tokens = int(query_usage["query_llm_completion_tokens"] or 0)

        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens + query_prompt_tokens,
                "completion_tokens": response.completion_tokens + query_completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "memory_search_latency_ms": search_ms,
                "graph_search_latency_ms": self._graph_search_latency_ms,
                "speaker_a_search_latency_ms": speaker_a_search_ms,
                "speaker_b_search_latency_ms": speaker_b_search_ms,
                "speaker_a_graph_search_latency_ms": speaker_a_graph_ms,
                "speaker_b_graph_search_latency_ms": speaker_b_graph_ms,
                "graph_reused": self.config.graph_state_mode == "load",
                "graph_ingest_skipped": self.config.graph_state_mode == "load",
                "n_speaker_a_memories": len(speaker_a_results),
                "n_speaker_b_memories": len(speaker_b_results),
                "n_graph_relations": len(speaker_a_relations) + len(speaker_b_relations),
                "speaker_a_graph_relations": len(speaker_a_relations),
                "speaker_b_graph_relations": len(speaker_b_relations),
                "speaker_a_user_id": speaker_a_user_id,
                "speaker_b_user_id": speaker_b_user_id,
                **query_usage,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=self._response_text(response.text)), trace
