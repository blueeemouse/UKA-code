"""MAGMA conversation-memory adapter.

The upstream repository calls its core implementation ``TRG``.  This adapter
keeps its multi-stage QueryEngine intact while fitting it into Arena's
sample-local ``prepare_sample`` / ``answer`` lifecycle.
"""

from __future__ import annotations

import asyncio
import importlib
import hashlib
import json
import re
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from .amem import _OpenAICompatibleJSONController
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    format_document_qa_context,
    render_ingest_document,
)


@dataclass
class MAGMAConfig:
    memory_dir: str
    source_path: str = "third_party/magma"
    method_name: str = "magma"
    top_k: int = 10
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8010/v1"
    memory_llm_extra_body: dict[str, Any] | None = None
    memory_llm_temperature: float = 0.0
    memory_llm_max_tokens: int = 1024
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str | None = None
    use_enhanced_answer_prompt: bool = True
    memory_snapshot_mode: str = "off"  # off | save | load
    memory_snapshot_dir: str | None = None
    enable_async: bool = False


class MAGMAMemoryMethod(RAGMethod):
    name = "magma"
    requires_corpus_index = False

    def __init__(self, config: MAGMAConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self.runtime: Any | None = None
        self.query_engine: Any | None = None
        self._modules: dict[str, Any] | None = None
        self._node_source_map: dict[str, list[str]] = {}
        self._keyword_index: dict[str, set[str]] = {}
        self._current_sample_id: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}

    def _import_modules(self) -> dict[str, Any]:
        if self._modules is not None:
            return self._modules
        source = Path(self.config.source_path)
        if not source.is_absolute():
            source = Path.cwd() / source
        if not source.is_dir():
            raise FileNotFoundError(f"MAGMA source_path does not exist: {source}")
        root = str(source.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        # Import only MAGMA runtime modules. Its package __init__ also imports
        # benchmark/judge helpers with unrelated optional dependencies and
        # import-time clients; those are not part of the adapter runtime.
        package_name = "_magma_upstream_memory"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(source.resolve() / "memory")]
            package.__package__ = package_name
            sys.modules[package_name] = package
        self._modules = {
            "trg": importlib.import_module(f"{package_name}.trg_memory"),
            "query": importlib.import_module(f"{package_name}.query_engine"),
            "builder": importlib.import_module(f"{package_name}.memory_builder"),
            "formatter": importlib.import_module(f"{package_name}.answer_formatter"),
        }
        return self._modules

    def _create_runtime(self) -> Any:
        modules = self._import_modules()
        runtime = modules["trg"].TemporalResonanceGraphMemory(
            encoder_model=self.config.memory_embedding_model,
            embedding_model="minilm",
            llm_backend=None,
            persist_dir=self.config.memory_dir,
            enable_async=self.config.enable_async,
        )
        controller = _OpenAICompatibleJSONController(
            model=self.config.memory_llm_model,
            api_key=self.config.memory_llm_api_key,
            base_url=self.config.memory_llm_base_url,
            extra_body=self.config.memory_llm_extra_body,
            temperature=self.config.memory_llm_temperature,
            max_tokens=self.config.memory_llm_max_tokens,
        )
        runtime.llm_controller = SimpleNamespace(llm=controller)
        return runtime

    @staticmethod
    def _source_ids(sample: Sample, turn: dict[str, Any], index: int) -> list[str]:
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}
        values: list[str] = []
        for key in ("source_ids", "supporting_doc_ids", "evidence"):
            value = metadata.get(key) or turn.get(key)
            if isinstance(value, list):
                values.extend(str(item) for item in value)
            elif value:
                values.append(str(value))
        dataset = str(sample.metadata.get("dataset") or "")
        if dataset == "longmemeval":
            values.append(str(turn.get("session_id") or "session"))
        else:
            values.append(str(turn.get("turn_id") or f"{turn.get('session_id') or 'session'}:{index}"))
        return list(dict.fromkeys(values))

    @staticmethod
    def _timestamp(value: Any, index: int = 0) -> str:
        """Adapt timestamps to MAGMA parser formats without inventing values."""
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d %H:%M:%S")
        if value:
            with suppress(ValueError, TypeError):
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                # MAGMA accepts this standard form but not ISO's `T` separator.
                return parsed.strftime("%Y-%m-%d %H:%M:%S")
            # Keep LoCoMo's native "1:56 pm on 8 May, 2023" form intact;
            # TemporalParser has a dedicated parser for it.
            return str(value)
        return ""

    @staticmethod
    def _native_session_id(value: Any) -> int | str:
        text = str(value or "session")
        match = re.fullmatch(r"session[_-]?(\d+)", text, flags=re.IGNORECASE)
        return int(match.group(1)) if match else text

    def _to_magma_sample(self, sample: Sample) -> tuple[Any, dict[tuple[str, str], list[str]]]:
        """Adapt Arena records to MAGMA's LoCoMo-shaped builder input."""
        self._import_modules()
        session_turns: dict[int | str, list[Any]] = {}
        session_dates: dict[int | str, str] = {}
        turn_sources: dict[tuple[str, str], list[str]] = {}

        for index, raw_turn in enumerate(sample.conversation_turns):
            content = str(raw_turn.get("content") or "").strip()
            if not content:
                continue
            raw_session_id = str(raw_turn.get("session_id") or "session")
            session_id = self._native_session_id(raw_session_id)
            dia_id = str(raw_turn.get("turn_id") or index)
            speaker = str(raw_turn.get("speaker") or raw_turn.get("role") or "Unknown")
            session_turns.setdefault(session_id, []).append(SimpleNamespace(speaker=speaker, dia_id=dia_id, text=content))
            if session_id not in session_dates:
                session_dates[session_id] = self._timestamp(raw_turn.get("timestamp"))
            turn_sources[(str(session_id), dia_id)] = self._source_ids(sample, raw_turn, index)

        sessions = {
            session_id: SimpleNamespace(session_id=session_id, date_time=session_dates[session_id], turns=turns)
            for session_id, turns in session_turns.items()
        }
        speaker_names = list(dict.fromkeys(
            str(turn.get("speaker") or turn.get("role") or "Unknown")
            for turn in sample.conversation_turns if turn.get("content")
        ))
        summaries = sample.metadata.get("session_summary") or {}
        if not isinstance(summaries, dict):
            summaries = {}
        native_summaries: dict[str, str] = {}
        for session_id, raw_id in ((sid, str(sid)) for sid in sessions):
            candidates = (f"session_{raw_id}_summary", f"session_{raw_id}")
            summary = next((summaries[key] for key in candidates if summaries.get(key)), "")
            if summary:
                native_summaries[f"session_{raw_id}_summary"] = str(summary)

        magma_sample = SimpleNamespace(
            sample_id=str(sample.sample_id or sample.qid),
            qa=[],
            conversation=SimpleNamespace(
                speaker_a=speaker_names[0] if speaker_names else "Unknown",
                speaker_b=speaker_names[1] if len(speaker_names) > 1 else "Unknown",
                sessions=sessions,
            ),
            event_summary=SimpleNamespace(events={}),
            observation=SimpleNamespace(observations={}),
            session_summary=native_summaries,
        )
        return magma_sample, turn_sources

    def _create_builder(self, turn_sources: dict[tuple[str, str], list[str]]) -> Any:
        modules = self._import_modules()
        builder = modules["builder"].MemoryBuilder(
            cache_dir=self.config.memory_dir,
            llm_model=self.config.memory_llm_model,
            use_episodes=False,
            embedding_model="minilm",
            trg=self.runtime,
            llm_controller=self.runtime.llm_controller,
            encoder_model=self.config.memory_embedding_model,
        )
        self.runtime.llm_controller = builder.llm_controller
        self._turn_sources = turn_sources
        return builder

    def _map_built_nodes_to_sources(self) -> None:
        self._node_source_map = {}
        for node_id, node in getattr(self.runtime.graph_db, "nodes", {}).items():
            attrs = getattr(node, "attributes", {}) or {}
            if not isinstance(attrs, dict) or "dia_id" not in attrs:
                continue
            key = (str(attrs.get("session_id", "")), str(attrs["dia_id"]))
            self._node_source_map[str(node_id)] = list(getattr(self, "_turn_sources", {}).get(key, []))

    @staticmethod
    def _snapshot_fingerprint(sample: Sample) -> str:
        payload = {"sample_id": sample.sample_id or sample.qid, "turns": sample.conversation_turns,
                   "session_summary": sample.metadata.get("session_summary"),
                   "context_docs": [{"id": d.doc_id, "text": d.text} for d in sample.context_docs]}
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()

    def _snapshot_path(self, sample: Sample) -> Path:
        if not self.config.memory_snapshot_dir:
            raise ValueError("memory_snapshot_dir is required when snapshot mode is save or load")
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", str(sample.sample_id or sample.qid))[:100]
        return Path(self.config.memory_snapshot_dir) / f"{safe_id}__{self._snapshot_fingerprint(sample)[:16]}"

    def _save_snapshot(self, sample: Sample) -> None:
        path = self._snapshot_path(sample)
        path.mkdir(parents=True, exist_ok=True)
        self.runtime.save(str(path))
        (path / "arena_snapshot.json").write_text(json.dumps({
            "format_version": 1, "input_fingerprint": self._snapshot_fingerprint(sample),
            "embedding_model": self.config.memory_embedding_model,
            "node_source_map": self._node_source_map,
            "keyword_index": {key: sorted(value) for key, value in self._keyword_index.items()},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        self._last_prepare_stats.update({"memory_snapshot_mode": "save", "memory_snapshot_path": str(path)})

    def _load_snapshot(self, sample: Sample) -> None:
        path = self._snapshot_path(sample)
        metadata_path = path / "arena_snapshot.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"MAGMA snapshot not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format_version") != 1 or metadata.get("input_fingerprint") != self._snapshot_fingerprint(sample):
            raise RuntimeError(f"MAGMA snapshot does not match input sample: {path}")
        if metadata.get("embedding_model") != self.config.memory_embedding_model:
            raise RuntimeError("MAGMA snapshot embedding model does not match requested configuration")
        self.runtime = self._create_runtime()
        self.runtime.load(str(path))
        self._node_source_map = {str(k): [str(v) for v in values] for k, values in metadata.get("node_source_map", {}).items()}
        self._keyword_index = {str(k): set(values) for k, values in metadata.get("keyword_index", {}).items()}
        adapter_policy = self._apply_runtime_adapter_policy()
        self._current_sample_id = sample.sample_id or sample.qid
        self.query_engine = self._import_modules()["query"].QueryEngine(self.runtime, self._keyword_index)
        self._last_prepare_stats = {"prepare_latency_ms": 0.0, "memory_add_count": 0,
            "n_memories": len(self._node_source_map), "memory_llm_prompt_tokens": 0,
            "memory_llm_completion_tokens": 0, "memory_llm_total_tokens": 0,
            "memory_snapshot_mode": "load", "memory_snapshot_path": str(path),
            **adapter_policy}

    def _apply_runtime_adapter_policy(self) -> dict[str, Any]:
        """Apply method-specific runtime adaptations after build or snapshot load."""
        return {}

    def prepare_sample(self, sample: Sample) -> None:
        mode = "off" if self.config.memory_snapshot_mode is False else str(self.config.memory_snapshot_mode).lower()
        if mode == "load":
            self._load_snapshot(sample)
            return
        if mode not in {"off", "save"}:
            raise ValueError(f"Unsupported MAGMA memory_snapshot_mode: {self.config.memory_snapshot_mode!r}")
        started = time.perf_counter()
        self._node_source_map = {}
        self._current_sample_id = sample.sample_id or sample.qid
        magma_sample, turn_sources = self._to_magma_sample(sample)
        self.runtime = self._create_runtime()
        builder = self._create_builder(turn_sources)
        if self.config.enable_async:
            async def build_and_drain_async_tasks() -> dict[str, Any]:
                stats = builder.build_memory(magma_sample)
                await self.runtime.wait_for_async_tasks()
                return stats

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                build_stats = asyncio.run(build_and_drain_async_tasks())
            else:
                raise RuntimeError(
                    "MAGMA enable_async requires prepare_sample() to run outside an active event loop"
                )
        else:
            build_stats = builder.build_memory(magma_sample)
        self._map_built_nodes_to_sources()
        adapter_policy = self._apply_runtime_adapter_policy()
        modules = self._import_modules()
        self._keyword_index = builder.node_index
        self.query_engine = modules["query"].QueryEngine(self.runtime, self._keyword_index)
        controller = builder.llm_controller.llm
        prompt_tokens = int(getattr(controller, "prompt_tokens", 0))
        completion_tokens = int(getattr(controller, "completion_tokens", 0))
        call_count = int(getattr(controller, "call_count", 0))
        usage_call_count = int(getattr(controller, "usage_call_count", 0))
        llm_latency_ms = float(getattr(controller, "latency_ms", 0.0))
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - started) * 1000.0,
            "memory_add_count": int(build_stats.get("events_added", 0)), "n_memories": int(build_stats.get("events_added", 0)),
            "memory_llm_prompt_tokens": prompt_tokens,
            "memory_llm_completion_tokens": completion_tokens,
            "memory_llm_total_tokens": prompt_tokens + completion_tokens,
            "prepare_token_usage_available": usage_call_count > 0,
            "prepare_llm_call_count": call_count,
            "prepare_llm_latency_ms": llm_latency_ms,
            "prepare_llm_prompt_tokens": prompt_tokens,
            "prepare_llm_completion_tokens": completion_tokens,
            "prepare_llm_total_tokens": prompt_tokens + completion_tokens,
            "link_stats": build_stats.get("link_breakdown", {}),
            "enable_async": bool(self.config.enable_async),
            "causal_inferences": int(getattr(self.runtime, "stats", {}).get("causal_inferences", 0)),
            "async_tasks_remaining": len(getattr(self.runtime, "async_tasks", [])),
            **adapter_policy,
        }
        if mode == "save":
            self._save_snapshot(sample)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.query_engine is None:
            raise RuntimeError("MAGMA is not prepared. Call prepare_sample first.")
        started = time.perf_counter()
        context, upstream_context = self.query_engine.query(query.question, top_k=self.config.top_k)
        docs: list[Document] = []
        for node in context.anchor_nodes:
            node_id = str(node.node_id)
            text = str(getattr(node, "content_narrative", "") or getattr(node, "summary", ""))
            docs.append(Document(doc_id=node_id, text=text, title="magma_event", metadata={"source": "magma", "source_ids": self._node_source_map.get(node_id, []), "timestamp": str(getattr(node, "timestamp", ""))}))
        evidence = upstream_context or "\n\n".join(document.text for document in docs)
        formatter = self._import_modules()["formatter"].AnswerFormatter()
        if self.config.prompt_template is None:
            category = query.metadata.get("category")
            category = int(category) if category is not None and str(category).isdigit() else None
            prompt = formatter.build_qa_prompt(
                evidence, query.question,
                use_enhanced=self.config.use_enhanced_answer_prompt,
                category=category,
            )
        else:
            prompt = self.config.prompt_template.format(context=evidence, question=query.question)
        response = self.answer_llm.complete(prompt, max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature)
        answer_text = formatter.extract_answer(response.text, query.question)
        return Answer(text=answer_text, metadata={"method": self.name}), Trace(
            retrieved_docs=docs, prompt=prompt, raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - started) * 1000.0,
            reasoning_steps=[f"MAGMA selected {len(docs)} final event nodes"],
            extra={"method_family": "magma", "query_metadata": getattr(context, "metadata", {}), "source_id_groups": [doc.metadata["source_ids"] for doc in docs if doc.metadata["source_ids"]]},
        )


@dataclass
class MAGMADocumentQAConfig(MAGMAConfig):
    """Configuration for QA over document corpora rather than conversations."""

    top_k: int = 5
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    prompt_template: str | None = DOCUMENT_QA_ANSWER_PROMPT


class MAGMADocumentQAMethod(MAGMAMemoryMethod):
    """MAGMA over context_docs, keeping document QA separate from memory QA."""

    name = "magma_docqa"

    def __init__(self, config: MAGMADocumentQAConfig, answer_llm: LLMClient):
        super().__init__(config, answer_llm)

    def _apply_runtime_adapter_policy(self) -> dict[str, Any]:
        """Remove chat-session and synthetic wall-clock semantics from DocQA.

        MAGMA needs session groupings while building its graph, so the adapter
        supplies one per source document. They are build-time structure only:
        QA documents are not chat sessions, and this document-QA protocol does
        not define event timestamps for MAGMA's temporal-memory mechanisms.
        """
        graph_db = getattr(self.runtime, "graph_db", None)
        nodes = getattr(graph_db, "nodes", {})
        links = getattr(graph_db, "links", {})
        if not isinstance(nodes, dict):
            return {"docqa_adapter_policy": {"session_signals_removed": 0, "synthetic_temporal_signals_removed": 0}}

        removed_session_nodes = 0
        delete_node = getattr(graph_db, "delete_node", None)
        if callable(delete_node):
            for node_id, node in list(nodes.items()):
                node_type = str(getattr(node, "node_type", "")).upper()
                if "SESSION" in node_type:
                    delete_node(node_id)
                    removed_session_nodes += 1

        removed_temporal_links = 0
        delete_link = getattr(graph_db, "delete_link", None)
        if isinstance(links, dict) and callable(delete_link):
            for link_id, link in list(links.items()):
                properties = getattr(link, "properties", {}) or {}
                if properties.get("sub_type") == "TEMPORALLY_CLOSE":
                    delete_link(link_id)
                    removed_temporal_links += 1

        cleared_timestamps = 0
        for node_id, node in list(nodes.items()):
            attributes = getattr(node, "attributes", None)
            if not isinstance(attributes, dict) or "dia_id" not in attributes:
                continue
            attributes.pop("session_id", None)
            # Date mentions remain in the original node text. Parsed date
            # metadata is discarded because relative dates may have been
            # resolved against now().
            attributes.pop("dates_mentioned", None)
            if getattr(node, "timestamp", None) is not None:
                updater = getattr(graph_db, "update_node", None)
                if callable(updater):
                    updater(node_id, {"attributes": attributes, "timestamp": None})
                else:
                    node.timestamp = None
                cleared_timestamps += 1

        return {
            "docqa_adapter_policy": {
                "session_nodes_removed": removed_session_nodes,
                "temporal_proximity_links_removed": removed_temporal_links,
                "event_timestamps_cleared": cleared_timestamps,
                "sequence_and_context_links_preserved": True,
            }
        }

    def prepare_sample(self, sample: Sample) -> None:
        # A document is represented as a neutral source turn for the upstream
        # builder; no speaker or source date is invented. Missing dates are
        # deliberately passed through as empty for MAGMA's native fallback.
        # MAGMA needs a grouping key during graph construction. This ID is
        # build-time structure only; _apply_runtime_adapter_policy removes
        # session nodes/attributes before any QA retrieval or reranking.
        turns = [
            {
                "speaker": "Document",
                "role": "document",
                "content": render_ingest_document(document),
                "session_id": f"document_{index}",
                "turn_id": document.doc_id,
                "timestamp": document.metadata.get("timestamp"),
                "metadata": {**document.metadata, "source_ids": [document.doc_id]},
            }
            for index, document in enumerate(sample.context_docs)
            if document.text.strip()
        ]
        adapted = Sample(
            qid=sample.qid,
            sample_id=sample.sample_id or sample.qid,
            question=sample.question,
            answers=list(sample.answers),
            supporting_doc_ids=list(sample.supporting_doc_ids),
            context_docs=list(sample.context_docs),
            metadata={**sample.metadata, "dataset": "magma_document_qa"},
            conversation_turns=turns,
        )
        self._docqa_original_sample = sample
        super().prepare_sample(adapted)
        self._last_prepare_stats.update({"input_mode": "document_qa"})

    def prepare_corpus(self, corpus_sample: Sample) -> None:
        """Build once from a corpus-scoped QA sample for shared-corpus benches."""
        self.prepare_sample(corpus_sample)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.query_engine is None:
            raise RuntimeError("MAGMA is not prepared. Call prepare_sample first.")
        started = time.perf_counter()
        context_result, _upstream_context = self.query_engine.query(query.question, top_k=self.config.top_k)
        docs: list[Document] = []
        for node in context_result.anchor_nodes:
            node_id = str(node.node_id)
            source_ids = self._node_source_map.get(node_id, [])
            docs.append(Document(
                doc_id=node_id,
                text=str(getattr(node, "content_narrative", "") or getattr(node, "summary", "")),
                title=source_ids[0] if source_ids else node_id,
                metadata={"source": "magma", "source_ids": source_ids,
                          "timestamp": str(getattr(node, "timestamp", ""))},
            ))
        context = format_document_qa_context(docs) or "No retrieved documents."
        prompt_template = self.config.prompt_template or DOCUMENT_QA_ANSWER_PROMPT
        prompt = prompt_template.format(context=context, question=query.question)
        response = self.answer_llm.complete(
            prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        return Answer(text=response.text.strip(), metadata={"method": self.name}), Trace(
            retrieved_docs=docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - started) * 1000.0,
            reasoning_steps=[f"MAGMA selected {len(docs)} final document-derived memory nodes"],
            extra={"method_family": "magma", "input_mode": "document_qa",
                   "query_metadata": getattr(context_result, "metadata", {}),
                   "source_id_groups": [doc.metadata["source_ids"] for doc in docs if doc.metadata["source_ids"]]},
        )
