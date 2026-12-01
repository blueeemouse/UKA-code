"""RAPTOR adapter using the official third-party tree implementation."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import logging
import os
import sys
import threading
import time
import types
import tempfile
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_RAPTOR_SOURCE = str(Path(__file__).resolve().parents[4] / "vendor" / "raptor")
DEFAULT_RAPTOR_CACHE_ROOT = "/raid5/zhiyangli/LLM-KnowledgeArena-Results/raptor_cache"
DEFAULT_NUMBA_CACHE = f"{DEFAULT_RAPTOR_CACHE_ROOT}/numba"
FALLBACK_NUMBA_CACHE = "/tmp/raptor_numba_cache"
DEFAULT_TIKTOKEN_CACHE = f"{DEFAULT_RAPTOR_CACHE_ROOT}/tiktoken"
DEFAULT_TREE_CACHE = f"{DEFAULT_RAPTOR_CACHE_ROOT}/trees"
LOGGER = logging.getLogger(__name__)

SUMMARY_SYSTEM = "You summarize evidence for question answering."
SUMMARY_TEMPLATE = (
    "Write a concise factual summary preserving names, dates, entities, and relationships.\n\n"
    "Context:\n{context}"
)
QA_SYSTEM = "Answer the question using only the provided context. Return the answer directly and keep it concise."
QA_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}\nAnswer:"


@dataclass
class RAPTORConfig:
    method_name: str = "raptor"
    source_path: str = DEFAULT_RAPTOR_SOURCE
    numba_cache_dir: str | None = DEFAULT_NUMBA_CACHE
    tiktoken_cache_dir: str | None = DEFAULT_TIKTOKEN_CACHE
    tree_cache_dir: str | None = DEFAULT_TREE_CACHE
    cache_namespace: str | None = None
    rebuild_trees: bool = False
    embedding_model_id: str | None = None
    hf_home: str | None = "/raid5/zhiyangli/model/huggingface-cache"
    # Query top_k=0 is the main runner's convention: the adapter expands it to
    # all tree nodes before calling the upstream retriever.
    top_k: int = 0
    # This budget is only for RAPTOR retrieval context construction.
    retrieval_max_tokens: int = 2000
    tree_top_k: int = 5
    answer_max_tokens: int = 128
    summary_max_tokens: int = 100
    tree_max_tokens: int = 100
    tree_num_layers: int = 5
    tree_threshold: float = 0.5
    collapse_tree: bool = True
    leaf_only: bool = False
    temperature: float = 0.0
    preselect_top_docs: int | None = None
    embedding_batch_size: int = 32
    # Keep answer prompting configurable so QA adapters can reproduce the
    # original/main-branch RAPTOR reader without changing the default memory
    # benchmark prompt.
    qa_system_prompt: str = QA_SYSTEM
    qa_prompt_template: str = QA_TEMPLATE
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAPTORSourceReadConfig(RAPTORConfig):
    """I03: retrieve summaries with RAPTOR, then read descendant leaves."""

    method_name: str = "raptor_i03_source_read"


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_call_count: int = 0
    llm_latency_ms: float = 0.0

    def add(self, response: Any, *, latency_ms: float = 0.0) -> None:
        self.prompt_tokens += int(getattr(response, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(response, "completion_tokens", 0) or 0)
        self.llm_call_count += 1
        self.llm_latency_ms += latency_ms

    def snapshot(self) -> tuple[int, int]:
        return self.prompt_tokens, self.completion_tokens

    def delta(self, before: tuple[int, int]) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens - before[0],
            "completion_tokens": self.completion_tokens - before[1],
        }


def _resolve_path(value: str | None, default: str) -> Path:
    path = Path(value or default)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[4]
        path = project_root / path
    return path.resolve()


def _source_fingerprint(source_root: Path) -> str:
    """Hash Python sources so a serialized tree cannot outlive its builder code."""
    digest = hashlib.sha256()
    for source_file in sorted(source_root.rglob("*.py")):
        digest.update(str(source_file.relative_to(source_root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_vendored_source(source_root: Path) -> None:
    manifest_path = source_root / "UPSTREAM.json"
    if not manifest_path.exists():
        raise RuntimeError(f"RAPTOR source is missing provenance manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_hashes = manifest["sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Invalid RAPTOR provenance manifest: {manifest_path}") from exc
    if not isinstance(expected_hashes, dict):
        raise RuntimeError(f"Invalid RAPTOR hash map in {manifest_path}")
    for relative_path, expected in expected_hashes.items():
        source_file = source_root / str(relative_path)
        if not source_file.is_file():
            raise RuntimeError(f"RAPTOR vendored file is missing: {source_file}")
        actual = hashlib.sha256(source_file.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(
                f"RAPTOR vendored file hash mismatch: {source_file} "
                f"(expected {expected}, got {actual})"
            )


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("numpy", "numba", "umap-learn", "scikit-learn", "tiktoken"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _safe_cache_component(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "-" for char in value)[:100]


def _install_faiss_stub() -> None:
    try:
        __import__("faiss")
        return
    except ModuleNotFoundError:
        pass

    faiss_stub = types.ModuleType("faiss")

    class MissingFaiss:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("faiss is required when RAPTOR FaissRetriever is used")

    faiss_stub.IndexFlatIP = MissingFaiss
    faiss_stub.__spec__ = ModuleSpec("faiss", loader=None)
    sys.modules["faiss"] = faiss_stub


def _load_raptor_api(
    source_path: str,
    numba_cache_dir: str | None,
    tiktoken_cache_dir: str | None,
) -> dict[str, Any]:
    if numba_cache_dir:
        cache_path = _resolve_path(numba_cache_dir, DEFAULT_NUMBA_CACHE)
        selected_cache_path = None
        for candidate in (cache_path, Path(FALLBACK_NUMBA_CACHE)):
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=candidate, prefix=".write-test-", delete=True):
                    pass
            except OSError:
                continue
            selected_cache_path = candidate
            break
        if selected_cache_path is None:
            raise RuntimeError(
                f"No writable Numba cache directory: requested={cache_path}, "
                f"fallback={FALLBACK_NUMBA_CACHE}"
            )
        if selected_cache_path != cache_path:
            LOGGER.warning(
                "Requested Numba cache %s is not writable; using fallback %s",
                cache_path,
                selected_cache_path,
            )
        os.environ["NUMBA_CACHE_DIR"] = str(selected_cache_path)
    if tiktoken_cache_dir:
        tiktoken_path = _resolve_path(tiktoken_cache_dir, DEFAULT_TIKTOKEN_CACHE)
        tiktoken_path.mkdir(parents=True, exist_ok=True)
        os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_path)

    source_root = _resolve_path(source_path, DEFAULT_RAPTOR_SOURCE)
    _validate_vendored_source(source_root)
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    _install_faiss_stub()
    from raptor import (  # type: ignore[import-not-found]
        BaseEmbeddingModel,
        BaseQAModel,
        BaseSummarizationModel,
        RetrievalAugmentation,
        RetrievalAugmentationConfig,
    )

    return {
        "BaseEmbeddingModel": BaseEmbeddingModel,
        "BaseQAModel": BaseQAModel,
        "BaseSummarizationModel": BaseSummarizationModel,
        "RetrievalAugmentation": RetrievalAugmentation,
        "RetrievalAugmentationConfig": RetrievalAugmentationConfig,
        "source_root": str(source_root),
    }


def _encode_one(embedding_model: Any, text: str) -> np.ndarray:
    encoded = embedding_model.encode([text])
    array = np.asarray(encoded, dtype=np.float32)
    if array.ndim == 1:
        vector = array
    elif array.ndim == 2 and array.shape[0] == 1:
        vector = array[0]
    else:
        raise ValueError("RAPTOR embedding model must return one embedding for one text")
    if not np.isfinite(vector).all():
        raise ValueError("RAPTOR embedding model returned non-finite values")
    if float(np.linalg.norm(vector)) == 0.0:
        raise ValueError("RAPTOR embedding model returned a zero vector")
    return vector


def _selected_docs(
    sample: Sample,
    embedding_model: Any,
    top_n: int | None,
    embedding_lock: threading.Lock | None = None,
) -> tuple[list[Document], dict[str, Any]]:
    docs = list(sample.context_docs)
    if top_n is None or top_n <= 0:
        return docs, {"enabled": False, "reason": "disabled", "selected_doc_ids": [d.doc_id for d in docs]}
    if len(docs) <= top_n:
        return docs, {
            "enabled": True,
            "reason": "document_count_at_most_limit",
            "requested_top_docs": top_n,
            "selected_doc_ids": [d.doc_id for d in docs],
        }
    if not sample.question.strip():
        return docs, {
            "enabled": True,
            "reason": "sample_question_empty",
            "requested_top_docs": top_n,
            "selected_doc_ids": [d.doc_id for d in docs],
        }

    def encode(text: str) -> np.ndarray:
        if embedding_lock is None:
            return _encode_one(embedding_model, text)
        with embedding_lock:
            return _encode_one(embedding_model, text)

    query_embedding = encode(sample.question)
    doc_embeddings = np.asarray(
        [encode(f"{doc.title}: {doc.text}" if doc.title else doc.text) for doc in docs],
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_embedding) + 1e-12
    doc_norms = np.linalg.norm(doc_embeddings, axis=1) + 1e-12
    scores = (doc_embeddings @ query_embedding) / (doc_norms * query_norm)
    ranked = sorted(range(len(docs)), key=lambda index: (-float(scores[index]), index))
    selected_indices = sorted(ranked[:top_n])
    selected = [docs[index] for index in selected_indices]
    return selected, {
        "enabled": True,
        "reason": "sample_level_embedding_similarity",
        "requested_top_docs": top_n,
        "selected_doc_ids": [doc.doc_id for doc in selected],
        "selected_scores": {docs[index].doc_id: float(scores[index]) for index in selected_indices},
    }


def _sample_text(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        text = str(doc.text).strip()
        if not text:
            continue
        title = f"{doc.title}: " if doc.title else ""
        parts.append(f"{title}{text}")
    return "\n\n".join(parts)


class RAPTOR(RAGMethod):
    """Sample-local RAPTOR tree with framework LLM and embedding adapters."""

    name = "raptor"
    requires_corpus_index = False

    def __init__(
        self,
        embedding_model: Any,
        answer_llm: LLMClient,
        config: RAPTORConfig | None = None,
        summary_llm: LLMClient | None = None,
    ):
        self.embedding_model = embedding_model
        self.answer_llm = answer_llm
        self.summary_llm = summary_llm or answer_llm
        self.config = config or RAPTORConfig()
        self._ra: Any = None
        self._sample: Sample | None = None
        self._docs: list[Document] = []
        self._usage = _Usage()
        self._tree_usage = (0, 0)
        self._tree_llm_call_count = 0
        self._tree_llm_latency_ms = 0.0
        self._prepare_meta: dict[str, Any] = {}
        self._qa_model: Any = None
        self._embedding_lock = threading.Lock()

    def _build_wrappers(self, api: dict[str, Any]) -> tuple[Any, Any]:
        usage = self._usage
        answer_llm = self.answer_llm
        summary_llm = self.summary_llm
        BaseQAModel = api["BaseQAModel"]
        BaseSummarizationModel = api["BaseSummarizationModel"]
        BaseEmbeddingModel = api["BaseEmbeddingModel"]

        class FrameworkEmbeddingModel(BaseEmbeddingModel):
            def create_embedding(self, text: str) -> list[float]:
                with self_embedding_lock:
                    return _encode_one(self_embedding_model, str(text)).tolist()

        class FrameworkSummarizationModel(BaseSummarizationModel):
            def __init__(self) -> None:
                self.last_prompt: str | None = None

            def summarize(self, context: str, max_tokens: int = 150) -> str:
                prompt = SUMMARY_TEMPLATE.format(context=context)
                self.last_prompt = prompt
                started = time.perf_counter()
                response = summary_llm.complete(
                    prompt,
                    system=SUMMARY_SYSTEM,
                    max_tokens=max_tokens,
                    temperature=self_config.temperature,
                )
                usage.add(response, latency_ms=(time.perf_counter() - started) * 1000.0)
                return response.text.strip()

        class FrameworkQAModel(BaseQAModel):
            def __init__(self) -> None:
                self.last_prompt: str | None = None
                self.last_response: str = ""

            def answer_question(
                self,
                context: str,
                question: str,
                max_tokens: int | None = None,
                stop_sequence: str | None = None,
            ) -> str:
                prompt = self_config.qa_prompt_template.format(context=context, question=question)
                self.last_prompt = prompt
                started = time.perf_counter()
                response = answer_llm.complete(
                    prompt,
                    system=self_config.qa_system_prompt,
                    max_tokens=self_config.answer_max_tokens,
                    temperature=self_config.temperature,
                    stop=[stop_sequence] if stop_sequence else None,
                )
                usage.add(response, latency_ms=(time.perf_counter() - started) * 1000.0)
                self.last_response = response.text.strip()
                return self.last_response

        self_embedding_model = self.embedding_model
        self_embedding_lock = self._embedding_lock
        self_config = self.config
        embedding = FrameworkEmbeddingModel()
        summarizer = FrameworkSummarizationModel()
        qa_model = FrameworkQAModel()
        # Keep the local aliases alive for the dynamically defined classes.
        _ = BaseEmbeddingModel
        return embedding, summarizer, qa_model

    def _make_config(self, api: dict[str, Any], embedding: Any, summarizer: Any, qa_model: Any) -> Any:
        config_class = api["RetrievalAugmentationConfig"]
        leaf_only = self.config.leaf_only
        return config_class(
            qa_model=qa_model,
            summarization_model=summarizer,
            embedding_model=embedding,
            tr_top_k=self.config.top_k or self.config.tree_top_k,
            tr_num_layers=1 if leaf_only else None,
            tr_start_layer=0 if leaf_only else None,
            tb_top_k=self.config.tree_top_k,
            tb_max_tokens=max(self.config.tree_max_tokens, 4096) if leaf_only else self.config.tree_max_tokens,
            tb_num_layers=1 if leaf_only else self.config.tree_num_layers,
            tb_threshold=self.config.tree_threshold,
            tb_summarization_length=self.config.summary_max_tokens,
        )

    def _tree_cache_identity(self, api: dict[str, Any]) -> dict[str, Any]:
        source_root = Path(api["source_root"])
        return {
            "format_version": 4,
            "implementation": "raptor-author-7da1d48-memory-adapter",
            "source_path": str(source_root),
            "source_fingerprint": _source_fingerprint(source_root),
            "embedding_model": self.config.embedding_model_id
            or f"{type(self.embedding_model).__module__}.{type(self.embedding_model).__qualname__}",
            "summary_llm_model": getattr(self.summary_llm, "model", None),
            "reduction_dimension": 10,
            "clustering_threshold": 0.1,
            "dependency_versions": _dependency_versions(),
            "tree_max_tokens": (
                max(self.config.tree_max_tokens, 4096)
                if self.config.leaf_only
                else self.config.tree_max_tokens
            ),
            "tree_num_layers": 1 if self.config.leaf_only else self.config.tree_num_layers,
            "tree_threshold": self.config.tree_threshold,
            "tree_top_k": self.config.tree_top_k,
            "random_seed": 42,
            "summary_max_tokens": self.config.summary_max_tokens,
            "leaf_only": self.config.leaf_only,
        }

    def _tree_cache_paths(
        self, sample: Sample, context_text: str, identity: dict[str, Any]
    ) -> tuple[Path, Path, str] | None:
        if not self.config.tree_cache_dir:
            return None
        payload = {"tree_config": identity, "context": context_text}
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        cache_dir = _resolve_path(self.config.tree_cache_dir, ".raptor_tree_cache")
        if self.config.cache_namespace:
            cache_dir = cache_dir / _safe_cache_component(self.config.cache_namespace)
        stem = f"{_safe_cache_component(sample.sample_id or sample.qid)}__{digest[:16]}"
        return cache_dir / f"{stem}.pkl", cache_dir / f"{stem}.json", digest


    @staticmethod
    def _read_cache_metadata(metadata_path: Path) -> dict[str, Any]:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError(f"RAPTOR cache metadata must be an object: {metadata_path}")
        return payload

    def _prepare_metadata(
        self,
        *,
        sample: Sample,
        docs: list[Document],
        preselect_meta: dict[str, Any],
        api: dict[str, Any],
        started: float,
        tree_cache_hit: bool,
        tree_cache_path: Path | None,
        tree_cache_digest: str | None,
        tree_load_latency_ms: float,
        tree_original_build: dict[str, Any] | None,
    ) -> dict[str, Any]:
        tree = getattr(self._ra, "tree", None)
        return {
            "sample_id": sample.sample_id or sample.qid,
            "context_doc_count": len(sample.context_docs),
            "tree_doc_count": len(docs),
            "tree_node_count": len(getattr(tree, "all_nodes", {}) or {}),
            "tree_num_layers": getattr(tree, "num_layers", None),
            "tree_build_latency_ms": round(
                0.0 if tree_cache_hit else (time.perf_counter() - started) * 1000, 3
            ),
            "tree_load_latency_ms": round(tree_load_latency_ms, 3),
            "prepare_token_usage_available": True,
            "prepare_token_usage_source": "raptor_llm_response_usage",
            "prepare_llm_call_count": self._tree_llm_call_count,
            "prepare_llm_latency_ms": round(self._tree_llm_latency_ms, 3),
            "prepare_llm_prompt_tokens": self._tree_usage[0],
            "prepare_llm_completion_tokens": self._tree_usage[1],
            "prepare_llm_total_tokens": self._tree_usage[0] + self._tree_usage[1],
            "tree_cache_hit": tree_cache_hit,
            "tree_cache_path": str(tree_cache_path) if tree_cache_path else None,
            "tree_cache_digest": tree_cache_digest,
            "cache_namespace": self.config.cache_namespace,
            "tree_original_build": tree_original_build,
            "preselect_top_docs": self.config.preselect_top_docs,
            "preselection": preselect_meta,
            "source_path": api["source_root"],
            "collapse_tree": self.config.collapse_tree if not self.config.leaf_only else False,
            "leaf_only": self.config.leaf_only,
            "top_k": self.config.top_k,
            "retrieval_max_tokens": self.config.retrieval_max_tokens,
            "answer_max_tokens": self.config.answer_max_tokens,
            "summary_max_tokens": self.config.summary_max_tokens,
            "tree_max_tokens": self.config.tree_max_tokens,
            "tree_top_k": self.config.tree_top_k,
            "temperature": self.config.temperature,
        }

    def prepare_sample(self, sample: Sample) -> None:
        if not sample.context_docs:
            raise ValueError(f"RAPTOR requires context_docs for sample {sample.qid}")
        started = time.perf_counter()
        self._ra = None
        self._sample = sample
        self._usage = _Usage()
        docs, preselect_meta = _selected_docs(
            sample,
            self.embedding_model,
            self.config.preselect_top_docs,
            self._embedding_lock,
        )
        context_text = _sample_text(docs)
        if not context_text:
            raise ValueError(f"RAPTOR received empty context for sample {sample.qid}")

        api = _load_raptor_api(
            self.config.source_path,
            self.config.numba_cache_dir,
            self.config.tiktoken_cache_dir,
        )
        embedding, summarizer, qa_model = self._build_wrappers(api)
        ra_config = self._make_config(api, embedding, summarizer, qa_model)
        cache_paths = self._tree_cache_paths(
            sample, context_text, self._tree_cache_identity(api)
        )
        tree_cache_hit = False
        tree_cache_path: Path | None = None
        tree_cache_digest: str | None = None
        tree_load_latency_ms = 0.0
        tree_original_build: dict[str, Any] | None = None
        retrieval_augmentation: Any = None

        if cache_paths is not None:
            tree_cache_path, metadata_path, tree_cache_digest = cache_paths
            tree_cache_path.parent.mkdir(parents=True, exist_ok=True)
            if tree_cache_path.exists() and not self.config.rebuild_trees:
                load_started = time.perf_counter()
                metadata = self._read_cache_metadata(metadata_path)
                expected_identity = self._tree_cache_identity(api)
                if metadata.get("tree_digest") != tree_cache_digest:
                    raise RuntimeError(f"RAPTOR cache digest mismatch: {tree_cache_path}")
                if metadata.get("tree_config") != expected_identity:
                    raise RuntimeError(f"RAPTOR cache config mismatch: {tree_cache_path}")
                actual_tree_sha256 = hashlib.sha256(tree_cache_path.read_bytes()).hexdigest()
                if metadata.get("tree_sha256") != actual_tree_sha256:
                    raise RuntimeError(f"RAPTOR cache file hash mismatch: {tree_cache_path}")
                retrieval_augmentation = api["RetrievalAugmentation"](
                    config=ra_config, tree=str(tree_cache_path)
                )
                tree_cache_hit = True
                tree_load_latency_ms = (time.perf_counter() - load_started) * 1000
                tree_original_build = metadata.get("build_cost")

        if retrieval_augmentation is None:
            build_started = time.perf_counter()
            before_tree = self._usage.snapshot()
            retrieval_augmentation = api["RetrievalAugmentation"](config=ra_config)
            retrieval_augmentation.add_documents(context_text)
            tree_build_time_s = time.perf_counter() - build_started
            tree_usage = self._usage.delta(before_tree)
            self._tree_usage = self._usage.snapshot()
            tree_original_build = {
                "time_s": tree_build_time_s,
                "prompt_tokens": tree_usage["prompt_tokens"],
                "completion_tokens": tree_usage["completion_tokens"],
                "total_tokens": tree_usage["prompt_tokens"] + tree_usage["completion_tokens"],
            }
            self._tree_llm_call_count = self._usage.llm_call_count
            self._tree_llm_latency_ms = self._usage.llm_latency_ms
            if cache_paths is not None:
                tree_cache_path, metadata_path, tree_cache_digest = cache_paths
                temporary_tree = tree_cache_path.with_suffix(
                    f".tmp-{os.getpid()}-{threading.get_ident()}.pkl"
                )
                temporary_metadata = metadata_path.with_suffix(
                    f".tmp-{os.getpid()}-{threading.get_ident()}.json"
                )
                retrieval_augmentation.save(str(temporary_tree))
                os.replace(temporary_tree, tree_cache_path)
                tree_sha256 = hashlib.sha256(tree_cache_path.read_bytes()).hexdigest()
                metadata = {
                    "format_version": 4,
                    "sample_id": sample.sample_id or sample.qid,
                    "cache_namespace": self.config.cache_namespace,
                    "tree_digest": tree_cache_digest,
                    "tree_config": self._tree_cache_identity(api),
                    "tree_sha256": tree_sha256,
                    "build_cost": tree_original_build,
                }
                temporary_metadata.write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(temporary_metadata, metadata_path)
        else:
            self._tree_usage = (0, 0)
            self._tree_llm_call_count = 0
            self._tree_llm_latency_ms = 0.0

        self._ra = retrieval_augmentation
        self._docs = docs
        self._qa_model = qa_model
        self._prepare_meta = self._prepare_metadata(
            sample=sample,
            docs=docs,
            preselect_meta=preselect_meta,
            api=api,
            started=started,
            tree_cache_hit=tree_cache_hit,
            tree_cache_path=tree_cache_path,
            tree_cache_digest=tree_cache_digest,
            tree_load_latency_ms=tree_load_latency_ms,
            tree_original_build=tree_original_build,
        )
        self._last_prepare_stats = dict(self._prepare_meta)

    def _node_source_ids(self, node: Any, memo: dict[int, list[str]]) -> list[str]:
        node_index = int(node.index)
        if node_index in memo:
            return memo[node_index]
        children = list(getattr(node, "children", set()) or [])
        if children:
            source_ids: list[str] = []
            tree = self._ra.tree
            for child_index in children:
                child = tree.all_nodes.get(child_index)
                if child is not None:
                    source_ids.extend(self._node_source_ids(child, memo))
            result = list(dict.fromkeys(source_ids))
        else:
            node_text = str(getattr(node, "text", ""))
            result = []
            for doc in self._docs:
                title_marker = f"{doc.title}:" if doc.title else ""
                doc_fragment = str(doc.text).strip()[:80]
                if (title_marker and title_marker in node_text) or (doc_fragment and doc_fragment in node_text):
                    result.append(doc.doc_id)
        memo[node_index] = result
        return result

    @staticmethod
    def _source_mapping_info(source_ids: list[str]) -> dict[str, Any]:
        """Describe the quality and ambiguity of heuristic leaf-source mapping."""
        match_count = len(source_ids)
        if match_count == 0:
            status = "unmapped"
            issue = "empty"
        elif match_count == 1:
            status = "heuristic_single_match"
            issue = None
        else:
            status = "heuristic_multi_match"
            issue = "multiple"
        return {
            "quality": "heuristic_text_match",
            "status": status,
            "ambiguous": match_count != 1,
            "issue": issue,
            "match_count": match_count,
        }

    def _retrieved_documents(self, layer_information: Any) -> list[Document]:
        tree = getattr(self._ra, "tree", None)
        all_nodes = getattr(tree, "all_nodes", {}) if tree is not None else {}
        memo: dict[int, list[str]] = {}
        retrieved: list[Document] = []
        for item in layer_information or []:
            try:
                node_index = int(item["node_index"])
            except (KeyError, TypeError, ValueError):
                continue
            node = all_nodes.get(node_index)
            if node is None:
                continue
            layer = item.get("layer_number")
            source_ids = self._node_source_ids(node, memo)
            retrieved.append(
                Document(
                    doc_id=f"raptor:node:{node_index}",
                    title=f"RAPTOR layer {layer} node {node_index}",
                    text=str(getattr(node, "text", "")),
                    metadata={
                        "raptor_node_index": node_index,
                        "layer_number": layer,
                        "source_doc_ids": source_ids,
                        "source_doc_mapping": self._source_mapping_info(source_ids),
                        "provenance": "approximate_tree_node_mapping",
                    },
                )
            )
        return retrieved

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._ra is None or self._sample is None:
            raise RuntimeError("RAPTOR prepare_sample must be called before answer")
        started = time.perf_counter()
        before_answer = self._usage.snapshot()
        tree = getattr(self._ra, "tree", None)
        all_nodes = getattr(tree, "all_nodes", {}) if tree is not None else {}
        query_top_k = self.config.top_k or len(all_nodes)
        if query_top_k < 1:
            raise RuntimeError("RAPTOR tree has no nodes available for retrieval")
        prediction, layer_information = self._ra.answer_question(
            question=query.question,
            top_k=query_top_k,
            max_tokens=self.config.retrieval_max_tokens,
            collapse_tree=self.config.collapse_tree if not self.config.leaf_only else False,
            return_layer_information=True,
        )
        answer_usage = self._usage.delta(before_answer)
        total_usage = {
            "prompt_tokens": self._usage.prompt_tokens,
            "completion_tokens": self._usage.completion_tokens,
        }
        answer_text = str(prediction or "").strip()
        retrieved_docs = self._retrieved_documents(layer_information)
        qa_prompt = getattr(self._qa_model, "last_prompt", None)
        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=qa_prompt,
            raw_completion=answer_text,
            token_usage=answer_usage,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            extra={
                **self._prepare_meta,
                "answer_usage": answer_usage,
                "tree_build_usage": {
                    "prompt_tokens": self._tree_usage[0],
                    "completion_tokens": self._tree_usage[1],
                },
                "cumulative_usage": total_usage,
                "layer_information": layer_information,
                "retrieved_node_count": len(retrieved_docs),
                "effective_query_top_k": query_top_k,
                "query_qid": query.qid,
            },
        )
        return Answer(text=answer_text), trace


class RAPTORSourceRead(RAPTOR):
    """RAPTOR I03 with source-leaf evidence substitution at answer time."""

    name = "raptor_i03_source_read"

    def __init__(self, *args: Any, config: RAPTORSourceReadConfig | None = None, **kwargs: Any):
        selected_config = config or RAPTORSourceReadConfig()
        if selected_config.leaf_only:
            raise ValueError("RAPTOR Source-Read cannot use leaf_only; it must reuse the original tree")
        if not selected_config.collapse_tree:
            raise ValueError("RAPTOR Source-Read requires collapse_tree=true")
        super().__init__(*args, config=selected_config, **kwargs)

    @staticmethod
    def _descendant_leaves(tree: Any, node: Any) -> list[Any]:
        children = sorted(int(index) for index in (getattr(node, "children", set()) or []))
        if not children:
            return [node]
        leaves: list[Any] = []
        for child_index in children:
            child = tree.all_nodes.get(child_index)
            if child is not None:
                leaves.extend(RAPTORSourceRead._descendant_leaves(tree, child))
        return leaves

    @staticmethod
    def _node_embedding(node: Any, model_name: str) -> np.ndarray | None:
        embeddings = getattr(node, "embeddings", {}) or {}
        value = embeddings.get(model_name)
        if value is None and embeddings:
            value = next(iter(embeddings.values()))
        if value is None:
            return None
        vector = np.asarray(value, dtype=np.float32)
        return vector if vector.ndim == 1 and vector.size else None

    @staticmethod
    def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator == 0.0:
            return 0.0
        return float(np.dot(left, right) / denominator)

    def _rank_descendant_leaves(
        self, summary_node: Any, query_embedding: np.ndarray
    ) -> tuple[list[Any], dict[int, float]]:
        tree = self._ra.tree
        leaves = self._descendant_leaves(tree, summary_node)
        model_name = self._ra.retriever.context_embedding_model
        scored: list[tuple[float, int, Any]] = []
        scores: dict[int, float] = {}
        for leaf in leaves:
            embedding = self._node_embedding(leaf, model_name)
            score = self._cosine_similarity(query_embedding, embedding) if embedding is not None else 0.0
            scores[int(leaf.index)] = score
            scored.append((score, int(leaf.index), leaf))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored], scores

    def _source_read_evidence(
        self, question: str, layer_information: list[dict[str, Any]]
    ) -> tuple[str, list[Document], dict[str, Any]]:
        tree = self._ra.tree
        tokenizer = self._ra.retriever.tokenizer
        budget = int(self.config.retrieval_max_tokens)
        used_tokens = 0
        selected_nodes: list[Any] = []
        selected_docs: list[Document] = []
        selected_indices: set[int] = set()
        dropped_indices: list[int] = []
        partial_leaf: dict[str, Any] | None = None
        hit_records: list[dict[str, Any]] = []
        source_mapping_audit: list[dict[str, Any]] = []
        source_memo: dict[int, list[str]] = {}
        query_embedding = np.asarray(
            self._ra.retriever.create_embedding(question), dtype=np.float32
        )
        duplicate_removed = 0

        for hit_position, item in enumerate(layer_information or []):
            node_index = int(item["node_index"])
            hit_node = tree.all_nodes.get(node_index)
            if hit_node is None:
                continue
            descendants, scores = self._rank_descendant_leaves(hit_node, query_embedding)
            is_leaf_hit = not (getattr(hit_node, "children", set()) or [])
            candidates = [hit_node] if is_leaf_hit else descendants
            candidate_indices = [int(node.index) for node in candidates]
            selected_for_hit: list[int] = []
            dedup_skipped_indices: list[int] = []
            for leaf in candidates:
                leaf_index = int(leaf.index)
                if leaf_index in selected_indices:
                    duplicate_removed += 1
                    dedup_skipped_indices.append(leaf_index)
                    continue
                if used_tokens >= budget:
                    dropped_indices.extend(
                        index for index in candidate_indices if index not in selected_indices
                    )
                    break
                leaf_text = str(getattr(leaf, "text", ""))
                leaf_tokens = list(tokenizer.encode(leaf_text))
                remaining = budget - used_tokens
                emitted_text = leaf_text
                was_partial = False
                if len(leaf_tokens) > remaining:
                    if remaining <= 0:
                        dropped_indices.append(leaf_index)
                        break
                    emitted_text = tokenizer.decode(leaf_tokens[:remaining]).strip()
                    used_tokens = budget
                    was_partial = True
                    partial_leaf = {
                        "node_index": leaf_index,
                        "original_tokens": len(leaf_tokens),
                        "used_tokens": remaining,
                    }
                else:
                    used_tokens += len(leaf_tokens)
                selected_indices.add(leaf_index)
                selected_nodes.append(leaf)
                selected_for_hit.append(leaf_index)
                mapping_info = self._source_mapping_info(
                    self._node_source_ids(leaf, source_memo)
                )
                source_mapping_audit.append(
                    {
                        "leaf_index": leaf_index,
                        "source_doc_ids": self._node_source_ids(leaf, source_memo),
                        **mapping_info,
                    }
                )
                selected_docs.append(
                    Document(
                        doc_id=f"raptor:leaf:{leaf_index}",
                        title=f"RAPTOR source leaf {leaf_index}",
                        text=emitted_text,
                        metadata={
                            "raptor_node_index": leaf_index,
                            "source_summary_node_index": node_index,
                            "source_summary_hit_position": hit_position,
                            "source_doc_ids": self._node_source_ids(leaf, source_memo),
                            "source_doc_mapping": mapping_info,
                            "retrieval_key_score_within_summary": scores.get(leaf_index),
                            "provenance": "raptor_descendant_leaf",
                        },
                    )
                )
                if was_partial:
                    dropped_indices.extend(
                        index for index in candidate_indices if index not in selected_indices
                    )
                    break
            hit_records.append(
                {
                    "hit_position": hit_position,
                    "summary_node_index": node_index,
                    "summary_layer": item.get("layer_number"),
                    "hit_was_leaf": is_leaf_hit,
                    "descendant_leaf_indices": [int(node.index) for node in descendants],
                    "candidate_leaf_indices_in_rank_order": candidate_indices,
                    "selected_leaf_indices": selected_for_hit,
                    "dedup_skipped_indices": dedup_skipped_indices,
                    "candidate_scores": {str(index): score for index, score in scores.items()},
                }
            )

        dropped_indices = list(dict.fromkeys(dropped_indices))
        context = "\n\n".join(document.text for document in selected_docs)
        audit = {
            "source_read_mode": "descendant_leaf_substitution",
            "source_read_retrieval_preserved": True,
            "source_read_hit_node_count": len(layer_information or []),
            "source_read_selected_leaf_indices": [int(node.index) for node in selected_nodes],
            "source_read_dropped_leaf_indices": dropped_indices,
            "source_read_sent_leaf_count": len(selected_docs),
            "source_read_duplicate_removed_count": duplicate_removed,
            "source_read_source_mapping_audit": source_mapping_audit,
            "source_read_context_tokens": used_tokens,
            "source_read_token_budget": budget,
            "source_read_partial_leaf": partial_leaf,
            "source_read_hit_records": hit_records,
        }
        return context, selected_docs, audit

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._ra is None or self._sample is None:
            raise RuntimeError("RAPTOR prepare_sample must be called before answer")
        started = time.perf_counter()
        before_answer = self._usage.snapshot()
        tree = getattr(self._ra, "tree", None)
        all_nodes = getattr(tree, "all_nodes", {}) if tree is not None else {}
        query_top_k = self.config.top_k or len(all_nodes)
        if query_top_k < 1:
            raise RuntimeError("RAPTOR tree has no nodes available for retrieval")

        # This is the original RAPTOR collapsed retrieval call. No global leaf
        # search is performed; source leaves are selected only below these hits.
        _summary_context, layer_information = self._ra.retriever.retrieve(
            query.question,
            top_k=query_top_k,
            max_tokens=self.config.retrieval_max_tokens,
            collapse_tree=True,
            return_layer_information=True,
        )
        context, retrieved_docs, source_read_audit = self._source_read_evidence(
            query.question, layer_information
        )
        qa_prompt_before = getattr(self._qa_model, "last_prompt", None)
        response = self._qa_model.answer_question(context, query.question, max_tokens=self.config.answer_max_tokens)
        answer_usage = self._usage.delta(before_answer)
        answer_text = str(response or "").strip()
        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=getattr(self._qa_model, "last_prompt", None) or qa_prompt_before,
            raw_completion=answer_text,
            token_usage=answer_usage,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            extra={
                **self._prepare_meta,
                "answer_usage": answer_usage,
                "tree_build_usage": {
                    "prompt_tokens": self._tree_usage[0],
                    "completion_tokens": self._tree_usage[1],
                },
                "cumulative_usage": {
                    "prompt_tokens": self._usage.prompt_tokens,
                    "completion_tokens": self._usage.completion_tokens,
                },
                "layer_information": layer_information,
                "retrieved_node_count": len(retrieved_docs),
                "retrieved_summary_node_count": len(layer_information),
                "effective_query_top_k": query_top_k,
                "query_qid": query.qid,
                **source_read_audit,
            },
        )
        return Answer(text=answer_text), trace
