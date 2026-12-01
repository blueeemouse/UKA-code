"""QA-side adapter for running I03 over main-branch RAPTOR trees."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .raptor import (
    RAPTORSourceRead,
    RAPTORSourceReadConfig,
    _load_raptor_api,
    _safe_cache_component,
    _selected_docs,
    _resolve_path,
    _sample_text,
)


@dataclass
class RAPTORSourceReadQAConfig(RAPTORSourceReadConfig):
    """I03 config for loading prebuilt main-branch QA trees."""

    qa_tree_dir: str | None = None


class RAPTORSourceReadQA(RAPTORSourceRead):
    """I03 adapter that reuses one prebuilt tree per HotpotQA question."""

    name = "raptor_i03_source_read_qa"

    def _find_tree(self, sample: Any) -> tuple[Path, dict[str, Any]]:
        if not self.config.qa_tree_dir:
            raise ValueError("RAPTOR QA adapter requires qa_tree_dir")
        root = _resolve_path(self.config.qa_tree_dir, "")
        candidates = sorted(root.glob(f"*{_safe_cache_component(sample.qid)}__*.pkl"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly one prebuilt RAPTOR tree for qid={sample.qid}; "
                f"found {len(candidates)} under {root}"
            )
        tree_path = candidates[0]
        metadata_path = tree_path.with_suffix(".json")
        metadata = self._read_cache_metadata(metadata_path)
        actual_sha = hashlib.sha256(tree_path.read_bytes()).hexdigest()
        if metadata.get("tree_sha256") != actual_sha:
            raise RuntimeError(f"Prebuilt RAPTOR tree hash mismatch: {tree_path}")
        return tree_path, metadata

    def prepare_sample(self, sample: Any) -> None:
        if not sample.context_docs:
            raise ValueError(f"RAPTOR requires context_docs for sample {sample.qid}")
        started = time.perf_counter()
        self._ra = None
        self._sample = sample
        self._usage = type(self._usage)()
        docs, preselect_meta = _selected_docs(
            sample, self.embedding_model, self.config.preselect_top_docs, self._embedding_lock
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
        tree_path, metadata = self._find_tree(sample)
        load_started = time.perf_counter()
        retrieval_augmentation = api["RetrievalAugmentation"](
            config=ra_config, tree=str(tree_path)
        )
        tree_load_latency_ms = (time.perf_counter() - load_started) * 1000.0
        self._ra = retrieval_augmentation
        self._docs = docs
        self._qa_model = qa_model
        self._tree_usage = (0, 0)
        self._tree_llm_call_count = 0
        self._tree_llm_latency_ms = 0.0
        self._prepare_meta = self._prepare_metadata(
            sample=sample,
            docs=docs,
            preselect_meta=preselect_meta,
            api=api,
            started=started,
            tree_cache_hit=True,
            tree_cache_path=tree_path,
            tree_cache_digest=metadata.get("tree_digest"),
            tree_load_latency_ms=tree_load_latency_ms,
            tree_original_build=metadata.get("build_cost"),
        )
        self._prepare_meta.update(
            {
                "tree_cache_source": "main_branch_qa",
                "tree_cache_metadata_path": str(tree_path.with_suffix(".json")),
                "tree_cache_format_version": metadata.get("format_version"),
                "tree_cache_implementation": (metadata.get("tree_config") or {}).get(
                    "implementation"
                ),
            }
        )
        self._last_prepare_stats = dict(self._prepare_meta)
