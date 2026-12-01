"""Run RAPTOR on HotpotQA, TriviaQA, or GraphRAG-Bench samples.

This script is a thin benchmark driver around the reference RAPTOR code in
`vendor/raptor` (pinned author commit). It does not implement RAPTOR logic;
tree construction, retrieval, and answering are delegated to the RAPTOR
package.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RAPTOR_ROOT = ROOT / "vendor" / "raptor"
for path in (SRC, RAPTOR_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# The environment's site-packages directory is read-only. Let Numba cache the
# reference RAPTOR UMAP kernels in a writable location instead.
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/raptor_numba_cache")

# RAPTOR imports its optional Faiss retriever from package __init__. The
# benchmark uses RAPTOR's TreeRetriever instead, so permit that unused import
# when faiss is not installed without changing tree construction/retrieval.
if "faiss" not in sys.modules:
    try:
        __import__("faiss")
    except ModuleNotFoundError:
        faiss_stub = types.ModuleType("faiss")

        class _MissingFaiss:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("faiss is required when RAPTOR FaissRetriever is used")

        faiss_stub.IndexFlatIP = _MissingFaiss
        sys.modules["faiss"] = faiss_stub

from ragbench.data.loaders.bamboogle import (
    DEFAULT_PARQUET as DEFAULT_BAMBOOGLE_PARQUET,
    load_bamboogle,
)
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.frames import (
    DEFAULT_ROOT as DEFAULT_FRAMES_ROOT,
    load_frames,
)
from ragbench.data.loaders.graphrag_bench import (
    DEFAULT_ROOT as DEFAULT_GRAPHRAG_BENCH_ROOT,
    load_graphrag_bench,
)
from ragbench.data.loaders.multihoprag import (
    DEFAULT_ROOT as DEFAULT_MULTIHOPRAG_ROOT,
    load_multihoprag,
)
from ragbench.data.loaders.two_wiki_multihop import (
    DEFAULT_ROOT as DEFAULT_2WIKI_ROOT,
    load_2wiki_multihop,
)
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.metrics.em_f1 import aggregate, best_score

# Fail closed if the vendored author package was edited after pinning.
for relative, expected in json.loads((RAPTOR_ROOT / "UPSTREAM.json").read_text())["sha256"].items():
    if hashlib.sha256((RAPTOR_ROOT / relative).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Vendored RAPTOR source changed: {relative}")

from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.QAModels import BaseQAModel
from raptor.SummarizationModels import BaseSummarizationModel


DEFAULTS = {
    "hotpotqa_parquet": "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet",
    "triviaqa_parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "bamboogle_parquet": str(DEFAULT_BAMBOOGLE_PARQUET),
    "graphrag_bench_root": str(DEFAULT_GRAPHRAG_BENCH_ROOT),
    "multihoprag_root": str(DEFAULT_MULTIHOPRAG_ROOT),
    "two_wiki_root": str(DEFAULT_2WIKI_ROOT),
    "frames_root": str(DEFAULT_FRAMES_ROOT),
    "frames_article_cache": str(DEFAULT_FRAMES_ROOT / "wiki_articles.jsonl"),
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "llm_base_url": "http://localhost:8001/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "n": 1000,
    "top_k": 0,
    "max_tokens": 2000,
    "answer_max_tokens": 128,
    "summary_max_tokens": 100,
    "tree_max_tokens": 100,
    "tree_num_layers": 5,
    "max_search_results": 10,
    "tree_cache_dir": ".raptor_reference_cache",
}


class UsageCounter:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def add(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def snapshot(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }

    def delta(self, start: dict[str, int]) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens - start["prompt_tokens"],
            "completion_tokens": self.completion_tokens - start["completion_tokens"],
        }


class LocalQwenSummarizer(BaseSummarizationModel):
    def __init__(self, client: OpenAI, model: str, usage: UsageCounter) -> None:
        self.client = client
        self.model = model
        self.usage = usage

    def summarize(self, context, max_tokens=150):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": (
                        f"Write a summary of the following, including as many key details as possible: {context}:"
                    ),
                },
            ],
            temperature=0,
            max_tokens=max_tokens,
        )
        self.usage.add(response)
        return response.choices[0].message.content.strip()


class LocalQwenQA(BaseQAModel):
    def __init__(self, client: OpenAI, model: str, usage: UsageCounter, max_tokens: int) -> None:
        self.client = client
        self.model = model
        self.usage = usage
        self.max_tokens = max_tokens

    def answer_question(self, context, question):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant.",
                },
                {"role": "user", "content": f"using the folloing information {context}. Answer the following question in less than 5-7 words, if possible: {question}"},
            ],
            temperature=0,
            max_tokens=self.max_tokens,
        )
        self.usage.add(response)
        return response.choices[0].message.content.strip()


class LocalSentenceTransformerEmbedding(BaseEmbeddingModel):
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model = SentenceTransformer(model_name, device=device)
        self._cache: dict[str, np.ndarray] = {}
        # Reference RAPTOR creates leaf nodes in a thread pool. Serialize calls
        # into one shared CUDA module; SentenceTransformer forward passes on a
        # single model instance are not safe to invoke concurrently.
        self._encode_lock = threading.Lock()

    def create_embedding(self, text):
        text = str(text)
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        with self._encode_lock:
            cached = self._cache.get(text)
            if cached is not None:
                return cached
            embedding = self.model.encode(text, normalize_embeddings=False)
        arr = np.asarray(embedding, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Invalid embedding; refusing to fabricate vectors")
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        else:
            raise ValueError("Zero embedding vector")
        self._cache[text] = arr
        return arr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=[
            "hotpotqa",
            "triviaqa",
            "bamboogle",
            "frames",
            "graphrag-bench-medical",
            "graphrag-bench-novel",
            "graphrag_bench_medical",
            "graphrag_bench_novel",
            "2wikimultihopqa",
            "2wiki",
            "two_wiki_multihopqa",
            "2wiki-multihopqa",
            "multihoprag",
        ],
        required=True,
    )
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--graphrag-bench-root", default=DEFAULTS["graphrag_bench_root"])
    parser.add_argument("--multihoprag-root", default=DEFAULTS["multihoprag_root"])
    parser.add_argument("--two-wiki-root", default=DEFAULTS["two_wiki_root"])
    parser.add_argument("--split", default="dev", help="Dataset split for split-based benchmark loaders.")
    parser.add_argument("--frames-root", default=DEFAULTS["frames_root"])
    parser.add_argument("--frames-article-cache", default=DEFAULTS["frames_article_cache"])
    parser.add_argument("--skip-missing-articles", action="store_true")
    parser.add_argument("--n", type=int, default=DEFAULTS["n"])
    parser.add_argument("--max-search-results", type=int, default=DEFAULTS["max_search_results"])
    parser.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    parser.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    parser.add_argument("--summary-model", default=DEFAULTS["llm_model"])
    parser.add_argument("--summary-base-url", default=None, help="Defaults to llm-base-url; endpoint must serve summary-model")
    parser.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    parser.add_argument("--top-k", type=int, default=DEFAULTS["top_k"], help="0 = rank all nodes and fill the paper token budget; positive values are explicit ablations")
    parser.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    parser.add_argument("--answer-max-tokens", type=int, default=DEFAULTS["answer_max_tokens"])
    parser.add_argument("--summary-max-tokens", type=int, default=DEFAULTS["summary_max_tokens"])
    parser.add_argument("--tree-max-tokens", type=int, default=DEFAULTS["tree_max_tokens"])
    parser.add_argument("--tree-num-layers", type=int, default=DEFAULTS["tree_num_layers"])
    parser.add_argument(
        "--tree-cache-dir",
        default=DEFAULTS["tree_cache_dir"],
        help=(
            "Persistent tree cache keyed by complete build settings, summary model, prompt and source hashes."
        ),
    )
    parser.add_argument(
        "--rebuild-trees",
        action="store_true",
        help="Ignore compatible cached trees and rebuild them.",
    )
    parser.add_argument(
        "--leaf-only",
        action="store_true",
        help=(
            "Disable RAPTOR summary layers by using very large leaf chunks and "
            "retrieving only leaf nodes. Useful for short single-hop datasets."
        ),
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-traces", action="store_true")
    return parser.parse_args()


def _graphrag_bench_subset(dataset: str) -> str | None:
    normalized = dataset.replace("_", "-")
    prefix = "graphrag-bench-"
    if normalized.startswith(prefix):
        return normalized[len(prefix) :]
    return None


def _is_2wiki(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"2wikimultihopqa", "2wiki", "2wiki-multihopqa", "two-wiki-multihopqa"}


def _is_multihoprag(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"multihoprag", "multihop-rag"}


def _load_samples(args: argparse.Namespace):
    n_samples = None if args.n < 0 else args.n
    subset = _graphrag_bench_subset(args.dataset)
    if subset is not None:
        return (
            load_graphrag_bench(
                args.graphrag_bench_root,
                subset=subset,
                n_samples=n_samples,
            ),
            str(Path(args.graphrag_bench_root) / "Datasets" / "Questions" / f"{subset}_questions.json"),
        )

    if _is_2wiki(args.dataset):
        return (
            load_2wiki_multihop(
                args.two_wiki_root,
                split=args.split,
                n_samples=n_samples,
            ),
            str(Path(args.two_wiki_root) / f"{args.split}.parquet"),
        )

    if args.dataset == "frames":
        return (
            load_frames(
                args.frames_root,
                n_samples=n_samples,
                article_cache=args.frames_article_cache,
                skip_missing_articles=args.skip_missing_articles,
            ),
            str(Path(args.frames_root) / "test.tsv"),
        )

    if _is_multihoprag(args.dataset):
        return (
            load_multihoprag(
                args.multihoprag_root,
                n_samples=n_samples,
            ),
            str(Path(args.multihoprag_root) / "MultiHopRAG.json"),
        )

    parquet = args.parquet
    if args.dataset == "bamboogle":
        parquet = parquet or DEFAULTS["bamboogle_parquet"]
        return load_bamboogle(parquet, n_samples=n_samples), parquet

    if parquet is None:
        parquet = (
            DEFAULTS["hotpotqa_parquet"]
            if args.dataset == "hotpotqa"
            else DEFAULTS["triviaqa_parquet"]
        )
    if args.dataset == "hotpotqa":
        return load_hotpotqa(parquet, n_samples=n_samples), parquet
    return (
        load_triviaqa(
            parquet,
            n_samples=n_samples,
            max_search_results=args.max_search_results,
        ),
        parquet,
    )


def _sample_text(sample, docs=None) -> str:
    parts = []
    for doc in (docs if docs is not None else sample.context_docs):
        title = f"{doc.title}: " if doc.title else ""
        text = str(doc.text).strip()
        if text:
            parts.append(f"{title}{text}")
    return "\n\n".join(parts)


def _uses_shared_corpus(dataset: str) -> bool:
    """Datasets whose questions all query one common corpus/tree."""
    return _graphrag_bench_subset(dataset) is not None or _is_multihoprag(dataset)


def _tree_config_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Only include settings that affect the serialized tree, not QA settings."""
    return {
        "format_version": 2,
        "implementation": "raptor-author-7da1d48-paper-budget",
        "reduction_dimension": 10,
        "clustering_threshold": 0.1,
        "summary_model": args.summary_model,
        "summary_temperature": 0,
        "summary_prompt": "You are a helpful assistant. / Write a summary of the following, including as many key details as possible: {context}:",
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((RAPTOR_ROOT / "raptor").glob("*.py"))},
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": 42,
        "dependencies": {name: __import__('importlib.metadata', fromlist=['version']).version(name)
                         for name in ['umap-learn','scikit-learn','numpy','sentence-transformers','tiktoken']},
        "embed_model": str(Path(args.embed_model).resolve()),
        "tree_max_tokens": max(args.tree_max_tokens, 4096) if args.leaf_only else args.tree_max_tokens,
        "tree_num_layers": 1 if args.leaf_only else args.tree_num_layers,
        "tree_top_k": 5,
        "summary_max_tokens": args.summary_max_tokens,
        "leaf_only": args.leaf_only,
    }


def _corpus_digest(text: str, tree_config: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(tree_config, sort_keys=True).encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _tree_paths(cache_dir: Path, dataset: str, scope: str, digest: str) -> tuple[Path, Path]:
    safe_dataset = "".join(c if c.isalnum() or c in "-_" else "-" for c in dataset)
    safe_scope = "".join(c if c.isalnum() or c in "-_" else "-" for c in scope)[:100]
    stem = f"{safe_dataset}__{safe_scope}__{digest[:16]}"
    return cache_dir / f"{stem}.pkl", cache_dir / f"{stem}.json"


def _load_or_build_tree(
    *,
    config: RetrievalAugmentationConfig,
    context_text: str,
    cache_dir: Path,
    dataset: str,
    scope: str,
    tree_config: dict[str, Any],
    usage: UsageCounter,
    build_model: str,
    rebuild: bool,
) -> tuple[RetrievalAugmentation, dict[str, Any]]:
    digest = _corpus_digest(context_text, tree_config)
    tree_path, metadata_path = _tree_paths(cache_dir, dataset, scope, digest)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if tree_path.exists() and not rebuild:
        load_t0 = time.perf_counter()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("tree_config") != tree_config or metadata.get("tree_digest") != digest:
            raise ValueError("Tree cache provenance mismatch; use --rebuild-trees")
        if metadata.get("tree_sha256") != hashlib.sha256(tree_path.read_bytes()).hexdigest():
            raise ValueError("Tree cache content hash mismatch; use --rebuild-trees")
        ra = RetrievalAugmentation(config=config, tree=str(tree_path))
        return ra, {
            "cache_hit": True,
            "tree_path": str(tree_path),
            "tree_digest": digest,
            "load_time_s": time.perf_counter() - load_t0,
            "build_time_s": 0.0,
            "build_prompt_tokens": 0,
            "build_completion_tokens": 0,
            "built_by_model": metadata.get("built_by_model"),
            "original_build": metadata.get("build_cost"),
        }

    start_usage = usage.snapshot()
    build_t0 = time.perf_counter()
    import random
    random.seed(42)
    np.random.seed(42)
    ra = RetrievalAugmentation(config=config)
    ra.add_documents(context_text)
    build_time_s = time.perf_counter() - build_t0
    build_usage = usage.delta(start_usage)

    tmp_path = tree_path.with_suffix(f".tmp-{os.getpid()}.pkl")
    ra.save(str(tmp_path))
    os.replace(tmp_path, tree_path)
    build_cost = {
        "time_s": build_time_s,
        "prompt_tokens": build_usage["prompt_tokens"],
        "completion_tokens": build_usage["completion_tokens"],
        "total_tokens": build_usage["prompt_tokens"] + build_usage["completion_tokens"],
    }
    metadata = {
        "format_version": 1,
        "dataset": dataset,
        "scope": scope,
        "tree_digest": digest,
        "tree_path": str(tree_path),
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "built_by_model": build_model,
        "tree_sha256": hashlib.sha256(tree_path.read_bytes()).hexdigest(),
        "tree_config": tree_config,
        "corpus_utf8_bytes": len(context_text.encode("utf-8")),
        "build_cost": build_cost,
    }
    tmp_metadata_path = metadata_path.with_suffix(f".tmp-{os.getpid()}.json")
    tmp_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp_metadata_path, metadata_path)
    return ra, {
        "cache_hit": False,
        "tree_path": str(tree_path),
        "tree_digest": digest,
        "load_time_s": 0.0,
        "build_time_s": build_time_s,
        "build_prompt_tokens": build_usage["prompt_tokens"],
        "build_completion_tokens": build_usage["completion_tokens"],
        "built_by_model": build_model,
        "original_build": build_cost,
    }


def _write_jsonl_record(handle, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _metric_tokens(text: str) -> list[str]:
    import re

    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _long_form_scores(prediction: str, gold: str) -> dict[str, float]:
    pred_toks = _metric_tokens(prediction)
    gold_toks = _metric_tokens(gold)
    if not pred_toks or not gold_toks:
        value = float(pred_toks == gold_toks)
        return {
            "rouge_l": value,
            "token_precision": value,
            "token_recall": value,
            "pred_tokens": float(len(pred_toks)),
            "gold_tokens": float(len(gold_toks)),
        }

    lcs = _lcs_len(pred_toks, gold_toks)
    precision = lcs / len(pred_toks)
    recall = lcs / len(gold_toks)
    rouge_l = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return {
        "rouge_l": rouge_l,
        "token_precision": precision,
        "token_recall": recall,
        "pred_tokens": float(len(pred_toks)),
        "gold_tokens": float(len(gold_toks)),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _long_form_metrics_from_predictions(pred_path: Path) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {
        "overall": {
            "rouge_l": [],
            "token_precision": [],
            "token_recall": [],
            "pred_tokens": [],
            "gold_tokens": [],
        }
    }
    with pred_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            golds = row.get("gold_answers") or [""]
            scores = _long_form_scores(row.get("prediction", ""), str(golds[0]))
            q_type = row.get("type") or "unknown"
            if q_type not in buckets:
                buckets[q_type] = {k: [] for k in buckets["overall"]}
            for key, value in scores.items():
                buckets["overall"][key].append(value)
                buckets[q_type][key].append(value)

    long_form = {
        bucket: {key: _mean(values) for key, values in bucket_scores.items()}
        for bucket, bucket_scores in buckets.items()
    }
    return {
        "long_form": long_form["overall"],
        "long_form_by_type": {
            bucket: values for bucket, values in long_form.items() if bucket != "overall"
        },
    }


def main() -> int:
    args = parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    if args.top_k < 0:
        raise ValueError("top-k must be >= 0")
    from raptor.cluster_tree_builder import ClusterTreeConfig
    import raptor
    if Path(raptor.__file__).resolve().parent != RAPTOR_ROOT / "raptor":
        raise RuntimeError("Wrong RAPTOR package imported")

    print(f"[1/4] Loading {args.dataset} samples (n={args.n})")
    samples, parquet = _load_samples(args)
    print(f"      parquet={parquet}")
    print(f"      loaded {len(samples)} samples")

    print(f"[2/4] Loading embedding model: {args.embed_model}")
    embedding_model = LocalSentenceTransformerEmbedding(args.embed_model, device=args.device)

    print(f"[3/4] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    client = OpenAI(api_key="EMPTY", base_url=args.llm_base_url)
    usage = UsageCounter()
    summary_client = OpenAI(api_key="EMPTY", base_url=args.summary_base_url or args.llm_base_url)
    summarizer = LocalQwenSummarizer(summary_client, args.summary_model, usage)
    qa_model = LocalQwenQA(client, args.llm_model, usage, args.answer_max_tokens)

    config = RetrievalAugmentationConfig(
        qa_model=qa_model,
        summarization_model=summarizer,
        embedding_model=embedding_model,
        tr_top_k=args.top_k or 5,
        tr_num_layers=1 if args.leaf_only else None,
        tr_start_layer=0 if args.leaf_only else None,
        tb_top_k=5,
        tb_max_tokens=max(args.tree_max_tokens, 4096) if args.leaf_only else args.tree_max_tokens,
        tb_num_layers=1 if args.leaf_only else args.tree_num_layers,
        tb_summarization_length=args.summary_max_tokens,
    )
    tree_config = _tree_config_identity(args)
    tree_cache_dir = Path(args.tree_cache_dir)
    if not tree_cache_dir.is_absolute():
        tree_cache_dir = ROOT / tree_cache_dir

    run_id = args.run_id or (
        f"raptor_aligned__{args.dataset}__qwen25-7b-instruct__n{len(samples)}__"
        f"top{args.top_k}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[4/4] Running RAPTOR -> run_id={run_id}")

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    metric_dir = output_dir / "metrics"
    trace_dir = output_dir / "traces"
    for directory in (pred_dir, metric_dir, trace_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{run_id}.jsonl"
    trace_path = trace_dir / f"{run_id}.jsonl"
    metric_path = metric_dir / f"{run_id}.json"
    if any(p.exists() for p in [pred_path, trace_path, metric_path]):
        raise ValueError("Use a fresh run-id; existing results are preserved")
    manifest = {"run_id": run_id, "args": vars(args), "tree_config": tree_config,
                "algorithm": "collapsed-tree-token-budget" if not args.leaf_only and not args.top_k else "explicit-ablation",
                "adaptations": ["MiniLM embedding retained by user request", "Qwen local chat transport and summary model"],
                "upstream": json.loads((RAPTOR_ROOT / "UPSTREAM.json").read_text())}
    (metric_dir / f"{run_id}.manifest.json").write_text(json.dumps(manifest, indent=2))

    error_count = 0
    em_list: list[float] = []
    f1_list: list[float] = []
    latencies: list[float] = []
    build_time_s_total = 0.0
    tree_load_time_s_total = 0.0
    build_prompt_tokens_total = 0
    build_completion_tokens_total = 0
    tree_cache_hits = 0
    tree_cache_misses = 0
    original_tree_build_time_s_total = 0.0
    original_tree_build_prompt_tokens_total = 0
    original_tree_build_completion_tokens_total = 0

    # End-to-end wall time includes shared-corpus tree construction/loading.
    t0 = time.perf_counter()
    shared_tree = None
    shared_tree_info = None
    if _uses_shared_corpus(args.dataset) and samples:
        shared_context = _sample_text(samples[0])
        shared_tree, shared_tree_info = _load_or_build_tree(
            config=config,
            context_text=shared_context,
            cache_dir=tree_cache_dir,
            dataset=args.dataset,
            scope="shared-corpus",
            tree_config=tree_config,
            usage=usage,
            build_model=args.summary_model,
            rebuild=args.rebuild_trees,
        )
        print(
            "      shared tree "
            f"{'loaded' if shared_tree_info['cache_hit'] else 'built'}: "
            f"{shared_tree_info['tree_path']}"
        )

    with pred_path.open("w") as fpred, trace_path.open("w") as ftrace:
        for sample in tqdm(samples, desc=run_id):
            question = sample.question
            start_prompt_tokens = usage.prompt_tokens
            start_completion_tokens = usage.completion_tokens
            item_t0 = time.perf_counter()
            error = None
            prediction = ""
            layer_information = None
            tree_info = shared_tree_info
            try:
                if shared_tree is not None:
                    ra = shared_tree
                else:
                    context_text = _sample_text(sample)
                    ra, tree_info = _load_or_build_tree(
                        config=config,
                        context_text=context_text,
                        cache_dir=tree_cache_dir,
                        dataset=args.dataset,
                        scope=str(sample.qid),
                        tree_config=tree_config,
                        usage=usage,
                        build_model=args.summary_model,
                        rebuild=args.rebuild_trees,
                    )
                prediction, layer_information = ra.answer_question(
                    question=question,
                    top_k=args.top_k or len(ra.tree.all_nodes),
                    max_tokens=args.max_tokens,
                    collapse_tree=not args.leaf_only,
                    return_layer_information=True,
                )
            except Exception as exc:
                error = repr(exc)
                error_count += 1
            if tree_info is not None and (shared_tree is None or not latencies):
                build_time_s_total += float(tree_info["build_time_s"])
                tree_load_time_s_total += float(tree_info["load_time_s"])
                build_prompt_tokens_total += int(tree_info["build_prompt_tokens"])
                build_completion_tokens_total += int(tree_info["build_completion_tokens"])
                tree_cache_hits += int(tree_info["cache_hit"])
                tree_cache_misses += int(not tree_info["cache_hit"])
                original_build = tree_info.get("original_build") or {}
                original_tree_build_time_s_total += float(original_build.get("time_s", 0.0))
                original_tree_build_prompt_tokens_total += int(original_build.get("prompt_tokens", 0))
                original_tree_build_completion_tokens_total += int(
                    original_build.get("completion_tokens", 0)
                )
            latency_ms = (time.perf_counter() - item_t0) * 1000
            latencies.append(latency_ms)

            em, f1 = best_score(prediction, sample.answers)
            em_list.append(em)
            f1_list.append(f1)

            token_usage = {
                "prompt_tokens": usage.prompt_tokens - start_prompt_tokens,
                "completion_tokens": usage.completion_tokens - start_completion_tokens,
            }
            item_build_prompt = (
                int(tree_info["build_prompt_tokens"])
                if tree_info and shared_tree is None
                else 0
            )
            item_build_completion = (
                int(tree_info["build_completion_tokens"])
                if tree_info and shared_tree is None
                else 0
            )
            answer_token_usage = {
                "prompt_tokens": token_usage["prompt_tokens"] - item_build_prompt,
                "completion_tokens": token_usage["completion_tokens"] - item_build_completion,
            }
            _write_jsonl_record(
                fpred,
                {
                    "qid": sample.qid,
                    "question": question,
                    "gold_answers": sample.answers,
                    "prediction": prediction,
                    "em": em,
                    "f1": f1,
                    "level": sample.metadata.get("level"),
                    "type": sample.metadata.get("type"),
                    "error": error,
                },
            )
            if not args.no_traces:
                _write_jsonl_record(
                    ftrace,
                    {
                        "qid": sample.qid,
                        "context_doc_count": len(sample.context_docs),
                        "token_usage": token_usage,
                        "answer_token_usage": answer_token_usage,
                        "latency_ms": latency_ms,
                        "tree": tree_info,
                        "leaf_only": args.leaf_only,
                        "layer_information": str(layer_information)[:2000],
                        "error": error,
                    },
                )

    wall_s = time.perf_counter() - t0
    metrics = aggregate(em_list, f1_list)
    metrics.update(
        {
            "errors": error_count,
            "wall_clock_s": wall_s,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "prompt_tokens_total": usage.prompt_tokens,
            "completion_tokens_total": usage.completion_tokens,
            "answer_prompt_tokens_total": usage.prompt_tokens - build_prompt_tokens_total,
            "answer_completion_tokens_total": usage.completion_tokens - build_completion_tokens_total,
            "tree_build_time_s_total": build_time_s_total,
            "tree_load_time_s_total": tree_load_time_s_total,
            "tree_build_prompt_tokens_total": build_prompt_tokens_total,
            "tree_build_completion_tokens_total": build_completion_tokens_total,
            "tree_build_tokens_total": build_prompt_tokens_total + build_completion_tokens_total,
            "cached_tree_original_build_time_s_total": original_tree_build_time_s_total,
            "cached_tree_original_build_prompt_tokens_total": original_tree_build_prompt_tokens_total,
            "cached_tree_original_build_completion_tokens_total": original_tree_build_completion_tokens_total,
            "tree_cache_hits": tree_cache_hits,
            "tree_cache_misses": tree_cache_misses,
            "tree_cache_dir": str(tree_cache_dir),
            "tree_scope": "shared" if _uses_shared_corpus(args.dataset) else "question-local",
            "run_id": run_id,
        }
    )
    if _graphrag_bench_subset(args.dataset) is not None:
        metrics.update(_long_form_metrics_from_predictions(pred_path))
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {pred_path}")
    print(f"Metrics:     {metric_path}")
    return int(error_count > 0)


if __name__ == "__main__":
    raise SystemExit(main())
