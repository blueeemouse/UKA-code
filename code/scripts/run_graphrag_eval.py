"""Build and evaluate Microsoft GraphRAG on HotpotQA, TriviaQA, or GraphRAG-Bench."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.core.types import Sample
from ragbench.data.loaders.nq_rear import load_nq_rear
from ragbench.data.loaders.bamboogle import (
    DEFAULT_PARQUET as DEFAULT_BAMBOOGLE_PARQUET,
    load_bamboogle,
)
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
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.two_wiki_multihop import (
    DEFAULT_ROOT as DEFAULT_2WIKI_ROOT,
    load_2wiki_multihop,
)
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.metrics.em_f1 import aggregate, best_score


DEFAULTS = {
    "hotpotqa_parquet": "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet",
    "triviaqa_parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "bamboogle_parquet": str(DEFAULT_BAMBOOGLE_PARQUET),
    "graphrag_bench_root": str(DEFAULT_GRAPHRAG_BENCH_ROOT),
    "multihoprag_root": str(DEFAULT_MULTIHOPRAG_ROOT),
    "two_wiki_root": str(DEFAULT_2WIKI_ROOT),
    "frames_root": str(DEFAULT_FRAMES_ROOT),
    "frames_article_cache": str(DEFAULT_FRAMES_ROOT / "wiki_articles.jsonl"),
    "llm_base_url": "http://localhost:8001/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "embed_base_url": "http://localhost:8003/v1",
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "workspace_dir": str(ROOT / "workspaces" / "graphrag"),
    "ms_graphrag_root": "/raid5/zhiyangli/CompareMethod/MS-GraphRAG",
    "prompt_dir": "/raid5/zhiyangli/CompareMethod/MS-GraphRAG/prompts",
    "n": 1000,
    "max_search_results": 10,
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


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return [value]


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
    parser.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    parser.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    parser.add_argument("--embed-base-url", default=DEFAULTS["embed_base_url"])
    parser.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    parser.add_argument("--embed-device", default=None)
    parser.add_argument("--workspace-dir", default=DEFAULTS["workspace_dir"])
    parser.add_argument("--ms-graphrag-root", default=DEFAULTS["ms_graphrag_root"])
    parser.add_argument("--prompt-dir", default=DEFAULTS["prompt_dir"])
    parser.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    parser.add_argument("--query-method", choices=["local", "global", "basic", "hybrid"], default="hybrid")
    parser.add_argument("--community-level", type=int, default=2)
    parser.add_argument("--response-type", default="Single Short Answer")
    parser.add_argument("--index-method", choices=["standard", "fast"], default="standard")
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--llm-max-tokens", type=int, default=512)
    parser.add_argument(
        "--community-report-max-tokens",
        type=int,
        default=2048,
        help=(
            "Completion-token budget while indexing community reports. "
            "Kept separate from the short-answer query budget so local models "
            "can finish GraphRAG's structured JSON response."
        ),
    )
    parser.add_argument("--llm-timeout", type=int, default=120)
    parser.add_argument("--index-timeout", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-community-reports", action="store_true")
    parser.add_argument("--start-embedding-server", action="store_true")
    parser.add_argument("--embedding-server-port", type=int, default=8003)
    parser.add_argument("--sync-ms-input", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hybrid-max-docs", type=int, default=12)
    parser.add_argument("--hybrid-max-entities", type=int, default=40)
    parser.add_argument("--hybrid-max-relationships", type=int, default=20)
    parser.add_argument("--hybrid-context-chars", type=int, default=14000)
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


def _load_samples(args: argparse.Namespace) -> tuple[list[Sample], str]:
    n_samples = None if args.n < 0 else args.n
    if args.dataset == "nq-rear":
        questions = getattr(args, "nq_questions", "/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear.json")
        corpus = getattr(args, "nq_corpus", "/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear_corpus.json")
        return load_nq_rear(questions, corpus, n_samples=n_samples), questions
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
                max_chars=args.chunk_size * 3,
                overlap_chars=args.chunk_overlap * 3,
            ),
            str(Path(args.multihoprag_root) / "MultiHopRAG.json"),
        )

    parquet = args.parquet
    if args.dataset == "bamboogle":
        parquet = parquet or DEFAULTS["bamboogle_parquet"]
        return load_bamboogle(parquet, n_samples=n_samples), parquet

    if parquet is None:
        parquet = DEFAULTS["hotpotqa_parquet"] if args.dataset == "hotpotqa" else DEFAULTS["triviaqa_parquet"]
    if args.dataset == "hotpotqa":
        return load_hotpotqa(parquet, n_samples=n_samples), parquet
    return (
        load_triviaqa(parquet, n_samples=n_samples, max_search_results=args.max_search_results),
        parquet,
    )


def _safe_name(text: str, fallback: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in text.strip())[:80].strip("_")
    return cleaned or fallback


def _sample_documents(samples: list[Sample], dataset: str) -> list[dict[str, Any]]:
    seen: set[str] = set()
    dedupe = (
        dataset in {"hotpotqa", "frames"}
        or _is_2wiki(dataset)
        or _is_multihoprag(dataset)
        or dataset == "nq-rear"
        or _graphrag_bench_subset(dataset) is not None
    )
    records: list[dict[str, Any]] = []
    seen_context_lists: set[int] = set()
    for sample in samples:
        if dedupe and id(sample.context_docs) in seen_context_lists:
            continue
        seen_context_lists.add(id(sample.context_docs))
        for i, doc in enumerate(sample.context_docs):
            text = doc.text.strip()
            if not text:
                continue
            key = f"{doc.title or doc.doc_id}\n{text}"
            if dedupe and key in seen:
                continue
            seen.add(key)
            title = str(doc.title or doc.doc_id or f"{sample.qid}_{i}")
            records.append(
                {
                    "source_doc_id": f"{len(records):06d}",
                    "qid": sample.qid,
                    "doc_id": doc.doc_id,
                    "title": title,
                    "text": text,
                    "metadata": doc.metadata,
                }
            )
    return records


def _write_input(samples: list[Sample], input_dir: Path, dataset: str) -> dict[str, Any]:
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    records = _sample_documents(samples, dataset)
    corpus_path = input_dir / f"{dataset}_n{len(samples)}_external_knowledge.txt"
    with corpus_path.open("w", encoding="utf-8") as fout:
        fout.write(f"Dataset: {dataset}\n")
        fout.write(f"Sample count: {len(samples)}\n")
        fout.write(f"External knowledge document count: {len(records)}\n\n")
        for record in records:
            fout.write("=== SOURCE DOCUMENT START ===\n")
            fout.write(f"Source document id: {record['source_doc_id']}\n")
            fout.write(f"Source question id: {record['qid']}\n")
            fout.write(f"Document ID: {record['doc_id']}\n")
            fout.write(f"Title: {record['title']}\n\n")
            fout.write(f"{record['text']}\n")
            fout.write("=== SOURCE DOCUMENT END ===\n\n")

    metadata_dir = input_dir.parent
    source_path = metadata_dir / "source_documents.jsonl"
    with source_path.open("w", encoding="utf-8") as fout:
        for record in records:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    qid_to_docs: dict[str, list[str]] = {}
    for record in records:
        qid_to_docs.setdefault(record["qid"], []).append(record["source_doc_id"])
    (metadata_dir / "qid_to_source_docs.json").write_text(
        json.dumps(qid_to_docs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "documents": len(records),
        "samples": len(samples),
        "corpus_file": str(corpus_path),
        "source_documents_file": str(source_path),
    }


def _sync_ms_input(workspace_input: Path, ms_graphrag_root: Path) -> None:
    target = ms_graphrag_root / "input"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(workspace_input, target)


def _copy_prompts(prompt_dir: Path, workspace: Path) -> None:
    target = workspace / "prompts"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(prompt_dir, target)


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    llm_common = {
        "type": "litellm",
        "model_provider": "openai",
        "model": args.llm_model,
        "auth_method": "api_key",
        "api_key": "EMPTY",
        "api_base": args.llm_base_url,
        "call_args": {
            "temperature": 0.0,
            "max_tokens": args.llm_max_tokens,
            "timeout": args.llm_timeout,
        },
        "retry": {"type": "exponential_backoff", "max_attempts": 1},
    }
    community_report_llm = {
        **llm_common,
        "call_args": {
            **llm_common["call_args"],
            "max_tokens": max(args.llm_max_tokens, args.community_report_max_tokens),
        },
    }
    embed_common = {
        "type": "litellm",
        "model_provider": "openai",
        "model": args.embed_model,
        "auth_method": "api_key",
        "api_key": "EMPTY",
        "api_base": args.embed_base_url,
        "retry": {"type": "exponential_backoff", "max_attempts": 3},
    }
    settings = {
        "completion_models": {
            "default_completion_model": llm_common,
            "community_report_completion_model": community_report_llm,
        },
        "embedding_models": {"default_embedding_model": embed_common},
        "input": {"type": "text"},
        "concurrent_requests": 4,
        "chunking": {
            "type": "tokens",
            "size": args.chunk_size,
            "overlap": args.chunk_overlap,
            "encoding_model": "cl100k_base",
        },
        "input_storage": {"type": "file", "base_dir": "input"},
        "output_storage": {"type": "file", "base_dir": "output"},
        "reporting": {"type": "file", "base_dir": "logs"},
        "cache": {"type": "json", "storage": {"type": "file", "base_dir": "cache"}},
        "vector_store": {"type": "lancedb", "db_uri": "output/lancedb"},
        "embed_text": {"embedding_model_id": "default_embedding_model"},
        "extract_graph": {
            "completion_model_id": "default_completion_model",
            "prompt": "prompts/extract_graph.txt",
            "entity_types": ["organization", "person", "geo", "event"],
            "max_gleanings": 1,
        },
        "summarize_descriptions": {
            "completion_model_id": "default_completion_model",
            "prompt": "prompts/summarize_descriptions.txt",
            "max_length": 500,
        },
        "extract_graph_nlp": {"text_analyzer": {"extractor_type": "regex_english"}},
        "cluster_graph": {"max_cluster_size": 50, "use_lcc": getattr(args, "cluster_use_lcc", True)},
        "prune_graph": {"min_node_freq": 2, "min_node_degree": 1, "lcc_only": False},
        "extract_claims": {"enabled": False},
        "community_reports": {
            "completion_model_id": "community_report_completion_model",
            "graph_prompt": "prompts/community_report_graph.txt",
            "text_prompt": "prompts/community_report_text.txt",
            "max_length": 512,
            "max_input_length": 1500,
        },
        "snapshots": {"graphml": False, "embeddings": False},
        "local_search": {
            "completion_model_id": "default_completion_model",
            "embedding_model_id": "default_embedding_model",
            "prompt": "prompts/local_search_system_prompt.txt",
        },
        "global_search": {
            "completion_model_id": "default_completion_model",
            "map_prompt": "prompts/global_search_map_system_prompt.txt",
            "reduce_prompt": "prompts/global_search_reduce_system_prompt.txt",
            "knowledge_prompt": "prompts/global_search_knowledge_system_prompt.txt",
        },
        "basic_search": {
            "completion_model_id": "default_completion_model",
            "embedding_model_id": "default_embedding_model",
            "prompt": "prompts/basic_search_system_prompt.txt",
        },
    }
    if args.skip_community_reports:
        settings["workflows"] = [
            "load_input_documents",
            "create_base_text_units",
            "create_final_documents",
            "extract_graph_nlp",
            "prune_graph",
            "finalize_graph",
            "create_communities",
            "create_final_text_units",
            "generate_text_embeddings",
        ]
        settings["embed_text"]["names"] = ["text_unit_text", "entity_description"]
    if args.dataset == "bamboogle":
        settings["prune_graph"]["min_node_freq"] = 1
        settings["prune_graph"]["min_node_degree"] = 0
    return settings


def prepare_workspace(args: argparse.Namespace, samples: list[Sample]) -> Path:
    workspace = Path(args.workspace_dir) / args.dataset / f"n{len(samples)}"
    workspace.mkdir(parents=True, exist_ok=True)
    for stale_dir in (workspace / "output", workspace / "logs"):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    stats = _write_input(samples, workspace / "input", args.dataset)
    if args.sync_ms_input:
        _sync_ms_input(workspace / "input", Path(args.ms_graphrag_root))
    _copy_prompts(Path(args.prompt_dir), workspace)
    (workspace / "settings.yaml").write_text(yaml.safe_dump(_settings(args), sort_keys=False), encoding="utf-8")
    (workspace / ".env").write_text("GRAPHRAG_API_KEY=EMPTY\n", encoding="utf-8")
    (workspace / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return workspace


def _wait_for_http(url: str, proc: subprocess.Popen[str], log_path: Path, timeout_s: int = 60) -> None:
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"Embedding server exited early with code {proc.returncode}.\n{log_tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
        time.sleep(1)
    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise RuntimeError(f"Embedding server did not become ready at {url}: {last_error}\n{log_tail}")


def _start_embedding_server(args: argparse.Namespace, workspace: Path) -> subprocess.Popen[str]:
    log_dir = workspace / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "embedding-server.log"
    cmd = [
        "/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python",
        str(ROOT / "scripts" / "serve_openai_embeddings.py"),
        "--model",
        args.embed_model,
        "--port",
        str(args.embedding_server_port),
    ]
    if args.embed_device:
        cmd.extend(["--device", args.embed_device])
    log_fp = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, text=True)
    _wait_for_http(f"http://127.0.0.1:{args.embedding_server_port}/v1/models", proc, log_path)
    return proc


def run_index(workspace: Path, args: argparse.Namespace) -> None:
    env_graphrag = Path(sys.executable).with_name("graphrag")
    graphrag_bin = str(env_graphrag) if env_graphrag.exists() else shutil.which("graphrag") or "graphrag"
    cmd = [graphrag_bin, "index", "--root", str(workspace), "--method", args.index_method]
    env = dict(os.environ)
    nltk_paths = [
        str(ROOT / "workspaces" / "nltk_data"),
        "/raid5/zhiyangli/nltk_data",
        "/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data",
    ]
    existing = env.get("NLTK_DATA")
    if existing:
        nltk_paths.append(existing)
    env["NLTK_DATA"] = os.pathsep.join(nltk_paths)
    subprocess.run(cmd, check=True, env=env, timeout=args.index_timeout)


def _load_query_engine(method: str):
    from graphrag.cli.query import run_basic_search, run_global_search, run_local_search

    if method == "local":
        return run_local_search
    if method == "global":
        return run_global_search
    return run_basic_search


class GraphRAGContext:
    def __init__(self, workspace: Path) -> None:
        output = workspace / "output"
        self.text_units = self._read_parquet(output / "text_units.parquet")
        self.entities = self._read_parquet(output / "entities.parquet")
        self.relationships = self._read_parquet(output / "relationships.parquet")
        self.entity_lookup = {
            str(row.get("id")): row
            for row in self.entities.to_dict("records")
        }
        self.relationship_lookup = {
            str(row.get("id")): row
            for row in self.relationships.to_dict("records")
        }
        self.text_units_by_qid: dict[str, list[dict[str, Any]]] = {}
        for row in self.text_units.to_dict("records"):
            text = str(row.get("text", ""))
            for qid in re.findall(r"Source question id:\s*([^\s]+)", text):
                self.text_units_by_qid.setdefault(qid, []).append(row)

    @staticmethod
    def _read_parquet(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def subgraph_for_qid(
        self,
        qid: str,
        max_entities: int,
        max_relationships: int,
        selected_titles: set[str] | None = None,
    ) -> dict[str, Any]:
        units = self.text_units_by_qid.get(qid, [])
        if not units and selected_titles:
            all_units = self.text_units.to_dict("records")
            units = [
                unit
                for unit in all_units
                if any(title in str(unit.get("text", "")).lower() for title in selected_titles)
            ]
        if selected_titles:
            units = [
                unit
                for unit in units
                if any(title in str(unit.get("text", "")).lower() for title in selected_titles)
            ]
        entity_ids: list[str] = []
        relationship_ids: list[str] = []
        for unit in units:
            entity_ids.extend(str(x) for x in _as_list(unit.get("entity_ids")) if x)
            relationship_ids.extend(str(x) for x in _as_list(unit.get("relationship_ids")) if x)

        seen_entities: set[str] = set()
        entities: list[dict[str, Any]] = []
        for entity_id in entity_ids:
            if entity_id in seen_entities:
                continue
            row = self.entity_lookup.get(entity_id)
            if row is None:
                continue
            seen_entities.add(entity_id)
            entities.append(row)
            if len(entities) >= max_entities:
                break

        seen_relationships: set[str] = set()
        relationships: list[dict[str, Any]] = []
        for relationship_id in relationship_ids:
            if relationship_id in seen_relationships:
                continue
            row = self.relationship_lookup.get(relationship_id)
            if row is None:
                continue
            seen_relationships.add(relationship_id)
            relationships.append(row)
            if len(relationships) >= max_relationships:
                break

        return {"text_units": units, "entities": entities, "relationships": relationships}


def _format_hybrid_context(
    sample: Sample,
    graph_context: GraphRAGContext | None,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any]]:
    parts: list[str] = []
    source_docs = _select_hybrid_docs(sample, args.hybrid_max_docs)
    selected_titles = {
        str(doc.title or doc.doc_id or "").lower()
        for doc in source_docs
        if str(doc.title or doc.doc_id or "").strip()
    }
    parts.append("Source documents for the current question:")
    for i, doc in enumerate(source_docs, start=1):
        title = doc.title or doc.doc_id or f"Document {i}"
        parts.append(
            f"[Doc {i}] Title: {title}\n"
            f"Document ID: {doc.doc_id}\n"
            f"Source question id: {sample.qid}\n"
            f"{doc.text.strip()}"
        )

    subgraph = {"text_units": [], "entities": [], "relationships": []}
    if graph_context is not None:
        subgraph = graph_context.subgraph_for_qid(
            sample.qid,
            args.hybrid_max_entities,
            args.hybrid_max_relationships,
            selected_titles,
        )
        if subgraph["entities"]:
            parts.append("Graph entities from this question's text units:")
            for row in subgraph["entities"]:
                title = str(row.get("title", "")).strip()
                etype = str(row.get("type", "")).strip()
                description = str(row.get("description", "")).strip()
                parts.append(f"- {title} ({etype}): {description}".strip())
        if subgraph["relationships"]:
            parts.append("Graph relationships from this question's text units:")
            for row in subgraph["relationships"]:
                source = str(row.get("source", "")).strip()
                target = str(row.get("target", "")).strip()
                description = str(row.get("description", "")).strip()
                parts.append(f"- {source} -> {target}: {description}".strip())

    context = "\n\n".join(part for part in parts if part.strip())
    if len(context) > args.hybrid_context_chars:
        context = context[: args.hybrid_context_chars]
    meta = {
        "source_doc_count": len(source_docs),
        "graph_text_unit_count": len(subgraph["text_units"]),
        "graph_entity_count": len(subgraph["entities"]),
        "graph_relationship_count": len(subgraph["relationships"]),
        "context_chars": len(context),
    }
    return context, meta


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "by",
    "for",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "with",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _select_hybrid_docs(sample: Sample, limit: int) -> list[Any]:
    docs = list(sample.context_docs)
    if not docs or limit <= 0:
        return []

    question_tokens = _tokens(sample.question)
    scored: list[tuple[int, int, Any]] = []
    for index, doc in enumerate(docs):
        title = str(doc.title or doc.doc_id or "")
        doc_tokens = _tokens(f"{title} {doc.text}")
        score = len(question_tokens & doc_tokens)
        scored.append((score, -index, doc))
    ranked = [doc for _, _, doc in sorted(scored, reverse=True)]

    title_to_doc = {
        str(doc.title or doc.doc_id or "").lower(): doc
        for doc in docs
        if str(doc.title or doc.doc_id or "").strip()
    }
    selected: list[Any] = []
    selected_ids: set[int] = set()

    def add(doc: Any) -> None:
        if id(doc) in selected_ids or len(selected) >= limit:
            return
        selected.append(doc)
        selected_ids.add(id(doc))

    bridge_like = not _is_yes_no_question(sample.question)
    seed_docs = ranked[:2] if bridge_like else ranked

    for doc in seed_docs:
        if len(selected) >= limit:
            break
        add(doc)
        text = doc.text.lower()
        for title, linked_doc in title_to_doc.items():
            if len(selected) >= limit:
                break
            if linked_doc is doc:
                continue
            if title and title in text:
                add(linked_doc)

    min_docs = min(3, len(docs), limit)
    if not bridge_like or len(selected) < min_docs:
        for doc in ranked:
            if len(selected) >= limit or (bridge_like and len(selected) >= min_docs):
                break
            add(doc)
    return selected


def _is_yes_no_question(question: str) -> bool:
    first = question.strip().split(maxsplit=1)[0].lower() if question.strip() else ""
    return first in {
        "are",
        "is",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "has",
        "have",
        "had",
    }


def _metric_tokens(text: str) -> list[str]:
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


def _query_hybrid(
    workspace: Path,
    args: argparse.Namespace,
    sample: Sample,
    graph_context: GraphRAGContext | None,
    usage: UsageCounter,
) -> tuple[str, Any, float]:
    from openai import OpenAI

    context, meta = _format_hybrid_context(sample, graph_context, args)
    if _graphrag_bench_subset(args.dataset) is not None:
        answer_format = (
            "Return a grounded answer using the relevant evidence. For factual questions, "
            "answer concisely; for summarization, reasoning, or generation questions, use "
            "one compact paragraph."
        )
    else:
        answer_format = (
            "This is a yes/no question. Return exactly yes or no."
            if _is_yes_no_question(sample.question)
            else (
                "This is not a yes/no question. Return the requested entity, title, "
                "date, number, or phrase. Do not return yes, no, or a distractor that "
                "matches only one part of the question."
            )
        )
    client = OpenAI(api_key="EMPTY", base_url=args.llm_base_url)
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=args.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using only the provided source documents and graph facts. "
                    "Some source documents are distractors. Satisfy all constraints in the question "
                    "before choosing an answer, especially bridge questions that require linking "
                    "two facts across documents. Treat source documents as primary evidence and "
                    "graph facts as secondary evidence. For bridge questions, first identify the "
                    "intermediate entity from the clue document, then answer the requested property "
                    "of that same entity. Do not answer with a distractor document title that merely "
                    "matches the requested property words but is not linked to the clue entity. "
                    "Return only the concise final answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{answer_format}\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {sample.question}\nAnswer:"
                ),
            },
        ],
        temperature=0,
        max_tokens=args.llm_max_tokens,
        timeout=args.llm_timeout,
    )
    usage.add(response)
    answer = response.choices[0].message.content.strip()
    meta["workspace"] = str(workspace)
    return answer, meta, (time.perf_counter() - t0) * 1000


def _query(
    workspace: Path,
    args: argparse.Namespace,
    sample: Sample,
    graph_context: GraphRAGContext | None,
    usage: UsageCounter,
) -> tuple[str, Any, float]:
    if args.query_method == "hybrid":
        return _query_hybrid(workspace, args, sample, graph_context, usage)

    if args.query_method == "local" and (
        getattr(args, "local_search_prompt", None)
        or getattr(args, "include_unclustered_entities", False)
    ):
        from scripts.graphrag_local_query import query_local
        t0 = time.perf_counter()
        response, context = query_local(workspace, args, sample.question)
        return str(response).strip(), context, (time.perf_counter() - t0) * 1000

    engine = _load_query_engine(args.query_method)
    question = sample.question
    t0 = time.perf_counter()
    if args.query_method == "local":
        response, context = engine(
            None,
            workspace,
            args.community_level,
            args.response_type,
            False,
            question,
            False,
        )
    elif args.query_method == "global":
        response, context = engine(
            None,
            workspace,
            args.community_level,
            False,
            args.response_type,
            False,
            question,
            False,
        )
    else:
        response, context = engine(None, workspace, args.response_type, False, question, False)
    return str(response).strip(), context, (time.perf_counter() - t0) * 1000


def run_queries(workspace: Path, samples: list[Sample], args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    predictions_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    traces_dir = output_dir / "traces"
    for directory in (predictions_dir, metrics_dir, traces_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pred_path = predictions_dir / f"{run_id}.jsonl"
    trace_path = traces_dir / f"{run_id}.jsonl"
    metric_path = metrics_dir / f"{run_id}.json"

    em_list: list[float] = []
    f1_list: list[float] = []
    latencies: list[float] = []
    usage = UsageCounter()
    graph_context = GraphRAGContext(workspace) if args.query_method == "hybrid" else None
    t0 = time.perf_counter()

    with pred_path.open("w", encoding="utf-8") as fpred, trace_path.open("w", encoding="utf-8") as ftrace:
        for sample in tqdm(samples, desc=run_id):
            try:
                prediction, context, latency_ms = _query(workspace, args, sample, graph_context, usage)
                error = None
                latencies.append(latency_ms)
            except Exception as exc:
                prediction = ""
                context = None
                latency_ms = None
                error = repr(exc)

            em, f1 = best_score(prediction, sample.answers)
            em_list.append(em)
            f1_list.append(f1)
            fpred.write(
                json.dumps(
                    {
                        "qid": sample.qid,
                        "question": sample.question,
                        "gold_answers": sample.answers,
                        "prediction": prediction,
                        "em": em,
                        "f1": f1,
                        "level": sample.metadata.get("level"),
                        "type": sample.metadata.get("type"),
                        "error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if not args.no_traces:
                ftrace.write(
                    json.dumps(
                        {
                            "qid": sample.qid,
                            "query_method": args.query_method,
                            "latency_ms": latency_ms,
                            "context": str(context)[:12000] if context is not None else None,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metrics = aggregate(em_list, f1_list)
    metrics.update(
        {
            "wall_clock_s": time.perf_counter() - t0,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "prompt_tokens_total": usage.prompt_tokens,
            "completion_tokens_total": usage.completion_tokens,
            "run_id": run_id,
            "query_method": args.query_method,
            "workspace": str(workspace),
        }
    )
    if _graphrag_bench_subset(args.dataset) is not None:
        metrics.update(_long_form_metrics_from_predictions(pred_path))
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    args = parse_args()
    samples, parquet = _load_samples(args)
    if args.start_embedding_server:
        args.embed_base_url = f"http://127.0.0.1:{args.embedding_server_port}/v1"
    run_id = args.run_id or (
        f"graphrag_{args.query_method}__{args.dataset}__qwen25-7b-instruct__"
        f"n{len(samples)}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )

    print(f"[1/4] Loaded {len(samples)} {args.dataset} samples from {parquet}")
    workspace = Path(args.workspace_dir) / args.dataset / f"n{len(samples)}"
    if not args.skip_prepare:
        workspace = prepare_workspace(args, samples)
        manifest = (workspace / "manifest.json").read_text(encoding="utf-8")
        print(f"[2/4] Prepared GraphRAG workspace at {workspace}: {manifest}")
    else:
        print(f"[2/4] Reusing GraphRAG workspace at {workspace}")

    if args.prepare_only:
        print("Prepare-only requested; stopping before index/query.")
        return 0

    server_proc = None
    try:
        if args.start_embedding_server:
            print(f"      starting embedding server on port {args.embedding_server_port}")
            server_proc = _start_embedding_server(args, workspace)
        if not args.skip_index:
            print(f"[3/4] Building GraphRAG index in {workspace}")
            run_index(workspace, args)
        else:
            print(f"[3/4] Reusing existing GraphRAG index in {workspace}")

        print(f"[4/4] Running {args.query_method} search -> run_id={run_id}")
        metrics = run_queries(workspace, samples, args, run_id)
        print("\n=== Metrics ===")
        print(json.dumps(metrics, indent=2))
        print(f"\nPredictions: {Path(args.output_dir) / 'predictions' / (run_id + '.jsonl')}")
        print(f"Metrics:     {Path(args.output_dir) / 'metrics' / (run_id + '.json')}")
        return 0
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
