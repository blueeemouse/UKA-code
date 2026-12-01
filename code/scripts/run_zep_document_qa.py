"""Run the isolated Zep/Graphiti Document-QA adapter."""
from __future__ import annotations
import argparse, asyncio, datetime as dt, importlib, json, re, sys
from dataclasses import replace
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.frames import load_frames
from ragbench.data.loaders.graphrag_bench import load_graphrag_bench
from ragbench.data.loaders.multihoprag import load_multihoprag
from ragbench.data.loaders.msrs import load_msrs_story
from ragbench.data.loaders.natural_questions_memory import load_natural_questions, load_nq_open, load_nq_rear
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.data.loaders.twowiki import load_twowiki
from ragbench.core.types import Sample
from ragbench.methods.memory.document_qa import apply_msrs_story_answer_profile

def load(path):
    with Path(path).open() as f: return yaml.safe_load(f)
def ref(section):
    p = Path(section["ref"]); data = load(p if p.is_absolute() else ROOT / p)
    data["config"] = {**(data.get("config") or {}), **(section.get("overrides") or {})}; return data
def safe(text): return re.sub(r"[^a-zA-Z0-9_.-]", "_", text)[:250]


def load_graph_state(path: Path) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError(f"Unsupported graph state file: {path}")
    if state.get("status") != "complete":
        raise ValueError(f"Graph state is not complete: {path}")
    if not state.get("group_ids"):
        raise ValueError(f"Graph state has no group_ids: {path}")
    return state


def save_graph_state(path: Path, *, exp_name: str, scope: str, run_id: str, cfg: dict, group_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "status": "complete",
        "dataset_name": exp_name,
        "scope": scope,
        "run_id": run_id,
        "neo4j_uri": cfg.get("neo4j_uri"),
        "neo4j_database": cfg.get("neo4j_database", "neo4j"),
        "group_ids": [str(group_id) for group_id in group_ids],
        "community_enabled": False,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--n-samples",type=int)
    ap.add_argument("--output-dir")
    ap.add_argument("--run-id", help="Explicit run identifier for reproducible variant output names.")
    ap.add_argument("--llm-model", help="Override answer/memory model name.")
    ap.add_argument("--tokenizer-model", help="Local tokenizer path used for ingestion/extraction budgeting.")
    ap.add_argument("--llm-base-url")
    ap.add_argument("--disable-thinking", action="store_true", help="Disable Qwen3.5 thinking for answer calls.")
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="Ingest documents and record prepare stats, then skip all QA search and answer calls.",
    )
    ap.add_argument("--embedding-base-url")
    ap.add_argument("--neo4j-uri", help="Override the Neo4j Bolt URI for this run.")
    ap.add_argument(
        "--max-corpus-docs",
        type=int,
        help="Smoke-only cap on shared corpus chunks; omitted for the full corpus.",
    )
    ap.add_argument(
        "--scope",
        choices=["sample", "subset", "shared"],
        default=None,
        help="Use shared/subset corpus lifecycle for shared-corpus datasets; otherwise sample.",
    )
    graph_state_group = ap.add_mutually_exclusive_group()
    graph_state_group.add_argument(
        "--save-graph-state",
        help="Write a runner-loadable graph state JSON after a complete ingest.",
    )
    graph_state_group.add_argument(
        "--no-save-graph-state",
        action="store_true",
        help="Do not write a graph state JSON for this run.",
    )
    graph_state_group.add_argument(
        "--load-graph-state",
        help="Load an existing graph state JSON and skip all ingestion.",
    )
    args=ap.parse_args()
    exp=load(args.config); method=ref(exp["method"]); dataset=ref(exp["dataset"]); llm=ref(exp["llm"])
    cfg=dict(method["config"]); dcfg=dict(dataset["config"])
    apply_msrs_story_answer_profile(
        cfg,
        {"answer_max_tokens", "answer_prompt", "answer_system_prompt"},
        dcfg,
        answer_stage=str(method.get("answer_stage", "external")),
    )
    if args.n_samples is not None: dcfg["n_samples"]=args.n_samples
    if args.max_corpus_docs is not None and dcfg.get("loader") in {"nq_open", "nq_rear"}:
        dcfg["corpus_max_docs"] = args.max_corpus_docs
    if args.llm_base_url: cfg["memory_llm_base_url"]=args.llm_base_url; llm["config"]["base_url"]=args.llm_base_url
    if args.llm_model: cfg["memory_llm_model"] = llm["config"]["model"] = args.llm_model
    if args.tokenizer_model: cfg["ingest_tokenizer_model"] = args.tokenizer_model
    if args.disable_thinking:
        cfg["answer_extra_body"] = {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
    if args.embedding_base_url: cfg["memory_embedding_base_url"] = args.embedding_base_url
    if args.neo4j_uri: cfg["neo4j_uri"] = args.neo4j_uri
    if dcfg["loader"] == "hotpotqa":
        samples = load_hotpotqa(dcfg["path"], n_samples=dcfg.get("n_samples"))
    elif dcfg["loader"] == "triviaqa":
        samples = load_triviaqa(
            dcfg["path"],
            n_samples=dcfg.get("n_samples"),
            max_search_results=int(dcfg.get("max_search_results", 10)),
        )
    elif dcfg["loader"] == "twowiki":
        samples = load_twowiki(dcfg["path"], n_samples=dcfg.get("n_samples"))
    elif dcfg["loader"] == "frames":
        samples = load_frames(
            dcfg["root"],
            split=str(dcfg.get("split", "test")),
            n_samples=dcfg.get("n_samples"),
            article_cache=dcfg.get("article_cache"),
            skip_missing_articles=bool(dcfg.get("skip_missing_articles", False)),
        )
    elif dcfg["loader"] == "graphrag_bench":
        samples = load_graphrag_bench(
            dcfg["root"],
            subset=str(dcfg["subset"]),
            n_samples=dcfg.get("n_samples"),
            max_chars=int(dcfg.get("chunk_chars", 1800)),
            overlap_chars=int(dcfg.get("chunk_overlap_chars", 200)),
        )
    elif dcfg["loader"] == "multihoprag":
        samples = load_multihoprag(
            dcfg["root"],
            n_samples=dcfg.get("n_samples"),
            max_chars=int(dcfg.get("chunk_chars", 1800)),
            overlap_chars=int(dcfg.get("chunk_overlap_chars", 200)),
            attach_corpus=True,
        )
    elif dcfg["loader"] == "msrs_story":
        samples = load_msrs_story(
            dcfg["root"],
            split=str(dcfg.get("split", "test")),
            n_samples=dcfg.get("n_samples"),
        )
    elif dcfg["loader"] == "nq_html":
        samples = load_natural_questions(
            dcfg["path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
        )
    elif dcfg["loader"] == "nq_open":
        samples = load_nq_open(
            dcfg["path"],
            dcfg["corpus_path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
            corpus_format=str(dcfg.get("corpus_format", "auto")),
            corpus_max_docs=dcfg.get("corpus_max_docs"),
        )
    elif dcfg["loader"] == "nq_rear":
        samples = load_nq_rear(
            dcfg["path"],
            dcfg["corpus_path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
            corpus_max_docs=dcfg.get("corpus_max_docs"),
        )
    else:
        raise ValueError(dcfg["loader"])
    scope = args.scope or dcfg.get("corpus_scope") or (
        "shared" if dcfg["loader"] in {"nq_open", "nq_rear"} else "sample"
    )
    if scope in {"subset", "shared"} and dcfg["loader"] not in {
        "graphrag_bench", "multihoprag", "msrs_story", "nq_open", "nq_rear"
    }:
        raise ValueError("--scope subset/shared is supported only with shared-corpus document-QA loaders")
    if args.max_corpus_docs is not None:
        if scope not in {"subset", "shared"}:
            raise ValueError("--max-corpus-docs requires --scope subset or --scope shared")
        if args.max_corpus_docs <= 0:
            raise ValueError("--max-corpus-docs must be positive")
        if samples:
            limited_docs = list(samples[0].context_docs[: args.max_corpus_docs])
            samples = [
                replace(
                    sample,
                    context_docs=limited_docs,
                    metadata={**sample.metadata, "smoke_corpus_doc_limit": args.max_corpus_docs},
                )
                for sample in samples
            ]
    out=Path(args.output_dir or exp.get("output_dir") or ROOT/"results"); seed=int(exp.get("seed",42)); name=Path(llm["config"]["model"]).name.lower()
    run_id = args.run_id or (
        f"zep_docqa__{exp['dataset_name']}__{name}__n{len(samples)}__"
        f"seed{seed}__top{cfg.get('top_k',5)}__{dt.datetime.now():%Y%m%d-%H%M}"
    )
    graph_state_path = None
    if args.load_graph_state:
        graph_state_path = Path(args.load_graph_state).resolve()
        loaded_state = load_graph_state(graph_state_path)
        if loaded_state.get("scope") != scope:
            raise ValueError(
                f"Graph state scope {loaded_state.get('scope')!r} does not match requested scope {scope!r}"
            )
        cfg["load_existing_graph"] = True
        cfg["_loaded_graph_state"] = loaded_state
        if loaded_state.get("neo4j_uri") and not args.neo4j_uri:
            cfg["neo4j_uri"] = loaded_state["neo4j_uri"]
        if loaded_state.get("neo4j_database"):
            cfg["neo4j_database"] = loaded_state["neo4j_database"]
        cfg["graph_state_path"] = str(graph_state_path)
    elif args.no_save_graph_state:
        cfg["load_existing_graph"] = False
        cfg["graph_state_path"] = None
    else:
        graph_state_path = Path(args.save_graph_state).resolve() if args.save_graph_state else (
            out / "metadata" / f"{run_id}.graph_state.json"
        )
        cfg["load_existing_graph"] = False
        cfg["graph_state_path"] = str(graph_state_path)
    # The isolated Neo4j container provides the default ``neo4j`` database.
    # Per-run isolation is provided by Graphiti's group_id, not by inventing a
    # database name (Neo4j does not create that database automatically).
    if cfg.get("neo4j_enabled") and not cfg.get("neo4j_database"): cfg["neo4j_database"]="neo4j"
    from ragbench.methods.memory.zep_document_qa import (
        async_run_document_qa,
        async_run_document_qa_global,
    )
    method_name = str(cfg.get("method_name", "zep_docqa"))
    if method_name not in {"zep_docqa", "zep_docqa_fact_only", "zep_docqa_no_entity_summary"}:
        raise ValueError(
            f"Unknown document-QA method_name {method_name!r}; expected "
            "'zep_docqa', 'zep_docqa_fact_only', or "
            "'zep_docqa_no_entity_summary'"
        )
    if method_name in {"zep_docqa_fact_only", "zep_docqa_no_entity_summary"}:
        from ragbench.methods.memory.zep_fact_only import (
            ZepFactOnlyContextRenderer,
            ZepNoEntitySummaryContextRenderer,
            async_run_document_qa_fact_only,
            async_run_document_qa_no_entity_summary,
        )
        if method_name == "zep_docqa_fact_only":
            fact_only_renderer = ZepFactOnlyContextRenderer(
                edge_limit=int(cfg.get("context_edges_limit", 2))
            )
            selected_runner = async_run_document_qa_fact_only
        else:
            fact_only_renderer = ZepNoEntitySummaryContextRenderer(
                edge_limit=int(cfg.get("context_edges_limit", 2)),
                episode_limit=(
                    None
                    if cfg.get("context_episodes_limit") is None
                    else int(cfg["context_episodes_limit"])
                ),
            )
            selected_runner = async_run_document_qa_no_entity_summary
    else:
        async_run_document_qa_fact_only = None
        fact_only_renderer = None
        selected_runner = async_run_document_qa
    print(f"Loaded {len(samples)} {exp['dataset_name']} samples; running {run_id}")
    cfg["prepare_only"] = bool(args.prepare_only)
    if scope in {"subset", "shared"}:
        if not samples:
            raise ValueError("Cannot run a subset-scoped benchmark with zero samples")
        # Keep the benchmark qid unchanged, but make duplicate question rows
        # distinguishable in traces and predictions (Novel contains one pair).
        qid_counts: dict[str, int] = {}
        for sample in samples:
            qid_counts[sample.qid] = qid_counts.get(sample.qid, 0) + 1
        for row_index, sample in enumerate(samples):
            if qid_counts[sample.qid] > 1:
                sample.sample_id = f"{sample.qid}__row{row_index:04d}"
        corpus_sample = Sample(
            qid=f"{exp['dataset_name']}::corpus",
            question="",
            answers=[],
            context_docs=list(samples[0].context_docs),
            metadata={
                "dataset": exp["dataset_name"],
                "subset": dcfg.get("subset"),
                "corpus_scope": scope,
                "smoke_corpus_doc_limit": args.max_corpus_docs,
            },
            sample_id=f"{exp['dataset_name']}::corpus",
        )
        metrics=asyncio.run(
            async_run_document_qa_global(
                samples,
                corpus_sample,
                cfg,
                out,
                run_id,
                corpus_scope=scope,
                context_renderer=fact_only_renderer,
                prepare_only=args.prepare_only,
            )
        )
    else:
        metrics=asyncio.run(
            selected_runner(
                samples, cfg, out, run_id
            )
        )
    if not args.load_graph_state and graph_state_path is not None:
        save_graph_state(
            graph_state_path,
            exp_name=exp["dataset_name"],
            scope=scope,
            run_id=run_id,
            cfg=cfg,
            group_ids=list(metrics.get("graph_group_ids", [])),
        )
    (out/"logs").mkdir(parents=True,exist_ok=True); (out/"logs"/f"{run_id}.config.json").write_text(json.dumps({"experiment":exp,"method_config":cfg,"dataset_config":dcfg,"llm_config":llm["config"]},indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
