"""Run a small real Graphiti/Neo4j smoke for Zep I09."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.core.types import Sample
from ragbench.methods.memory._run_zep_async import async_run


def build_sample(scenario: str, sample_id_override: str | None = None) -> Sample:
    second_turn = (
        "I now live in Boston."
        if scenario == "same_relation_update"
        else "Actually, I moved to Boston."
    )
    sample_id = sample_id_override or f"i09-neo4j-smoke-{scenario}"
    turns = [
        {
            "turn_id": "1",
            "speaker": "Alice",
            "content": "I live in New York.",
            "timestamp": "2023/01/01 (Sun) 10:00",
        },
        {
            "turn_id": "2",
            "speaker": "Alice",
            "content": second_turn,
            "timestamp": "2023/01/02 (Mon) 10:00",
        },
        {
            "turn_id": "3",
            "speaker": "Alice",
            "content": "I visited Paris in 2020.",
            "timestamp": "2023/01/03 (Tue) 10:00",
        },
        {
            "turn_id": "4",
            "speaker": "Alice",
            "content": "I visited London in 2023.",
            "timestamp": "2023/01/04 (Wed) 10:00",
        },
    ]
    questions = [
        "Where does Alice live now?",
        "Where did Alice live before moving?",
        "Where did Alice visit in 2020?",
        "Where did Alice visit in 2023?",
    ]
    qa_items = [
        {
            "qid": f"i09-smoke-q{i}",
            "question": question,
            "answers": [],
            "category": "smoke",
        }
        for i, question in enumerate(questions, start=1)
    ]
    return Sample(
        qid=sample_id,
        question=questions[0],
        answers=[],
        sample_id=sample_id,
        metadata={"speaker_a": "Alice", "speaker_b": "Bob"},
        qa_items=qa_items,
        conversation_turns=turns,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="zep_i09_neo4j_smoke_8007")
    parser.add_argument(
        "--scenario",
        choices=("explicit_move", "same_relation_update"),
        default="explicit_move",
    )
    parser.add_argument("--sample-id")
    parser.add_argument(
        "--maintenance-policy",
        choices=(
            "native",
            "no_invalidation",
            "guarded_invalidation",
            "no_temporal_versioning",
        ),
        default="guarded_invalidation",
    )
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8007/v1")
    parser.add_argument("--embedding-base-url", default="http://127.0.0.1:7999/v1")
    parser.add_argument("--neo4j-uri", default="bolt://127.0.0.1:7747")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    method_config = {
        "top_k": 10,
        "method_name": f"zep_i09_{args.maintenance_policy}_smoke",
        "maintenance_policy": args.maintenance_policy,
        "memory_llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
        "memory_llm_base_url": args.llm_base_url,
        "memory_llm_api_key": "EMPTY",
        "memory_llm_max_tokens": 2048,
        "memory_embedding_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
        "memory_embedding_base_url": args.embedding_base_url,
        "memory_embedding_api_key": "EMPTY",
        "memory_embedding_dim": 384,
        "falkordb_embedded": False,
        "neo4j_enabled": True,
        "neo4j_uri": args.neo4j_uri,
        "neo4j_user": "neo4j",
        "neo4j_password": "neo4jneo4j",
        "neo4j_database": "neo4j",
        "reset_on_init": True,
        "use_bulk": False,
        "skip_community": True,
        "memory_llm_temperature": 0.0,
        "answer_max_tokens": 64,
        "temperature": 0.0,
    }
    metrics = await async_run(
        [build_sample(args.scenario, args.sample_id)],
        method_config,
        args.output_dir,
        args.run_id,
        include_categories=None,
    )
    print(metrics)


if __name__ == "__main__":
    parsed = parse_args()
    asyncio.run(run(parsed))
