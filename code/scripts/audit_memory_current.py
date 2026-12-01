"""Read-only audit for current timestamped-input memory reports and traces."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("/raid5/zhiyangli/LLM-KnowledgeArena-Results")
SPECS = [
    ("locomo", "naive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "rerank_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "subquery_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "adaptive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "ircot__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "rat__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "raptor__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("locomo", "graphrag_ms__locomo__qwen25-7b__ctx-ts-v1__20260918-embed8017"),
    ("mab_lme", "naive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "rerank_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "subquery_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "adaptive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "ircot__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "rat__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "raptor__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu"),
    ("mab_lme", "graphrag_ms__mab_lme__qwen25-7b__ctx-ts-v1__20260918-embed8017"),
]

MEMORY_SPECS = [
    ("locomo", "mem0", "mem0__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1132"),
    ("locomo", "mem0_g", "mem0_g_neo4j__locomo__qwen2.5-7b-instruct__seed42__top10__20260810-1000"),
    ("locomo", "memgpt_letta", "memgpt_letta__locomo__qwen25-7b__llm8011__archival-agentic-qa-full__20260914"),
    ("locomo", "MemoryBank", "memorybank__locomo__qwen2.5-7b-instruct__seed42__top10__20260708-1814"),
    ("locomo", "Zep", "zep__locomo__qwen2.5-7b-instruct__seed42__top10__20260822-1717"),
    ("locomo", "A-MEM", "amem__locomo__qwen2.5-7b-instruct__seed42__top10__20260721-0411"),
    ("locomo", "MemoryOS", "memoryos__locomo__qwen25-7b-instruct__seed42__top10__20260914-mem0env"),
    ("locomo", "MemoChat", "memochat__locomo__qwen2.5-7b-instruct__seed42__top10__20260720-1150"),
    ("mab_lme", "mem0", "mem0__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041"),
    ("mab_lme", "mem0_g", "mem0_g_neo4j__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260810-1000"),
    ("mab_lme", "memgpt_letta", "memgpt_letta__mab-lme__qwen25-7b__llm8011__archival-agentic-qa-full__20260914"),
    ("mab_lme", "MemoryBank", "memorybank__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1151"),
    ("mab_lme", "Zep", "zep__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260822-2350"),
    ("mab_lme", "A-MEM", "amem__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260811-1123"),
    ("mab_lme", "MemoryOS", "memoryos__mab_lme__qwen25-7b__full__8008__20260911"),
    ("mab_lme", "MemoChat", "memochat__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1310"),
]


def load_mab_categories() -> dict[tuple[str, str], str]:
    result = {}
    path = Path("/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl")
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            for qa in row["qa_items"]:
                result[(str(row["sample_id"]), str(qa["qid"]))] = qa["metadata"]["question_type"]
    return result


def main() -> None:
    mab_categories = load_mab_categories()
    print("CATEGORY_F1")
    for benchmark, stem in SPECS:
        payload = json.loads((ROOT / "reports" / f"{stem}.memory_eval.json").read_text())
        if benchmark == "locomo":
            values = {
                key: value["lexical"]["f1"]
                for key, value in payload["statistics"]["categories_simplified"].items()
            }
            formatted = " ".join(f"C{key}={values[key]:.6f}" for key in sorted(values, key=int))
            print(stem, f"n={payload['statistics']['overall_simplified']['n']}", formatted)
        else:
            sums: defaultdict[str, float] = defaultdict(float)
            counts: defaultdict[str, int] = defaultdict(int)
            for record in payload["records"]:
                key = (str(record["sample_id"]), str(record["qid"]))
                category = mab_categories[key]
                sums[category] += float(record["metrics_simplified"]["lexical"]["f1"])
                counts[category] += 1
            overall = sum(sums.values()) / sum(counts.values())
            formatted = " ".join(
                f"{category}={sums[category] / counts[category]:.6f}({counts[category]})"
                for category in sorted(counts)
            )
            print(stem, f"n={sum(counts.values())}", formatted, f"Overall={overall:.6f}")

    print("MEMORY_CATEGORY_F1")
    for benchmark, method, stem in MEMORY_SPECS:
        payload = json.loads((ROOT / "reports" / f"{stem}.memory_eval.json").read_text())
        if benchmark == "locomo":
            values = {
                key: value["lexical"]["f1"]
                for key, value in payload["statistics"]["categories_simplified"].items()
            }
            formatted = " ".join(f"C{key}={values[key]:.6f}" for key in sorted(values, key=int))
            overall = payload["statistics"]["overall_simplified"]["lexical"]["f1"]
            print(method, stem, f"n={payload['statistics']['overall_simplified']['n']}", formatted, f"Overall={overall:.6f}")
        else:
            sums: defaultdict[str, float] = defaultdict(float)
            counts: defaultdict[str, int] = defaultdict(int)
            for record in payload["records"]:
                key = (str(record["sample_id"]), str(record["qid"]))
                category = mab_categories[key]
                sums[category] += float(record["metrics_simplified"]["lexical"]["f1"])
                counts[category] += 1
            overall = sum(sums.values()) / sum(counts.values())
            formatted = " ".join(
                f"{category}={sums[category] / counts[category]:.6f}({counts[category]})"
                for category in sorted(counts)
            )
            print(method, stem, f"n={sum(counts.values())}", formatted, f"Overall={overall:.6f}")

    print("TRACE_AUDIT")
    for _benchmark, stem in SPECS:
        report = json.loads((ROOT / "reports" / f"{stem}.memory_eval.json").read_text())
        report_keys = {(str(row["sample_id"]), str(row["qid"])) for row in report["records"]}
        trace_rows = [
            json.loads(line)
            for line in (ROOT / "traces" / f"{stem}.jsonl").open()
            if line.strip()
        ]
        matched = [
            row
            for row in trace_rows
            if (str(row.get("sample_id")), str(row.get("qid"))) in report_keys
        ]

        def total(field: str) -> float:
            return sum(float(row.get("token_usage", {}).get(field) or 0) for row in matched)

        latency_ms = sum(float(row.get("latency_ms") or 0) for row in matched)

        unique_matched = {
            (str(row.get("sample_id")), str(row.get("qid"))) for row in matched
        }
        print(
            stem,
            f"report_n={len(report_keys)} trace_n={len(trace_rows)} "
            f"matched={len(matched)} unique_matched={len(unique_matched)}",
            f"prompt={total('prompt_tokens'):.0f} "
            f"completion={total('completion_tokens'):.0f} "
            f"total={total('prompt_tokens') + total('completion_tokens'):.0f} "
            f"latency_ms={latency_ms:.2f}",
        )


if __name__ == "__main__":
    main()
