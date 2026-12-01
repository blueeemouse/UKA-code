"""Score existing prediction files with an LLM-as-a-Judge metric.

Reads /predictions/<run_id>.jsonl, calls an OpenAI-compatible chat endpoint in
batches, writes /judge/<run_id>.jsonl and updates /metrics/<run_id>.json with
the aggregate llm_as_a_judge score.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_RUN_IDS = [
    # 7B summary table
    "naive_rag__hotpotqa-distractor__qwen25-7b-instruct__n1000__top5__rerun_20260602",
    "rerank_rag__hotpotqa-distractor__qwen25-7b-instruct__n1000__top10to5__gpu2_rerun_20260602",
    "subquery_rag__hotpotqa-distractor__qwen25-7b-instruct__n1000__top5__gpu2_rerun_20260602",
    "adaptive_rag__hotpotqa-distractor__qwen25-7b-instruct__n1000__top5__iterative_multistep__20260602",
    "raptor__hotpotqa-distractor__qwen25-7b-instruct__n1000__top5__cpuemb__20260602",
    "graphrag_hybrid__hotpotqa__qwen25-7b__n1000",
    "react__hotpotqa-distractor__qwen25-7b-instruct__n1000__steps6__8001__rerun_20260607",
    "ircot__hotpotqa-distractor__qwen25-7b-instruct__n1000__top6__steps4__8001__20260607",
    "rat__hotpotqa-distractor__qwen25-7b-instruct__n1000__top3_steps4__8001__20260609",
    "naive_rag__triviaqa__qwen25-7b__n1000__top5__20260529-0618",
    "rerank_rag__triviaqa__qwen25-7b__n1000__top10to5__20260529-0620",
    "subquery_rag__triviaqa__qwen25-7b__n1000__top5__20260529-0628",
    "adaptive_rag__triviaqa__qwen25-7b-instruct__n1000__top5__iterative_multistep__8002__20260602",
    "raptor__triviaqa__qwen25-7b-instruct__n1000__top5__8002__20260602",
    "graphrag_hybrid__triviaqa__qwen25-7b__n1000",
    "react__triviaqa__qwen25-7b-instruct__n1000__steps6__8002__rerun_20260607",
    "ircot__triviaqa__qwen25-7b-instruct__n1000__top6__steps4__8002__20260607",
    "rat__triviaqa__qwen25-7b-instruct__n1000__top3_steps4__8002__20260609",
    "naive_rag__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5__8001__20260617",
    "rerank_rag__graphrag-bench-medical__qwen25-7b-instruct__n1000__top10to5__8001__20260617",
    "subquery_rag__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5__8002__20260617",
    "adaptive_rag__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    "raptor__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5_pre8_leaf__8002__20260617",
    "graphrag_hybrid__graphrag-bench-medical__qwen25-7b-instruct__n1000__fast_skipreports__8001__20260617",
    "react__graphrag-bench-medical__qwen25-7b-instruct__n1000__steps3__8001__20260617",
    "ircot__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    "rat__graphrag-bench-medical__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    "naive_rag__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5__8001__20260617",
    "rerank_rag__graphrag-bench-novel__qwen25-7b-instruct__n1000__top10to5__8001__20260617",
    "subquery_rag__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5__8002__20260617",
    "adaptive_rag__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    "raptor__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5_pre8_leaf__8002__20260617",
    "graphrag_hybrid__graphrag-bench-novel__qwen25-7b-instruct__n1000__fast_skipreports__8001__20260617",
    "react__graphrag-bench-novel__qwen25-7b-instruct__n1000__steps3__8001__20260617",
    "ircot__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    "rat__graphrag-bench-novel__qwen25-7b-instruct__n1000__top5_steps2__8002__20260617",
    # 14B summary tables
    "naive_rag__hotpotqa-distractor__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "rerank_rag__hotpotqa-distractor__qwen25-14b-instruct__n1000__top10to5__8004__20260623",
    "subquery_rag__hotpotqa-distractor__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "adaptive_rag__hotpotqa-distractor__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__20260623",
    "raptor__hotpotqa-distractor__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__20260623",
    "graphrag_hybrid__hotpotqa__qwen25-14b-instruct__n1000__fast_skipreports__8004__20260623",
    "react__hotpotqa-distractor__qwen25-14b-instruct__n1000__steps6__8004__20260623",
    "ircot__hotpotqa-distractor__qwen25-14b-instruct__n1000__top6__steps4__8004__20260623",
    "rat__hotpotqa-distractor__qwen25-14b-instruct__n1000__top3_steps4__8004__20260623",
    "naive_rag__triviaqa__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "rerank_rag__triviaqa__qwen25-14b-instruct__n1000__top10to5__8004__20260623",
    "subquery_rag__triviaqa__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "adaptive_rag__triviaqa__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__20260623",
    "raptor__triviaqa__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__20260623",
    "graphrag_hybrid__triviaqa__qwen25-14b-instruct__n1000__fast_skipreports__8004__20260623",
    "react__triviaqa__qwen25-14b-instruct__n1000__steps6__8004__20260623",
    "ircot__triviaqa__qwen25-14b-instruct__n1000__top6__steps4__8004__20260623",
    "rat__triviaqa__qwen25-14b-instruct__n1000__top3_steps4__8004__20260623",
    "naive_rag__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "rerank_rag__graphrag-bench-medical__qwen25-14b-instruct__n1000__top10to5__8004__20260623",
    "subquery_rag__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "adaptive_rag__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
    "raptor__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__20260623",
    "graphrag_hybrid__graphrag-bench-medical__qwen25-14b-instruct__n1000__fast_skipreports__8004__20260623",
    "react__graphrag-bench-medical__qwen25-14b-instruct__n1000__steps3__8004__20260623",
    "ircot__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
    "rat__graphrag-bench-medical__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
    "naive_rag__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "rerank_rag__graphrag-bench-novel__qwen25-14b-instruct__n1000__top10to5__8004__20260623",
    "subquery_rag__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5__8004__20260623",
    "adaptive_rag__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
    "raptor__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__20260623",
    "graphrag_hybrid__graphrag-bench-novel__qwen25-14b-instruct__n1000__fast_skipreports__8004__20260623",
    "react__graphrag-bench-novel__qwen25-14b-instruct__n1000__steps3__8004__20260623",
    "ircot__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
    "rat__graphrag-bench-novel__qwen25-14b-instruct__n1000__top5_steps2__8004__20260623",
]


SYSTEM_PROMPT = (
    "You are an evaluation judge. Compare each predicted answer against the "
    "reference answer(s) for the question. Return only valid JSON."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="/raid5/zhiyangli/LLM-KnowledgeArena-Results")
    p.add_argument("--base-url", default="http://localhost:8004/v1")
    p.add_argument("--model", default="/raid5/zhiyangli/model/Qwen2.5-14B-Instruct")
    p.add_argument("--run-id", action="append", dest="run_ids")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def clamp_score(value: float) -> float:
    return max(0.0, min(1.0, value))


def extract_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError(f"Could not parse JSON from judge response: {text[:200]}")


def parse_scores(text: str, expected: int) -> list[float]:
    data = extract_json(text)
    if isinstance(data, dict):
        values = data.get("scores", data.get("results"))
    else:
        values = data
    if not isinstance(values, list):
        raise ValueError(f"Judge JSON did not contain a score list: {text[:200]}")
    scores: list[float] = []
    for item in values:
        if isinstance(item, dict):
            score = item.get("score", item.get("similarity", item.get("llm_as_a_judge")))
        else:
            score = item
        scores.append(clamp_score(float(score)))
    if len(scores) != expected:
        raise ValueError(f"Expected {expected} scores, got {len(scores)}")
    return scores


def build_prompt(items: list[dict[str, Any]]) -> str:
    payload = []
    for idx, row in enumerate(items):
        payload.append(
            {
                "id": idx,
                "question": row.get("question", ""),
                "reference_answers": row.get("gold_answers") or [""],
                "predicted_answer": row.get("prediction", ""),
            }
        )
    return (
        "For each item, score semantic similarity between predicted_answer and "
        "reference_answers. Use 1.0 for fully equivalent answers, 0.0 for wrong "
        "or unrelated answers, and intermediate values for partial matches. "
        "Return exactly JSON in this schema: "
        '{"scores":[{"id":0,"score":0.0}]}.\n\n'
        f"Items:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def call_judge(
    client: OpenAI,
    model: str,
    items: list[dict[str, Any]],
) -> tuple[list[float], int, int, str]:
    prompt = build_prompt(items)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=max(64, 28 * len(items)),
    )
    text = (resp.choices[0].message.content or "").strip()
    scores = parse_scores(text, len(items))
    usage = resp.usage
    return (
        scores,
        int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
        text,
    )


def score_batch(args: tuple[str, str, str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    base_url, model, api_key, items = args
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    for attempt in range(3):
        try:
            scores, prompt_tokens, completion_tokens, raw = call_judge(client, model, items)
            return [
                {
                    "qid": row.get("qid"),
                    "llm_as_a_judge": score,
                    "judge_prompt_tokens": prompt_tokens / len(items),
                    "judge_completion_tokens": completion_tokens / len(items),
                    "judge_raw": raw,
                }
                for row, score in zip(items, scores)
            ]
        except Exception:
            if attempt == 2 or len(items) == 1:
                if len(items) == 1:
                    return [
                        {
                            "qid": items[0].get("qid"),
                            "llm_as_a_judge": 0.0,
                            "judge_prompt_tokens": 0.0,
                            "judge_completion_tokens": 0.0,
                            "judge_error": "judge_failed",
                        }
                    ]
                break
            time.sleep(1 + attempt)
    results: list[dict[str, Any]] = []
    for item in items:
        results.extend(score_batch((base_url, model, api_key, [item])))
    return results


def load_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def update_metric(metric_path: Path, aggregate: dict[str, Any]) -> None:
    metric = json.loads(metric_path.read_text(encoding="utf-8"))
    metric.update(aggregate)
    metric_path.write_text(json.dumps(metric, indent=2), encoding="utf-8")


def score_run(args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    out = Path(args.output_dir)
    pred_path = out / "predictions" / f"{run_id}.jsonl"
    metric_path = out / "metrics" / f"{run_id}.json"
    if not pred_path.exists():
        print(f"{run_id}: missing predictions, skipped", flush=True)
        return {
            "run_id": run_id,
            "llm_as_a_judge": None,
            "llm_as_a_judge_n": 0.0,
            "missing_predictions": True,
        }
    judge_dir = out / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    judge_path = judge_dir / f"{run_id}.jsonl"
    if judge_path.exists() and not args.force and args.limit is None:
        rows = load_jsonl(judge_path, None)
    else:
        rows = load_jsonl(pred_path, args.limit)
        batches = [rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
        scored: list[dict[str, Any]] = []
        work_items = [
            (args.base_url, args.model, "EMPTY", batch)
            for batch in batches
        ]
        with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for idx, result in enumerate(pool.map(score_batch, work_items), start=1):
                scored.extend(result)
                if idx % 25 == 0 or idx == len(work_items):
                    print(f"{run_id}: {idx}/{len(work_items)} batches", flush=True)
        with judge_path.open("w", encoding="utf-8") as fout:
            for row in scored:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows = scored

    scores = [float(row["llm_as_a_judge"]) for row in rows if "llm_as_a_judge" in row]
    prompt_tokens = sum(float(row.get("judge_prompt_tokens", 0.0)) for row in rows)
    completion_tokens = sum(float(row.get("judge_completion_tokens", 0.0)) for row in rows)
    aggregate = {
        "llm_as_a_judge": sum(scores) / len(scores) if scores else 0.0,
        "llm_as_a_judge_n": float(len(scores)),
        "llm_as_a_judge_prompt_tokens_total": int(round(prompt_tokens)),
        "llm_as_a_judge_completion_tokens_total": int(round(completion_tokens)),
    }
    if args.limit is None:
        update_metric(metric_path, aggregate)
    print(f"{run_id}: LLM-as-a-Judge={aggregate['llm_as_a_judge']:.4f}", flush=True)
    return {"run_id": run_id, **aggregate}


def main() -> int:
    args = parse_args()
    run_ids = args.run_ids or DEFAULT_RUN_IDS
    summary: list[dict[str, Any]] = []
    for idx, run_id in enumerate(run_ids, start=1):
        print(f"[{idx}/{len(run_ids)}] scoring {run_id}", flush=True)
        summary.append(score_run(args, run_id))
    out_path = Path(args.output_dir) / "judge" / "SUMMARY_llm_as_a_judge.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
