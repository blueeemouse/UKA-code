#!/usr/bin/env python3
"""Run the repository's post-hoc LLM-judge evaluators.

The command reads an existing prediction JSONL and writes one JSONL record per
judged prediction plus a summary JSON. The benchmark selects the evaluator;
GraphRAG-Bench additionally exposes an explicit secondary judge protocol.

Supported benchmarks:
  * mab_lme: MAB/LongMemEval-style binary memory judge
  * hotpotqa, twowikimultihopqa, nq_rear: shared short-QA semantic judge
  * msrs_story: MSRS reference-based G-Eval relevance score (1-5, normalized)
  * graphrag_bench_medical, graphrag_bench_novel: GraphRAG factuality F1 by
    default, or A-RAG-style binary LLM-Acc with ``--judge-protocol``
  * locomo: original LoCoMo C1-C4 with a LoCoMo-Refined-style judge
  * all benchmarks: optional unified 1-5 answer-quality judge with
    ``--judge-protocol unified_llm_score``
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_MAB_SOURCE = Path(
    "/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl"
)

BENCHMARKS = {
    "locomo": {"evaluator": "locomo_refined_style_judge_v1", "kind": "locomo_refined_binary", "categories": {"1", "2", "3", "4"}},
    # MAB prediction artifacts expose the task type in ``type`` (for example
    # ``multi-session`` and ``temporal-reasoning``), not in a broad
    # ``longmemeval_s`` category field.  Keep the default unfiltered so the
    # evaluator can recover the exact task type from each row/source mapping.
    "mab_lme": {"evaluator": "mab_lme_reference_judge_v1", "kind": "mab_lme", "categories": None},
    "hotpotqa": {"evaluator": "shortqa_semantic_match_v1", "kind": "shortqa", "categories": None},
    "twowikimultihopqa": {"evaluator": "shortqa_semantic_match_v1", "kind": "shortqa", "categories": None},
    "nq_rear": {"evaluator": "shortqa_semantic_match_v1", "kind": "shortqa", "categories": None},
    "msrs_story": {"evaluator": "msrs_geval_relevance_v1", "kind": "msrs_geval", "categories": None},
    "graphrag_bench_medical": {"evaluator": "graphrag_factuality_f1_v1", "kind": "graphrag_factuality", "categories": None},
    "graphrag_bench_novel": {"evaluator": "graphrag_factuality_f1_v1", "kind": "graphrag_factuality", "categories": None},
}

GRAPHRAG_PROTOCOLS = {
    "factuality_f1": {
        "evaluator": "graphrag_factuality_f1_v1",
        "kind": "graphrag_factuality",
    },
    "arag_llm_acc": {
        "evaluator": "arag_llm_acc_v3",
        "kind": "graphrag_binary",
    },
}

GRAPHRAG_PROTOCOL_ALIASES = {
    "factuality": "factuality_f1",
    "factuality_f1": "factuality_f1",
    "arag": "arag_llm_acc",
    "arag_llm_acc": "arag_llm_acc",
}

UNIFIED_PROTOCOLS = {
    "unified_llm_score": {
        "evaluator": "unified_llm_score_v1",
        "kind": "unified_llm_score",
    },
}

UNIFIED_PROTOCOL_ALIASES = {
    "unified": "unified_llm_score",
    "unified_score": "unified_llm_score",
    "llm_judge": "unified_llm_score",
    "unified_llm_score": "unified_llm_score",
}

LOCOMO_PROTOCOLS = {
    "locomo_refined_style": {
        "evaluator": "locomo_refined_style_judge_v1",
        "kind": "locomo_refined_binary",
    },
    "locomo_mem0_j_score": {
        "evaluator": "locomo_mem0_j_score_v1",
        "kind": "locomo_mem0_binary",
    },
}

LOCOMO_PROTOCOL_ALIASES = {
    "refined": "locomo_refined_style",
    "locomo_refined": "locomo_refined_style",
    "locomo_refined_style": "locomo_refined_style",
    "mem0": "locomo_mem0_j_score",
    "mem0_j_score": "locomo_mem0_j_score",
    "locomo_mem0_j_score": "locomo_mem0_j_score",
}

MSRS_PROTOCOLS = {
    "msrs_geval_relevance": {
        "evaluator": "msrs_geval_relevance_v1",
        "kind": "msrs_geval",
    },
}

MSRS_PROTOCOL_ALIASES = {
    "msrs": "msrs_geval_relevance",
    "geval": "msrs_geval_relevance",
    "msrs_geval": "msrs_geval_relevance",
    "msrs_geval_relevance": "msrs_geval_relevance",
}

JUDGE_PROTOCOL_ALIASES = {
    **GRAPHRAG_PROTOCOL_ALIASES,
    **LOCOMO_PROTOCOL_ALIASES,
    **MSRS_PROTOCOL_ALIASES,
    **UNIFIED_PROTOCOL_ALIASES,
}


def normalize_judge_protocol(benchmark: str, protocol: str | None) -> str | None:
    """Return a canonical protocol name and reject invalid combinations."""
    if protocol is None or protocol == "":
        if benchmark.startswith("graphrag_bench_"):
            return "factuality_f1"
        if benchmark == "locomo":
            return "locomo_refined_style"
        if benchmark == "msrs_story":
            return "msrs_geval_relevance"
        return None
    if protocol.strip().lower() in UNIFIED_PROTOCOL_ALIASES:
        return UNIFIED_PROTOCOL_ALIASES[protocol.strip().lower()]
    if benchmark.startswith("graphrag_bench_"):
        aliases = GRAPHRAG_PROTOCOL_ALIASES
        choices = ", ".join(sorted(GRAPHRAG_PROTOCOLS))
    elif benchmark == "locomo":
        aliases = LOCOMO_PROTOCOL_ALIASES
        choices = ", ".join(sorted(LOCOMO_PROTOCOLS))
    elif benchmark == "msrs_story":
        aliases = MSRS_PROTOCOL_ALIASES
        choices = ", ".join(sorted(MSRS_PROTOCOLS))
    else:
        raise ValueError(
            f"--judge-protocol is only supported for GraphRAG-Bench, LoCoMo, or MSRS-Story, not {benchmark!r}"
        )
    try:
        return aliases[protocol.strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported judge protocol {protocol!r} for {benchmark}; choose from: {choices}"
        ) from exc


def benchmark_config(benchmark: str, protocol: str | None = None) -> dict[str, Any]:
    """Resolve the evaluator config without changing the benchmark identity."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    config = dict(BENCHMARKS[benchmark])
    canonical_protocol = normalize_judge_protocol(benchmark, protocol)
    if canonical_protocol is not None:
        if canonical_protocol in UNIFIED_PROTOCOLS:
            config.update(UNIFIED_PROTOCOLS[canonical_protocol])
        elif benchmark.startswith("graphrag_bench_"):
            config.update(GRAPHRAG_PROTOCOLS[canonical_protocol])
        elif benchmark == "locomo":
            config.update(LOCOMO_PROTOCOLS[canonical_protocol])
        elif benchmark == "msrs_story":
            config.update(MSRS_PROTOCOLS[canonical_protocol])
    config["judge_protocol"] = canonical_protocol
    return config

LOCOMO_REFINED_STYLE_PROMPT = """Your task is to label a conversation-memory answer as CORRECT or WRONG.

You will be given:
1. a question;
2. a list of acceptable gold-answer candidates; and
3. a generated answer.

Use the following principle:
Inclusive without contradiction, complete without overreach.

An answer is CORRECT when it clearly contains the key content of at least one
complete gold-answer candidate, or a clear paraphrase of it, and does not
contradict that candidate. Do not require identical wording. A concise answer
is acceptable when it contains all information required by the question.

An answer is WRONG when it misses required information, changes the meaning,
contradicts the gold answer, or adds unsupported details that alter the answer.
Do not use outside knowledge to repair a missing or incorrect answer.

TIME RULES (strict granularity; no calendar math):
- The time granularity must match the gold answer: hour with hour, day with day,
  month with month, and year with year.
- Do not replace a month-level answer with a more specific day or timestamp, or
  a year-level answer with a month/day answer, even when the value overlaps.
- Do not convert a relative time expression into an absolute date, or an
  absolute date into a relative expression. Harmless modifiers such as
  "last" and "previous" may be equivalent when the anchor and time unit match.

LIST AND SET RULES:
- If one complete gold candidate contains multiple distinct required facts,
  the generated answer must cover all of them.
- Extra unsupported items generally make the answer WRONG.
- Elaborating or splitting one gold element into finer details is acceptable if
  it does not contradict the gold answer.

PREFERENCE / BENEFIT QUESTIONS:
If the question asks what a person likes, values, prefers, or benefits from,
including any one valid gold reason/aspect without contradiction is sufficient.

Question:
{question}

Gold answer candidates:
{gold_answers}

Generated answer:
{prediction}

Return JSON only, using exactly one of the two allowed label strings:
{{"label": "CORRECT"}} or {{"label": "WRONG"}}
Do not output "CORRECTION", "INCORRECT", or any other label.
"""

# Rules from the official MAB/LongMemEval-style evaluator. We keep its short
# yes/no output contract, but send requests to the local Qwen judge endpoint.
MAB_TASK_INSTRUCTIONS = {
    "single-session-user": (
        "Answer yes if the response contains the correct answer. Answer no otherwise. "
        "If it is equivalent to the correct answer or contains all intermediate "
        "steps needed to get it, answer yes. If it contains only a subset of the "
        "information required by the answer, answer no."
    ),
    "single-session-assistant": (
        "Answer yes if the response contains the correct answer. Answer no otherwise. "
        "If it is equivalent to the correct answer or contains all intermediate "
        "steps needed to get it, answer yes. If it contains only a subset of the "
        "information required by the answer, answer no."
    ),
    "multi-session": (
        "Answer yes if the response contains the correct answer. Answer no otherwise. "
        "If it is equivalent to the correct answer or contains all intermediate "
        "steps needed to get it, answer yes. If it contains only a subset of the "
        "information required by the answer, answer no."
    ),
    "temporal-reasoning": (
        "Answer yes if the response contains the correct answer. Answer no otherwise. "
        "Equivalent answers and answers containing all intermediate steps are yes; "
        "a subset of the required information is no. Do not penalize an off-by-one "
        "error when the question asks for a number of days, weeks, or months."
    ),
    "knowledge-update": (
        "Answer yes if the response contains the correct answer. Answer no otherwise. "
        "If the response contains previous information together with the updated "
        "answer, it is correct as long as the updated answer is the required answer."
    ),
    "single-session-preference": (
        "Answer yes if the response satisfies the desired personalized response. "
        "It does not need to reflect every point in the rubric; it is correct if "
        "it recalls and uses the user's personal information correctly. Otherwise no."
    ),
}

SHORTQA_INSTRUCTION = """You are evaluating a short-answer question answering system.

Given a question, a list of acceptable reference answers, and a candidate answer,
decide whether the candidate correctly answers the question.

Judge the meaning rather than exact wording. Accept paraphrases, aliases,
abbreviations, and minor grammatical differences. The candidate must contain
all essential information required by the question. If multiple facts are
required, missing an essential fact is incorrect. Do not require an explanation
if the answer itself is sufficient. Do not use outside knowledge to repair a
missing or incorrect answer. Contradictions, incomplete answers, or answers to
another question are incorrect.

Return JSON only with exactly these keys:
{"score": 1 or 0, "reason": "short explanation"}
"""

MSRS_GEVAL_RELEVANCE_PROMPT = """You are evaluating a generated long-form summary.

Compare the prediction with the reference summary and judge RELEVANCE: whether
the prediction selects and covers the important content from the reference.
Use this 1-5 scale:
1 = does not cover the important content;
2 = covers very little important content;
3 = covers some important content but misses substantial points;
4 = covers most important content with minor omissions;
5 = comprehensively covers the important content.

Reason through the comparison internally, then return only one final digit:
1, 2, 3, 4, or 5.

Reference summary:
{reference}

Prediction summary:
{prediction}
"""

LOCOMO_MEM0_PROMPT = """Label the generated answer as CORRECT or WRONG.

## Rules

1. **PARTIAL CREDIT**: If the generated answer includes AT LEAST ONE correct
item from the gold answer's list, mark CORRECT. Getting one of several valid
gold items is acceptable. Mark WRONG only if none of the gold answer items
appear.
2. **PARAPHRASES COUNT**: The same concept in different words is CORRECT.
Judge semantic meaning, not exact wording.
3. **EXTRA DETAIL IS FINE**: Additional non-contradictory information does not
make an answer wrong.
4. **DATE TOLERANCE**: Dates within 14 days and durations within 50% are
acceptable. Relative dates may match a compatible specific date.
5. **SAME REFERENT**: Identifying the same person, entity, or concept as the
gold answer is sufficient even if the wording or level of detail differs.
6. **FOCUS ON KNOWLEDGE, NOT WORDING**: Mark WRONG only when the answer has no
correct gold item, addresses a different topic, or demonstrates a genuinely
incorrect understanding.

## Question
Question: {question}
Gold answer: {gold_answer}
Generated answer: {prediction}

Return JSON with exactly these keys:
{{"reasoning": "one sentence", "label": "CORRECT" or "WRONG"}}
"""

GRAPHRAG_ARAG_PROMPT = """Please evaluate whether the generated answer correctly answers the question.
Use the gold answer as the reference, but judge the answer semantically rather than by exact wording.

Question: {question}
Gold answer: {gold_answer}
Generated answer: {prediction}

The generated answer should be considered correct only if it:
1. Directly answers the question and contains the essential information from the gold answer
2. Is factually accurate and consistent with the gold answer
3. Does not omit an essential part of the answer or introduce a central contradiction

Minor paraphrases and additional non-contradictory details are acceptable. Mark it incorrect if it
answers a different question, misses the essential answer, or contains a substantive contradiction.
Respond with ONLY 'correct' or 'incorrect'.
Response:
"""

UNIFIED_LLM_SCORE_PROMPT = """You are evaluating the quality of a generated answer against a question and reference answer(s).

Assess the answer using the following four considerations:
1. Factual correctness: are the claims that answer the question supported by the reference answer(s)?
2. Coverage: does the answer include the essential facts needed to answer the question?
3. Contradiction: does it contain a material claim that conflicts with the reference answer(s)?
4. Unsupported additions: does it add extra claims that materially change or undermine the answer?

Do not judge lexical overlap. Accept paraphrases, aliases, different wording, and a concise answer when it contains the required information. Do not penalize harmless non-contradictory wording or extra explanation. Do not use outside knowledge to repair a missing or incorrect answer.

Reference handling:
- If the references are marked as alternative candidates, compare the answer with the best matching complete candidate; do not require it to match all alternatives.
- If the references are marked as complementary, use them collectively as the reference summary and judge coverage of the important content without requiring every wording detail.

Score exactly as follows:
5 = Fully correct and complete for the question; no material contradiction or unsupported claim. Concise is acceptable.
4 = Core answer is correct and almost complete; only a minor omission, imprecision, or harmless issue.
3 = Partially correct, but has a substantial omission, mixed correctness, or limited unsupported content.
2 = Some relevant overlap, but mostly incorrect, substantially incomplete, or contains a major error.
1 = Incorrect, irrelevant, empty, refuses an answer that is available, or materially contradicts the reference.

Return JSON only with exactly these keys:
{{"score": 1, "reason": "one short explanation"}}

Question:
{question}

Reference mode: {reference_mode}
Reference answer(s):
{references}

Generated answer:
{prediction}
"""

GRAPHRAG_STATEMENT_PROMPT = """Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable factual statements. Ensure that no pronouns are used in any statement. Return a JSON list of statements.

Question:
{question}

Answer:
{answer}

Generated statements:
"""

GRAPHRAG_CLASSIFICATION_PROMPT = """Given a ground truth and answer statements, classify every statement into exactly one category:

TP: a statement present in the answer and directly supported by one or more ground-truth statements.
FP: a statement present in the answer but not directly supported by the ground truth.
FN: a statement found in the ground truth but missing from the answer.

Provide a short reason for every classification. Return JSON only with this shape:
{{"TP": [{{"statement": "...", "reason": "..."}}], "FP": [{{"statement": "...", "reason": "..."}}], "FN": [{{"statement": "...", "reason": "..."}}]}}

Question:
{question}

Answer statements:
{answer_statements}

Ground-truth statements:
{ground_truth_statements}
"""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(value)
    return rows


def _cache_key(
    index: int,
    row: dict[str, Any],
    *,
    benchmark: str,
    protocol: str | None,
    model: str,
) -> str:
    payload = {
        "index": index,
        "benchmark": benchmark,
        "protocol": protocol,
        # Include the evaluator/prompt revision so --resume cannot reuse
        # results produced with an older judge prompt under the same protocol
        # name.
        "evaluator": benchmark_config(benchmark, protocol)["evaluator"],
        "model": model,
        "question": row.get("question"),
        "gold_answers": row.get("gold_answers", row.get("gold_answer")),
        "prediction": row.get("prediction"),
        "sample_id": row.get("sample_id"),
        "qid": row.get("qid"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_cached_results(
    path: Path,
    rows: list[tuple[int, dict[str, Any]]],
    *,
    benchmark: str,
    protocol: str | None,
    model: str,
) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    cached: dict[int, dict[str, Any]] = {}
    for result in _read_jsonl(path):
        index = result.get("index")
        if not isinstance(index, int):
            continue
        if not isinstance(result.get("judge", {}).get("score"), (int, float)):
            continue
        expected = next((row for row_index, row in rows if row_index == index), None)
        if expected is None:
            continue
        if result.get("cache_key") != _cache_key(
            index, expected, benchmark=benchmark, protocol=protocol, model=model
        ):
            continue
        cached[index] = result
    return cached


def _request_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("LLM_JUDGE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Judge endpoint returned a non-object JSON response")
    return value


def _chat_completion(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
    retries: int,
    max_tokens: int,
    json_mode: bool = False,
    logprobs: bool = False,
    top_logprobs: int | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            response = _request_json(url, payload, timeout)
            choices = response.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            content = str((choice.get("message") or {}).get("content", ""))
            if not content.strip():
                raise ValueError("Judge endpoint returned empty content")
            return content, response.get("usage") or {}, choice, None
        except Exception as exc:
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    return "", {}, {}, last_error


def _chat_text(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
    retries: int,
    max_tokens: int,
    json_mode: bool = False,
) -> tuple[str, dict[str, Any], str | None]:
    content, usage, _, error = _chat_completion(
        url=url,
        model=model,
        messages=messages,
        timeout=timeout,
        retries=retries,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )
    return content, usage, error


def _chat_text_with_logprobs(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
    retries: int,
    max_tokens: int,
    top_logprobs: int = 20,
) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
    """Request a completion while retaining OpenAI-compatible token logprobs."""
    return _chat_completion(
        url=url,
        model=model,
        messages=messages,
        timeout=timeout,
        retries=retries,
        max_tokens=max_tokens,
        logprobs=True,
        top_logprobs=top_logprobs,
    )


def _json_candidates(text: str) -> list[Any]:
    values: list[Any] = []
    stripped = text.strip()
    decoder = json.JSONDecoder()
    try:
        values.append(json.loads(stripped))
    except json.JSONDecodeError:
        pass
    # Also accept JSON wrapped in markdown fences or explanatory text. Using
    # raw_decode rather than a non-greedy regex preserves nested objects such as
    # the official GraphRAG TP/FP/FN response.
    for index, char in enumerate(stripped):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        values.append(value)
    return values


def _parse_binary(text: str) -> dict[str, Any]:
    for value in reversed(_json_candidates(text)):
        if isinstance(value, dict):
            raw_score = value.get("score")
            label = str(value.get("label", value.get("judgement", ""))).upper()
            reason = value.get("reason", value.get("reasoning", ""))
            if raw_score in (0, 1, 0.0, 1.0):
                score = int(raw_score)
                return {"score": score, "label": "CORRECT" if score else "WRONG", "reason": reason}
            if label in {"CORRECT", "RIGHT", "YES"}:
                return {"score": 1, "label": "CORRECT", "reason": reason}
            if label in {"WRONG", "INCORRECT", "NO"}:
                return {"score": 0, "label": "WRONG", "reason": reason}
    # Some local instruct models occasionally emit a correct top-level
    # ``score`` field but corrupt the JSON string while elaborating the
    # reason (for example by inserting an unescaped nested quote).  Preserve
    # the explicit binary verdict instead of dropping the row as INVALID.
    score_match = re.search(r"[\"']?score[\"']?\s*:\s*([01])\b", text, re.IGNORECASE)
    if score_match:
        score = int(score_match.group(1))
        return {
            "score": score,
            "label": "CORRECT" if score else "WRONG",
            "reason": text.strip(),
        }
    match = re.search(r"\b(yes|no|correct|incorrect|wrong)\b", text, re.IGNORECASE)
    if match:
        token = match.group(1).lower()
        score = int(token in {"yes", "correct"})
        return {"score": score, "label": "CORRECT" if score else "WRONG", "reason": text.strip()}
    return {"score": None, "label": "INVALID", "reason": text.strip()}


def _parse_unified_score(text: str) -> dict[str, Any]:
    """Parse the fixed 1-5 answer-quality score.

    The preferred contract is JSON, but the fallback accepts a lone score from
    local instruct models that ignore the JSON-only instruction.
    """
    for value in reversed(_json_candidates(text)):
        if not isinstance(value, dict):
            continue
        raw_score = value.get("score", value.get("rating"))
        try:
            score = int(raw_score)
        except (TypeError, ValueError):
            continue
        if score in {1, 2, 3, 4, 5}:
            return {
                "score": (score - 1) / 4.0,
                "raw_score_1_5": score,
                "score_percent": (score - 1) * 25.0,
                "label": "SCORE",
                "metric": "unified_llm_score",
                "reason": str(value.get("reason", value.get("explanation", ""))),
            }

    # Prefer a standalone digit, avoiding digits embedded in dates or prose.
    matches = re.findall(r"(?<!\d)([1-5])(?!\d)", text)
    if matches:
        score = int(matches[-1])
        return {
            "score": (score - 1) / 4.0,
            "raw_score_1_5": score,
            "score_percent": (score - 1) * 25.0,
            "label": "SCORE",
            "metric": "unified_llm_score",
            "reason": text.strip(),
        }
    return {
        "score": None,
        "raw_score_1_5": None,
        "score_percent": None,
        "label": "INVALID",
        "metric": "unified_llm_score",
        "reason": text.strip(),
    }


def _reference_answers(row: dict[str, Any]) -> list[str]:
    value = row.get("gold_answers", row.get("gold_answer", []))
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)] if value else []


def _question(row: dict[str, Any]) -> str:
    return str(row.get("question") or "")


def _prediction(row: dict[str, Any]) -> str:
    return str(row.get("prediction") or "")


def _base_result(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "sample_id": row.get("sample_id"),
        "qid": row.get("qid"),
        "prediction_id": row.get("prediction_id"),
        "artifact_id": row.get("artifact_id"),
        "category": row.get("category", row.get("type")),
        "question": row.get("question"),
        "gold_answers": row.get("gold_answers", row.get("gold_answer")),
        "prediction": row.get("prediction"),
    }


def _load_mab_types(path: Path) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for record in _read_jsonl(path):
        sample_id = str(record.get("sample_id") or "")
        for qa in record.get("qa_items") or []:
            if not isinstance(qa, dict):
                continue
            metadata = qa.get("metadata") or {}
            question_type = metadata.get("question_type") or qa.get("question_type")
            if question_type:
                mapping[(sample_id, str(qa.get("qid")))] = str(question_type)
    return mapping


def _mab_task_type(row: dict[str, Any], mab_types: dict[tuple[str, str], str]) -> str | None:
    explicit = row.get("question_type") or (row.get("metadata") or {}).get("question_type")
    if explicit:
        return str(explicit)
    sample_id = str(row.get("sample_id") or "")
    qid = str(row.get("qid") or "")
    if not sample_id and ":" in qid:
        sample_id = qid.split(":", 1)[0]
    qid_candidates = [qid]
    # Some prediction writers prefix the original qid with sample_id, while
    # the official MAB source stores only the original qid.
    if ":" in qid:
        qid_candidates.append(qid.rsplit(":", 1)[-1])
    for candidate in qid_candidates:
        task = mab_types.get((sample_id, candidate))
        if task:
            return task
    return None


def _mab_prompt(task: str, row: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    question = _question(row)
    answers = _reference_answers(row)
    answer = answers[0] if len(answers) == 1 else "\n".join(f"- {item}" for item in answers)
    response = _prediction(row)
    if "_abs" in str(row.get("qid")):
        instruction = (
            "Answer yes if the model correctly identifies the question as unanswerable "
            "because the information is incomplete or does not contain the asked information. "
            "Otherwise answer no."
        )
        prompt_name = "mab_lme_unanswerable"
    else:
        instruction = MAB_TASK_INSTRUCTIONS.get(task)
        if instruction is None:
            raise ValueError(f"Unsupported MAB-LME question type: {task}")
        prompt_name = f"mab_lme_{task}"
    user = (
        "I will give you a question, a correct answer or rubric, and a response from a model. "
        f"{instruction}\n\n"
        f"Question: {question}\n\n"
        f"{'Rubric' if task == 'single-session-preference' else 'Correct Answer'}: {answer}\n\n"
        f"Model Response: {response}\n\n"
        "Is the model response correct? Answer yes or no only."
    )
    return [{"role": "user", "content": user}], prompt_name


def _shortqa_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    user = (
        f"{SHORTQA_INSTRUCTION}\n\n"
        f"Question:\n{_question(row)}\n\n"
        f"Reference answers:\n{json.dumps(_reference_answers(row), ensure_ascii=False)}\n\n"
        f"Candidate answer:\n{_prediction(row)}"
    )
    return [
        {"role": "system", "content": "You are a careful benchmark evaluator."},
        {"role": "user", "content": user},
    ]


def _msrs_geval_prompt(reference: str, prediction: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a careful long-form summarization evaluator."},
        {
            "role": "user",
            "content": MSRS_GEVAL_RELEVANCE_PROMPT.format(
                reference=reference,
                prediction=prediction,
            ),
        },
    ]


def _score_token(token: Any) -> int | None:
    """Normalize common tokenizer spellings of a standalone 1-5 score token."""
    normalized = str(token or "").strip()
    for prefix in ("▁", "Ġ"):
        normalized = normalized.removeprefix(prefix).strip()
    return int(normalized) if normalized in {"1", "2", "3", "4", "5"} else None


def _weighted_geval_score(choice: dict[str, Any]) -> tuple[float, dict[str, float]] | None:
    """Extract the official 1-5 probability-weighted score from a choice.

    vLLM and OpenAI-compatible servers expose chat logprobs as
    ``choice.logprobs.content``. We locate the first generated position that
    contains the candidate score tokens and normalize only the 1-5 mass.
    """
    content = ((choice.get("logprobs") or {}).get("content") or [])
    if not isinstance(content, list):
        return None
    for position in content:
        if not isinstance(position, dict):
            continue
        candidates: list[dict[str, Any]] = []
        top = position.get("top_logprobs") or []
        if isinstance(top, list):
            candidates.extend(item for item in top if isinstance(item, dict))
        if position.get("token") is not None and position.get("logprob") is not None:
            candidates.append(position)
        log_scores: dict[int, float] = {}
        for item in candidates:
            score = _score_token(item.get("token"))
            if score is None:
                continue
            try:
                logprob = float(item["logprob"])
            except (KeyError, TypeError, ValueError):
                continue
            log_scores[score] = max(log_scores.get(score, float("-inf")), logprob)
        if len(log_scores) < 2:
            continue
        max_logprob = max(log_scores.values())
        weights = {score: math.exp(value - max_logprob) for score, value in log_scores.items()}
        total = sum(weights.values())
        if total <= 0:
            continue
        probabilities = {str(score): weight / total for score, weight in weights.items()}
        weighted = sum(score * probability for score, probability in ((int(key), value) for key, value in probabilities.items()))
        return weighted, probabilities
    return None


def _direct_geval_score(text: str) -> float | None:
    """Fallback parser for servers that omit logprobs; not official G-Eval."""
    matches = re.findall(r"(?<!\d)([1-5])(?!\d)", text)
    return float(matches[-1]) if matches else None


def _graphrag_binary_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build the A-RAG-style pointwise answer-vs-gold prompt."""
    answers = _reference_answers(row)
    gold_answer = answers[0] if len(answers) == 1 else "\n".join(
        f"- {answer}" for answer in answers
    )
    return [
        {"role": "system", "content": "You are an expert evaluator."},
        {
            "role": "user",
            "content": GRAPHRAG_ARAG_PROMPT.format(
                question=_question(row),
                gold_answer=gold_answer,
                prediction=_prediction(row),
            ),
        },
    ]


def _unified_reference_mode(benchmark: str) -> str:
    # MSRS references are jointly supplied human summaries of the same story.
    # The unified judge treats them as collective evidence of salient content;
    # other QA/memory benchmarks use alternative acceptable answers.
    return "complementary" if benchmark == "msrs_story" else "alternative candidates"


def _unified_prompt(benchmark: str, row: dict[str, Any]) -> list[dict[str, str]]:
    references = _reference_answers(row)
    reference_text = json.dumps(references, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": "You are a careful and consistent benchmark evaluator."},
        {
            "role": "user",
            "content": UNIFIED_LLM_SCORE_PROMPT.format(
                question=_question(row),
                reference_mode=_unified_reference_mode(benchmark),
                references=reference_text,
                prediction=_prediction(row),
            ),
        },
    ]


def _locomo_mem0_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    answers = _reference_answers(row)
    gold_answer = answers[0] if len(answers) == 1 else "\n".join(
        f"- {answer}" for answer in answers
    )
    if str(row.get("category")) == "3" and ";" in gold_answer:
        gold_answer = gold_answer.split(";", 1)[0].strip()
    return [
        {
            "role": "system",
            "content": "You are evaluating conversational AI memory recall. Return JSON only.",
        },
        {
            "role": "user",
            "content": LOCOMO_MEM0_PROMPT.format(
                question=_question(row),
                gold_answer=gold_answer,
                prediction=_prediction(row),
            ),
        },
    ]


def _parse_statements(text: str) -> list[str] | None:
    for value in reversed(_json_candidates(text)):
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, dict):
            for key in ("statements", "facts", "answers", "items", "output", "result"):
                if isinstance(value.get(key), list):
                    return [str(item).strip() for item in value[key] if str(item).strip()]
    return None


def _parse_classification(text: str) -> dict[str, list[dict[str, str]]] | None:
    for value in reversed(_json_candidates(text)):
        if not isinstance(value, dict):
            continue
        if not any(key in value for key in ("TP", "FP", "FN")):
            continue
        output: dict[str, list[dict[str, str]]] = {}
        for key in ("TP", "FP", "FN"):
            items = value.get(key, [])
            if not isinstance(items, list):
                break
            normalized: list[dict[str, str]] = []
            for item in items:
                if isinstance(item, dict):
                    normalized.append({"statement": str(item.get("statement", "")), "reason": str(item.get("reason", ""))})
                else:
                    normalized.append({"statement": str(item), "reason": ""})
            output[key] = normalized
        else:
            return output
    return None


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    return float(2 * precision * recall / (precision + recall + 1e-10))


def _judge_msrs_geval(
    row: dict[str, Any],
    *,
    url: str,
    model: str,
    timeout: float,
    retries: int,
    max_tokens: int,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """Score every MSRS reference and average the resulting G-Eval scores."""
    references = _reference_answers(row)
    if not references:
        raise ValueError("MSRS-Story prediction has no reference answers")

    raw_responses: list[str] = []
    usages: list[dict[str, Any]] = []
    reference_scores: list[dict[str, Any]] = []
    for reference in references:
        text, usage, choice, error = _chat_text_with_logprobs(
            url=url,
            model=model,
            messages=_msrs_geval_prompt(reference, _prediction(row)),
            timeout=timeout,
            retries=retries,
            max_tokens=min(max_tokens, 32),
            top_logprobs=20,
        )
        if error:
            raise RuntimeError(error)
        weighted = _weighted_geval_score(choice)
        score_source = "logprobs"
        probabilities: dict[str, float] | None = None
        if weighted is not None:
            raw_score, probabilities = weighted
        else:
            raw_score = _direct_geval_score(text)
            score_source = "direct_text_fallback"
        if raw_score is None:
            raise ValueError("Could not extract an MSRS G-Eval score from judge response")
        raw_score = max(1.0, min(5.0, float(raw_score)))
        raw_responses.append(text)
        usages.append(usage)
        reference_scores.append(
            {
                "raw_score_1_5": raw_score,
                "probabilities": probabilities,
                "score_source": score_source,
            }
        )

    raw_average = sum(item["raw_score_1_5"] for item in reference_scores) / len(reference_scores)
    normalized = (raw_average - 1.0) / 4.0
    judge = {
        "metric": "msrs_geval_relevance",
        "score": normalized,
        "raw_score_1_5": raw_average,
        "score_percent": normalized * 100.0,
        "label": "GEVAL",
        "reference_scores": reference_scores,
        "reason": "Probability-weighted MSRS relevance score averaged over reference summaries.",
    }
    return judge, raw_responses, usages


def _judge_one(
    index: int,
    row: dict[str, Any],
    *,
    benchmark: str,
    url: str,
    model: str,
    timeout: float,
    retries: int,
    max_tokens: int,
    mab_types: dict[tuple[str, str], str],
    protocol: str | None = None,
) -> dict[str, Any]:
    result = _base_result(row, index)
    config = benchmark_config(benchmark, protocol)
    kind = config["kind"]
    result["evaluator"] = config["evaluator"]
    result["prompt_version"] = config["evaluator"]
    result["judge_protocol"] = config["judge_protocol"]
    result["cache_key"] = _cache_key(
        index,
        row,
        benchmark=benchmark,
        protocol=config["judge_protocol"],
        model=model,
    )
    result["error"] = None
    try:
        if kind == "unified_llm_score":
            text, usage, error = _chat_text(
                url=url,
                model=model,
                messages=_unified_prompt(benchmark, row),
                timeout=timeout,
                retries=retries,
                max_tokens=min(max_tokens, 128),
                json_mode=True,
            )
            if error:
                raise RuntimeError(error)
            result.update({
                "judge": _parse_unified_score(text),
                "raw_response": text,
                "usage": usage,
            })
            return result

        if kind in {"locomo_refined_binary", "locomo_mem0_binary", "shortqa"}:
            if kind == "shortqa":
                messages = _shortqa_prompt(row)
            elif kind == "locomo_mem0_binary":
                messages = _locomo_mem0_prompt(row)
            else:
                messages = [
                    {"role": "system", "content": "You are a careful benchmark evaluator."},
                    {"role": "user", "content": LOCOMO_REFINED_STYLE_PROMPT.format(
                        question=_question(row),
                        gold_answers=json.dumps(_reference_answers(row), ensure_ascii=False),
                        prediction=_prediction(row),
                    )},
                ]
            text, usage, error = _chat_text(
                url=url, model=model, messages=messages, timeout=timeout,
                retries=retries, max_tokens=max_tokens, json_mode=True,
            )
            if error:
                raise RuntimeError(error)
            judge = _parse_binary(text)
            if kind == "locomo_mem0_binary":
                judge["metric"] = "j_score"
            result.update({"judge": judge, "raw_response": text, "usage": usage})
            return result

        if kind == "mab_lme":
            task = _mab_task_type(row, mab_types)
            if task is None:
                raise ValueError("Missing MAB-LME question_type; pass --mab-source or include question_type in predictions")
            messages, prompt_name = _mab_prompt(task, row)
            text, usage, error = _chat_text(
                url=url, model=model, messages=messages, timeout=timeout,
                retries=retries, max_tokens=min(max_tokens, 16), json_mode=False,
            )
            if error:
                raise RuntimeError(error)
            result.update({
                "judge_category": task,
                "prompt_name": prompt_name,
                "judge": _parse_binary(text),
                "raw_response": text,
                "usage": usage,
            })
            return result

        if kind == "msrs_geval":
            judge, raw_responses, usages = _judge_msrs_geval(
                row,
                url=url,
                model=model,
                timeout=timeout,
                retries=retries,
                max_tokens=max_tokens,
            )
            result.update({
                "judge": judge,
                "raw_responses": raw_responses,
                "usage": usages,
            })
            return result

        if kind == "graphrag_binary":
            text, usage, error = _chat_text(
                url=url,
                model=model,
                messages=_graphrag_binary_prompt(row),
                timeout=timeout,
                retries=retries,
                max_tokens=min(max_tokens, 16),
                json_mode=False,
            )
            if error:
                raise RuntimeError(error)
            judge = _parse_binary(text)
            judge["metric"] = "llm_acc"
            result.update({"judge": judge, "raw_response": text, "usage": usage})
            return result

        if kind == "graphrag_factuality":
            question = _question(row)
            answer = _prediction(row)
            reference = "\n".join(_reference_answers(row))
            raw: dict[str, str] = {}

            answer_text, answer_usage, answer_error = _chat_text(
                url=url, model=model,
                messages=[{"role": "user", "content": GRAPHRAG_STATEMENT_PROMPT.format(question=question, answer=answer)}],
                timeout=timeout, retries=retries, max_tokens=max_tokens, json_mode=True,
            )
            raw["answer_statements"] = answer_text
            if answer_error:
                raise RuntimeError(f"answer statement generation failed: {answer_error}")
            answer_statements = _parse_statements(answer_text)
            if answer_statements is None:
                raise ValueError("Could not parse answer statements")

            reference_text, reference_usage, reference_error = _chat_text(
                url=url, model=model,
                messages=[{"role": "user", "content": GRAPHRAG_STATEMENT_PROMPT.format(question=question, answer=reference)}],
                timeout=timeout, retries=retries, max_tokens=max_tokens, json_mode=True,
            )
            raw["ground_truth_statements"] = reference_text
            if reference_error:
                raise RuntimeError(f"ground-truth statement generation failed: {reference_error}")
            reference_statements = _parse_statements(reference_text)
            if reference_statements is None:
                raise ValueError("Could not parse ground-truth statements")

            classification_text, classification_usage, classification_error = _chat_text(
                url=url, model=model,
                messages=[{"role": "user", "content": GRAPHRAG_CLASSIFICATION_PROMPT.format(
                    question=question,
                    answer_statements=json.dumps(answer_statements, ensure_ascii=False),
                    ground_truth_statements=json.dumps(reference_statements, ensure_ascii=False),
                )}],
                timeout=timeout, retries=retries, max_tokens=max_tokens, json_mode=True,
            )
            raw["classification"] = classification_text
            if classification_error:
                raise RuntimeError(f"classification failed: {classification_error}")
            classification = _parse_classification(classification_text)
            if classification is None:
                raise ValueError("Could not parse TP/FP/FN classification")
            tp, fp, fn = (len(classification[key]) for key in ("TP", "FP", "FN"))
            score = _f1(tp, fp, fn)
            result.update({
                "judge": {
                    "metric": "factuality_f1", "score": score, "factuality_f1": score,
                    "tp": tp, "fp": fp, "fn": fn,
                    "answer_statements": answer_statements,
                    "ground_truth_statements": reference_statements,
                    "classification": classification,
                },
                "raw_responses": raw,
                "usage": {
                    "answer_statements": answer_usage,
                    "ground_truth_statements": reference_usage,
                    "classification": classification_usage,
                },
            })
            return result

        raise ValueError(f"Unsupported evaluator kind: {kind}")
    except Exception as exc:
        result.update({"judge": {"score": None, "label": "ERROR"}, "raw_response": "", "usage": None, "error": repr(exc)})
        return result


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument(
        "--judge-protocol",
        "--graphrag-protocol",
        default=None,
        choices=sorted(JUDGE_PROTOCOL_ALIASES),
        help=(
            "GraphRAG-Bench, LoCoMo, or MSRS-Story protocol; defaults to "
            "factuality_f1, refined, or msrs_geval_relevance respectively."
        ),
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8009/v1")
    parser.add_argument("--model", default="/raid5/zhiyangli/model/Qwen2.5-32B-Instruct")
    parser.add_argument("--mab-source", type=Path, default=DEFAULT_MAB_SOURCE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--categories", default=None)
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid scored rows already present in --output.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        config = benchmark_config(args.benchmark, args.judge_protocol)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    rows = _read_jsonl(args.predictions)
    categories = (
        {item.strip() for item in args.categories.split(",") if item.strip()}
        if args.categories is not None else config["categories"]
    )
    protocol_rows = (
        [row for row in rows if str(row.get("category", row.get("type"))) in categories]
        if categories is not None else rows
    )
    eligible = [
        row for row in protocol_rows
        if args.include_errors or (not row.get("error") and _prediction(row).strip())
    ]
    if args.limit is not None:
        eligible = eligible[:args.limit]
    if not eligible:
        raise SystemExit("No eligible prediction rows found")

    mab_types: dict[tuple[str, str], str] = {}
    if config["kind"] == "mab_lme":
        if args.mab_source.is_file():
            mab_types = _load_mab_types(args.mab_source)
        elif not any(_mab_task_type(row, {}) for row in eligible):
            raise SystemExit(f"MAB source not found and predictions have no question_type: {args.mab_source}")

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    indexed_rows = list(enumerate(eligible))
    cached = (
        _load_cached_results(
            args.output,
            indexed_rows,
            benchmark=args.benchmark,
            protocol=config["judge_protocol"],
            model=args.model,
        )
        if args.resume
        else {}
    )
    judge_items = [item for item in indexed_rows if item[0] not in cached]
    results: list[dict[str, Any]] = list(cached.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(
            _judge_one, index, row, benchmark=args.benchmark, url=endpoint,
            model=args.model, timeout=args.timeout, retries=args.retries,
            max_tokens=args.max_tokens, mab_types=mab_types,
            protocol=config["judge_protocol"],
        ) for index, row in judge_items]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            results.append(future.result())
            if done % 20 == 0 or done == len(futures):
                print(
                    f"judged {done}/{len(futures)} "
                    f"(reused {len(cached)})",
                    flush=True,
                )
    results.sort(key=lambda item: item["index"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    scores = [
        float(result["judge"]["score"])
        for result in results
        if isinstance(result.get("judge", {}).get("score"), (int, float))
        and math.isfinite(float(result["judge"]["score"]))
    ]
    raw_scores = [
        float(result["judge"]["raw_score_1_5"])
        for result in results
        if isinstance(result.get("judge", {}).get("raw_score_1_5"), (int, float))
        and math.isfinite(float(result["judge"]["raw_score_1_5"]))
    ]
    labels = Counter(result.get("judge", {}).get("label", "ERROR") for result in results)
    by_category: dict[str, list[float]] = defaultdict(list)
    for result in results:
        score = result.get("judge", {}).get("score")
        if isinstance(score, (int, float)) and math.isfinite(float(score)):
            by_category[str(result.get("judge_category", result.get("category")))].append(float(score))

    summary = {
        "benchmark": args.benchmark,
        "evaluator": config["evaluator"],
        "prompt_version": config["evaluator"],
        "judge_protocol": config["judge_protocol"],
        "predictions": str(args.predictions),
        "model": args.model,
        "endpoint": endpoint,
        "n_input": len(rows), "n_protocol": len(protocol_rows),
        "n_eligible": len(eligible), "n_scored": len(scores),
        "n_reused": len(cached),
        "n_errors": len(results) - len(scores),
        "score": _mean(scores),
        "score_percent": 100 * _mean(scores) if scores else None,
        "raw_score_1_5": _mean(raw_scores) if raw_scores else None,
        "labels": dict(labels),
        "by_category": {
            key: {"n": len(values), "score": _mean(values), "score_percent": 100 * _mean(values)}
            for key, values in sorted(by_category.items())
        },
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
