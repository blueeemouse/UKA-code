from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable

from ragbench.llm.base import LLMClient


SYSTEM_PROMPT = (
    "You are an evaluation judge. Compare a predicted answer against the "
    "reference answer(s) for the question. Return only JSON."
)


@dataclass
class JudgeResult:
    score: float
    raw: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, value))


def parse_judge_score(text: str) -> float:
    """Parse a 0-1 judge score from JSON, falling back to the first number."""
    stripped = text.strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            for key in ("score", "similarity", "llm_as_a_judge"):
                if key in data:
                    return _clamp_score(float(data[key]))
    except (TypeError, ValueError, json.JSONDecodeError):
        pass

    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", stripped)
    if not match:
        return 0.0
    value = float(match.group(0))
    if value > 1.0 and value <= 100.0:
        value /= 100.0
    return _clamp_score(value)


def build_judge_prompt(
    *,
    question: str,
    prediction: str,
    gold_answers: Iterable[str],
) -> str:
    gold_text = "\n".join(f"- {answer}" for answer in gold_answers) or "- "
    return (
        "Score how semantically similar the predicted answer is to the "
        "reference answer(s). Use 1.0 if it is fully equivalent, 0.0 if it is "
        "wrong or unrelated, and intermediate values for partial matches.\n\n"
        f"Question:\n{question}\n\n"
        f"Reference answer(s):\n{gold_text}\n\n"
        f"Predicted answer:\n{prediction}\n\n"
        'Return exactly: {"score": <number between 0 and 1>}'
    )


def llm_as_a_judge(
    *,
    llm: LLMClient,
    question: str,
    prediction: str,
    gold_answers: Iterable[str],
    max_tokens: int = 32,
) -> JudgeResult:
    prompt = build_judge_prompt(
        question=question,
        prediction=prediction,
        gold_answers=gold_answers,
    )
    response = llm.complete(
        prompt,
        system=SYSTEM_PROMPT,
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return JudgeResult(
        score=parse_judge_score(response.text),
        raw=response.text,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
    )
