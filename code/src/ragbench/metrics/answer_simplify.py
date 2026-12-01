"""LLM-based answer simplification before metric computation.

Mirrors Memory-in-the-LLM-Era's code/simplify.py: reduces verbose LLM answers
to their most critical component so that lexical metrics (EM, F1, ROUGE, etc.)
are not unfairly penalised by long-winded but semantically correct answers.
"""

from __future__ import annotations

from typing import Any

from openai import OpenAI

SIMPLIFY_PROMPT = """Your task is to act as an answer simplifier. I will give you a question and a full-sentence answer. You must reduce the answer to its most critical component.
Follow these rules:
1. **Extract the Core Information:** Identify the primary piece of information that directly answers the question.
2. **Remove Extraneous Phrases:** Eliminate phrases like "Based on the information provided...", "The answer is...", and "As per the document...".
3. **Omit Explanations:** Do not include justifications, reasoning, or additional context from the original answer.
4. **Be Concise:** The output should be the shortest possible string that still accurately answers the question.

Example:
Question: "What degree did I graduate with?"
Original Answer: "Based on the information provided, you graduated with a degree in Business Administration."
Simplified Answer: "Business Administration"

Here is the question and answer to simplify:
Question: {question}
Original Answer: {answer}
Simplified Answer:"""


class AnswerSimplifier:
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen2.5-7B-Instruct",
        api_key: str = "EMPTY",
        temperature: float = 0.1,
        max_tokens: int = 150,
    ):
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def simplify(self, question: str, answer: str) -> str:
        """Return the simplified answer, or the original if simplification fails."""
        text = str(answer or "")
        if not text.strip():
            return text

        try:
            prompt = SIMPLIFY_PROMPT.format(question=str(question), answer=text)
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            simplified = (resp.choices[0].message.content or "").strip()
            return simplified or text
        except Exception:
            return text

    def simplify_batch(
        self,
        items: list[dict[str, Any]],
        *,
        question_key: str = "question",
        answer_key: str = "prediction",
        output_key: str = "prediction_simplified",
    ) -> list[dict[str, Any]]:
        """Mutate *items* in-place with a simplified-prediction field and return them."""
        for item in items:
            item[output_key] = self.simplify(
                str(item.get(question_key, "")),
                str(item.get(answer_key, "")),
            )
        return items
