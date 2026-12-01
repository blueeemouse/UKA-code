import json

from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Query, Sample, Trace
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.metrics.llm_as_judge import llm_as_a_judge, parse_judge_score
from ragbench.pipelines.run_method import run_method


class FakeLLM(LLMClient):
    def __init__(self, response_text: str = '{"score": 0.75}') -> None:
        self.response_text = response_text
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(
            text=self.response_text,
            prompt_tokens=11,
            completion_tokens=3,
        )


class ConstantMethod(RAGMethod):
    def answer(self, query: Query) -> tuple[Answer, Trace]:
        return Answer(text="Paris"), Trace(
            token_usage={"prompt_tokens": 5, "completion_tokens": 2},
            latency_ms=10.0,
        )


def test_parse_judge_score_accepts_json_and_clamps_values():
    assert parse_judge_score('{"score": 0.8}') == 0.8
    assert parse_judge_score("score: 75") == 0.75
    assert parse_judge_score('{"score": 1.5}') == 1.0
    assert parse_judge_score("no score") == 0.0


def test_llm_as_a_judge_returns_score_and_usage():
    llm = FakeLLM('{"score": 0.5}')

    result = llm_as_a_judge(
        llm=llm,
        question="Capital of France?",
        prediction="Paris",
        gold_answers=["Paris, France"],
    )

    assert result.score == 0.5
    assert result.prompt_tokens == 11
    assert result.completion_tokens == 3
    assert "Reference answer(s):" in llm.prompts[0]


def test_run_method_writes_llm_as_a_judge_metric(tmp_path):
    samples = [
        Sample(qid="1", question="Capital of France?", answers=["Paris"]),
        Sample(qid="2", question="Capital of France?", answers=["Paris"]),
    ]

    metrics = run_method(
        ConstantMethod(),
        samples,
        output_dir=tmp_path,
        run_id="judge_test",
        save_traces=True,
        progress=False,
        judge_llm=FakeLLM('{"score": 0.75}'),
    )

    assert metrics["llm_as_a_judge"] == 0.75
    assert metrics["llm_as_a_judge_n"] == 2.0
    assert metrics["llm_as_a_judge_prompt_tokens_total"] == 22
    assert metrics["llm_as_a_judge_completion_tokens_total"] == 6

    metric_path = tmp_path / "metrics" / "judge_test.json"
    saved = json.loads(metric_path.read_text())
    assert saved["llm_as_a_judge"] == 0.75

    pred_path = tmp_path / "predictions" / "judge_test.jsonl"
    first_prediction = json.loads(pred_path.read_text().splitlines()[0])
    assert first_prediction["llm_as_a_judge"] == 0.75
