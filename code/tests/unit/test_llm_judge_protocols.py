import json
import math

from scripts.eval_memory_llm_judge import (
    _judge_one,
    _cache_key,
    _load_cached_results,
    _locomo_mem0_prompt,
    _judge_one,
    _parse_binary,
    _parse_unified_score,
    _unified_prompt,
    _weighted_geval_score,
    benchmark_config,
)


def test_arag_protocol_is_explicit_and_does_not_replace_default():
    assert benchmark_config("graphrag_bench_medical")["judge_protocol"] == "factuality_f1"
    assert benchmark_config("graphrag_bench_medical", "arag")["kind"] == "graphrag_binary"
    assert benchmark_config("graphrag_bench_medical", "arag")["evaluator"] == "arag_llm_acc_v3"


def test_unified_protocol_is_available_for_every_benchmark():
    for benchmark in (
        "locomo",
        "mab_lme",
        "hotpotqa",
        "twowikimultihopqa",
        "nq_rear",
        "msrs_story",
        "graphrag_bench_medical",
        "graphrag_bench_novel",
    ):
        config = benchmark_config(benchmark, "unified")
        assert config["kind"] == "unified_llm_score"
        assert config["evaluator"] == "unified_llm_score_v1"
        assert config["judge_protocol"] == "unified_llm_score"


def test_unified_score_parser_normalizes_to_zero_one():
    assert _parse_unified_score('{"score": 5, "reason": "fully correct"}') == {
        "score": 1.0,
        "raw_score_1_5": 5,
        "score_percent": 100.0,
        "label": "SCORE",
        "metric": "unified_llm_score",
        "reason": "fully correct",
    }
    assert _parse_unified_score("3") ["score"] == 0.5


def test_unified_prompt_uses_complementary_mode_only_for_msrs():
    row = {
        "question": "Who wrote the book?",
        "gold_answers": ["Ada Lovelace"],
        "prediction": "The book was written by Ada Lovelace.",
    }
    qa_prompt = _unified_prompt("hotpotqa", row)[1]["content"]
    msrs_prompt = _unified_prompt("msrs_story", row)[1]["content"]
    assert "Reference mode: alternative candidates" in qa_prompt
    assert "Reference mode: complementary" in msrs_prompt
    assert "Do not judge lexical overlap" in qa_prompt


def test_mem0_protocol_is_available_for_original_locomo():
    assert benchmark_config("locomo")["judge_protocol"] == "locomo_refined_style"
    config = benchmark_config("locomo", "mem0")
    assert config["kind"] == "locomo_mem0_binary"
    assert config["evaluator"] == "locomo_mem0_j_score_v1"
    prompt = _locomo_mem0_prompt(
        {
            "category": 2,
            "question": "When did the event happen?",
            "gold_answers": ["2023"],
            "prediction": "Last year.",
        }
    )[1]["content"]
    assert "DATE TOLERANCE" in prompt
    assert "When did the event happen?" in prompt


def test_binary_parser_normalizes_arag_verdicts():
    assert _parse_binary("correct") == {
        "score": 1,
        "label": "CORRECT",
        "reason": "correct",
    }


def test_msrs_geval_is_continuous_and_other_benchmarks_keep_their_protocols():
    config = benchmark_config("msrs_story")
    assert config["kind"] == "msrs_geval"
    assert config["evaluator"] == "msrs_geval_relevance_v1"
    assert config["judge_protocol"] == "msrs_geval_relevance"
    assert benchmark_config("hotpotqa")["kind"] == "shortqa"
    assert benchmark_config("graphrag_bench_medical")["judge_protocol"] == "factuality_f1"


def test_msrs_geval_weighted_score_uses_1_to_5_logprob_mass():
    choice = {
        "logprobs": {
            "content": [
                {
                    "token": "4",
                    "logprob": math.log(0.4),
                    "top_logprobs": [
                        {"token": "1", "logprob": math.log(0.1)},
                        {"token": "2", "logprob": math.log(0.1)},
                        {"token": "3", "logprob": math.log(0.2)},
                        {"token": "4", "logprob": math.log(0.4)},
                        {"token": "5", "logprob": math.log(0.2)},
                    ],
                }
            ]
        }
    }
    score = _weighted_geval_score(choice)
    assert score is not None
    weighted, probabilities = score
    assert abs(weighted - 3.5) < 1e-9
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9


def test_msrs_geval_judge_averages_references_and_normalizes(monkeypatch):
    def fake_chat_text_with_logprobs(**kwargs):
        return (
            "4",
            {"total_tokens": 2},
            {
                "logprobs": {
                    "content": [
                        {
                            "token": "4",
                            "logprob": math.log(0.5),
                            "top_logprobs": [
                                {"token": "1", "logprob": math.log(0.1)},
                                {"token": "2", "logprob": math.log(0.1)},
                                {"token": "3", "logprob": math.log(0.1)},
                                {"token": "4", "logprob": math.log(0.5)},
                                {"token": "5", "logprob": math.log(0.2)},
                            ],
                        }
                    ]
                }
            },
            None,
        )

    monkeypatch.setattr(
        "scripts.eval_memory_llm_judge._chat_text_with_logprobs",
        fake_chat_text_with_logprobs,
    )
    result = _judge_one(
        0,
        {
            "qid": "msrs-story-q1",
            "question": "What happened?",
            "gold_answers": ["Reference one", "Reference two"],
            "prediction": "A long summary.",
        },
        benchmark="msrs_story",
        url="http://judge/v1/chat/completions",
        model="test-model",
        timeout=1,
        retries=0,
        max_tokens=32,
        mab_types={},
    )
    assert result["judge"]["metric"] == "msrs_geval_relevance"
    assert abs(result["judge"]["raw_score_1_5"] - 3.6) < 1e-9
    assert abs(result["judge"]["score"] - 0.65) < 1e-9
    assert abs(result["judge"]["score_percent"] - 65.0) < 1e-9
    assert len(result["judge"]["reference_scores"]) == 2
    assert _parse_binary("incorrect") == {
        "score": 0,
        "label": "WRONG",
        "reason": "incorrect",
    }


def test_arag_judge_uses_official_style_gold_and_prediction_prompt(monkeypatch):
    captured = {}

    def fake_chat_text(**kwargs):
        captured["messages"] = kwargs["messages"]
        return "correct", {"total_tokens": 3}, None

    monkeypatch.setattr("scripts.eval_memory_llm_judge._chat_text", fake_chat_text)
    result = _judge_one(
        0,
        {
            "qid": "q1",
            "question": "Who wrote the book?",
            "gold_answer": "Ada Lovelace",
            "prediction": "The book was written by Ada Lovelace.",
        },
        benchmark="graphrag_bench_medical",
        url="http://judge/v1/chat/completions",
        model="test-model",
        timeout=1,
        retries=0,
        max_tokens=16,
        mab_types={},
        protocol="arag_llm_acc",
    )

    prompt = captured["messages"][1]["content"]
    assert "Ada Lovelace" in prompt
    assert "contains the essential information from the gold answer" in prompt
    # V3 explicitly supplies the question so the judge can reject answers
    # that match the reference text but answer a different question.
    assert "Who wrote the book?" in prompt
    assert result["evaluator"] == "arag_llm_acc_v3"
    assert result["judge_protocol"] == "arag_llm_acc"
    assert result["judge"]["score"] == 1
    assert result["judge"]["metric"] == "llm_acc"


def test_unified_judge_returns_discrete_and_normalized_scores(monkeypatch):
    def fake_chat_text(**kwargs):
        return '{"score": 4, "reason": "core answer is correct"}', {"total_tokens": 6}, None

    monkeypatch.setattr("scripts.eval_memory_llm_judge._chat_text", fake_chat_text)
    result = _judge_one(
        0,
        {
            "qid": "q1",
            "question": "Who wrote the book?",
            "gold_answer": "Ada Lovelace",
            "prediction": "The book was written by Ada Lovelace.",
        },
        benchmark="graphrag_bench_medical",
        url="http://judge/v1/chat/completions",
        model="test-model",
        timeout=1,
        retries=0,
        max_tokens=32,
        mab_types={},
        protocol="unified_llm_score",
    )
    assert result["evaluator"] == "unified_llm_score_v1"
    assert result["judge"]["raw_score_1_5"] == 4
    assert result["judge"]["score"] == 0.75
    assert result["judge"]["score_percent"] == 75.0


def test_resume_cache_requires_matching_protocol_and_model(tmp_path):
    row = {
        "qid": "q1",
        "question": "Who wrote the book?",
        "gold_answer": "Ada Lovelace",
        "prediction": "Ada Lovelace wrote it.",
    }
    key = _cache_key(
        0,
        row,
        benchmark="graphrag_bench_medical",
        protocol="arag_llm_acc",
        model="test-model",
    )
    output = tmp_path / "judge.jsonl"
    output.write_text(
        json.dumps({"index": 0, "cache_key": key, "judge": {"score": 1}}) + "\n",
        encoding="utf-8",
    )

    rows = [(0, row)]
    assert 0 in _load_cached_results(
        output,
        rows,
        benchmark="graphrag_bench_medical",
        protocol="arag_llm_acc",
        model="test-model",
    )
    assert not _load_cached_results(
        output,
        rows,
        benchmark="graphrag_bench_medical",
        protocol="factuality_f1",
        model="test-model",
    )
