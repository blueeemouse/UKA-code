import json
from pathlib import Path

from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.pipelines.run_document_qa_global import run_document_qa_global_benchmark


class _CountingMethod(RAGMethod):
    def __init__(self):
        self.prepare_calls = 0
        self.answer_calls = 0
        self.cleanup_calls = 0

    def prepare_sample(self, sample):
        self.prepare_calls += 1
        self.prepared_doc_count = len(sample.context_docs)

    def cleanup_sample(self, sample):
        self.cleanup_calls += 1

    def answer(self, query):
        self.answer_calls += 1
        return Answer("answer"), Trace(
            retrieved_docs=[],
            prompt=query.question,
            raw_completion="answer",
            token_usage={},
        )


def test_global_runner_prepares_and_cleans_once(tmp_path: Path):
    docs = [Document(doc_id="d1", text="shared context")]
    samples = [
        Sample(qid="q1", question="one", answers=["answer"], context_docs=docs),
        Sample(qid="q2", question="two", answers=["answer"], context_docs=docs),
    ]
    corpus = Sample(
        qid="medical::corpus",
        question="",
        answers=[],
        context_docs=docs,
        sample_id="medical::corpus",
    )
    method = _CountingMethod()

    metrics = run_document_qa_global_benchmark(
        method, samples, corpus, tmp_path, "global-smoke"
    )

    assert method.prepare_calls == 1
    assert method.answer_calls == 2
    assert method.cleanup_calls == 1
    assert metrics["n_samples"] == 2
    assert metrics["corpus_scope"] == "subset"
    assert metrics["inference_latency_avg_ms"] is None
    assert metrics["inference_prompt_tokens_total"] == 0
    assert metrics["inference_completion_tokens_total"] == 0
    assert metrics["prepare_records"] == 1
    assert metrics["prepare_errors"] == 0
    assert "avg_latency_ms" not in metrics
    assert "prompt_tokens_total" not in metrics
    assert "completion_tokens_total" not in metrics
    metadata_rows = [
        json.loads(line)
        for line in (tmp_path / "metadata" / "global-smoke.jsonl").read_text().splitlines()
    ]
    assert len(metadata_rows) == 1
    assert metadata_rows[0]["scope"] == "corpus"
    assert metadata_rows[0]["sample_id"] == "medical::corpus"
    assert "long_form" in metrics
    assert metrics["long_form"]["rouge_l"] == 1.0
