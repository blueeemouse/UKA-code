import json
from pathlib import Path

from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.pipelines.run_document_qa_benchmark import run_document_qa_benchmark


class _SampleMethod(RAGMethod):
    def prepare_sample(self, sample):
        self._last_prepare_stats = {
            "prepare_document_count": len(sample.context_docs),
            "prepare_token_usage_available": False,
        }

    def answer(self, query):
        return Answer("answer"), Trace(token_usage={})


def test_per_sample_runner_writes_one_prepare_record_per_sample(tmp_path: Path):
    samples = [
        Sample(
            qid="q1",
            question="one",
            answers=["answer"],
            context_docs=[Document(doc_id="d1", text="context")],
        ),
        Sample(
            qid="q2",
            question="two",
            answers=["answer"],
            context_docs=[Document(doc_id="d2", text="context")],
        ),
    ]

    metrics = run_document_qa_benchmark(
        _SampleMethod(), samples, tmp_path, "sample-smoke", progress=False
    )

    rows = [
        json.loads(line)
        for line in (tmp_path / "metadata" / "sample-smoke.jsonl").read_text().splitlines()
    ]
    assert metrics["prepare_records"] == 2
    assert "avg_latency_ms" not in metrics
    assert "prompt_tokens_total" not in metrics
    assert "completion_tokens_total" not in metrics
    assert len(rows) == 2
    assert [row["scope"] for row in rows] == ["sample", "sample"]
    assert [row["sample_id"] for row in rows] == ["q1", "q2"]
