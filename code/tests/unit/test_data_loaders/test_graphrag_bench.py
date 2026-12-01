import json
from pathlib import Path

from ragbench.data.loaders.graphrag_bench import (
    load_graphrag_bench,
    load_graphrag_bench_corpus,
)
from ragbench.pipelines.run_document_qa_benchmark import _ensure_unique_sample_ids


def _write_fixture(root: Path) -> None:
    (root / "Datasets" / "Corpus").mkdir(parents=True)
    (root / "Datasets" / "Questions").mkdir(parents=True)
    (root / "Datasets" / "Corpus" / "novel.json").write_text(
        json.dumps([{"corpus_name": "Novel-1", "context": "First paragraph.\n\nSecond paragraph."}]),
        encoding="utf-8",
    )
    (root / "Datasets" / "Questions" / "novel_questions.json").write_text(
        json.dumps([
            {
                "id": "duplicate-id",
                "source": "Novel-1",
                "question": "Question one?",
                "answer": "Answer one",
                "question_type": "Fact Retrieval",
                "evidence": ["First paragraph."],
            },
            {
                "id": "duplicate-id",
                "source": "Novel-1",
                "question": "Question two?",
                "answer": "Answer two",
                "question_type": "Fact Retrieval",
                "evidence": "Second paragraph.",
            },
        ]),
        encoding="utf-8",
    )


def test_graphrag_loader_keeps_shared_corpus_and_raw_qids(tmp_path: Path):
    _write_fixture(tmp_path)

    corpus = load_graphrag_bench_corpus(tmp_path, subset="novel", max_chars=1800)
    samples = load_graphrag_bench(tmp_path, subset="novel")

    assert len(corpus) == 1
    assert len(samples) == 2
    assert [sample.qid for sample in samples] == ["duplicate-id", "duplicate-id"]
    assert samples[0].context_docs is samples[1].context_docs
    assert samples[0].metadata["source"] == "Novel-1"
    assert samples[1].metadata["evidence"] == ["Second paragraph."]


def test_document_qa_runner_assigns_stable_ids_only_for_duplicate_qids(tmp_path: Path):
    _write_fixture(tmp_path)
    samples = load_graphrag_bench(tmp_path, subset="novel")

    _ensure_unique_sample_ids(samples)

    assert [sample.sample_id for sample in samples] == [
        "duplicate-id__row0000",
        "duplicate-id__row0001",
    ]
