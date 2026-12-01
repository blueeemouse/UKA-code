from __future__ import annotations

import json

import pytest

from ragbench.data.loaders.natural_questions_memory import (
    load_natural_questions,
    load_nq_open,
    load_nq_rear,
)


def test_nq_html_loader_matches_sample_local_paragraph_contract(tmp_path):
    pytest.importorskip("bs4")
    row = {
        "example_id": 123,
        "question_text": "Who wrote the book?",
        "document_title": "Example page",
        "document_url": "https://example.invalid/example",
        "document_html": (
            "<html><head><style>ignore</style></head><body>"
            "<nav>ignore navigation</nav>"
            "<h1>Example page</h1>"
            "<p>The answer appears in this sufficiently long paragraph.</p>"
            "<p>The answer appears in this sufficiently long paragraph.</p>"
            "<script>ignore script</script>"
            "</body></html>"
        ),
        "annotations": [{"short_answers": [{"start_byte": 0, "end_byte": 0}]}],
        "document_tokens": [],
        "long_answer_candidates": [],
    }
    path = tmp_path / "nq.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    samples = load_natural_questions(path, n_samples=1, skip_empty=False)

    assert len(samples) == 1
    assert samples[0].qid == "123"
    assert samples[0].metadata["dataset"] == "nq_html"
    assert samples[0].metadata["corpus_scope"] == "sample"
    # Main's loader removes duplicate paragraph text while preserving order.
    assert len(samples[0].context_docs) == 1
    assert all(document.title == "Example page" for document in samples[0].context_docs)


def test_nq_open_loader_uses_question_answers_and_shared_dpr_corpus(tmp_path):
    questions_path = tmp_path / "NQ-open.dev.jsonl"
    questions_path.write_text(
        json.dumps({"question": "Who wrote the book?", "answer": ["Jane Doe"]})
        + "\n"
        + json.dumps({"question": "When?", "answer": ["2020"]})
        + "\n",
        encoding="utf-8",
    )
    corpus_path = tmp_path / "psgs_w100.tsv"
    corpus_path.write_text(
        "id\ttext\ttitle\n"
        "p1\tJane Doe wrote the book.\tExample page\n"
        "p2\tIt was published in 2020.\tExample page\n",
        encoding="utf-8",
    )

    samples = load_nq_open(questions_path, corpus_path, n_samples=2)

    assert [sample.qid for sample in samples] == ["nq-open-000000", "nq-open-000001"]
    assert [sample.answers for sample in samples] == [["Jane Doe"], ["2020"]]
    assert samples[0].metadata["dataset"] == "nq_open"
    assert samples[0].metadata["corpus_scope"] == "shared"
    assert samples[0].context_docs is samples[1].context_docs
    assert [document.doc_id for document in samples[0].context_docs] == ["p1", "p2"]
    assert samples[0].context_docs[0].metadata["retrieval_text"].startswith("Example page\n")


def test_nq_open_loader_supports_headerless_tsv_and_corpus_cap(tmp_path):
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(
        json.dumps({"question": "What?", "answer": ["yes"]}) + "\n",
        encoding="utf-8",
    )
    corpus_path = tmp_path / "corpus.tsv"
    corpus_path.write_text(
        "p1\tfirst passage\tFirst\n"
        "p2\tsecond passage\tSecond\n",
        encoding="utf-8",
    )

    samples = load_nq_open(questions_path, corpus_path, corpus_max_docs=1)

    assert len(samples) == 1
    assert len(samples[0].context_docs) == 1
    assert samples[0].context_docs[0].title == "First"


def test_nq_rear_loader_keeps_shared_corpus_and_maps_supporting_contexts(tmp_path):
    questions_path = tmp_path / "nq_rear.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "question": "Who wrote the book?",
                    "reference": ["Jane Doe"],
                    "contexts": [
                        {"title": "Example page", "text": "Jane Doe wrote it.", "is_supporting": True},
                        {"title": "Other page", "text": "Distractor.", "is_supporting": False},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    corpus_path = tmp_path / "nq_rear_corpus.json"
    corpus_path.write_text(
        json.dumps(
            [
                {"idx": 7, "title": "Example page", "text": "Jane Doe wrote it."},
                {"idx": 8, "title": "Other page", "text": "Distractor."},
            ]
        ),
        encoding="utf-8",
    )

    samples = load_nq_rear(questions_path, corpus_path)

    assert len(samples) == 1
    assert samples[0].qid == "nq-rear-0000"
    assert samples[0].answers == ["Jane Doe"]
    assert samples[0].supporting_doc_ids == ["7"]
    assert samples[0].metadata["dataset"] == "nq_rear"
    assert samples[0].metadata["supporting_context_count"] == 1
    assert len(samples[0].context_docs) == 2
