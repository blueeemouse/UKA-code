import json

import pytest

from ragbench.data.loaders.nq_rear import load_nq_rear


def test_nq_rear_loader_uses_shared_corpus_and_maps_supporting_contexts(tmp_path):
    questions_path = tmp_path / "nq_rear.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "question": "Who wrote the book?",
                    "reference": ["Jane Doe"],
                    "contexts": [
                        {
                            "title": "Example page",
                            "text": "Jane Doe wrote it.",
                            "is_supporting": True,
                        },
                        {
                            "title": "Other page",
                            "text": "Distractor.",
                            "is_supporting": False,
                        },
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
    assert samples[0].metadata["corpus_scope"] == "shared"
    assert samples[0].metadata["supporting_context_count"] == 1
    assert len(samples[0].context_docs) == 2


def test_nq_rear_loader_reuses_corpus_and_supports_caps(tmp_path):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {"question": "What?", "reference": ["yes"], "contexts": []},
                {"question": "Why?", "reference": ["because"], "contexts": []},
            ]
        ),
        encoding="utf-8",
    )
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps(
            [
                {"idx": "p1", "title": "First", "text": "first passage"},
                {"idx": "p2", "title": "Second", "text": "second passage"},
            ]
        ),
        encoding="utf-8",
    )

    samples = load_nq_rear(
        questions_path,
        corpus_path,
        n_samples=2,
        corpus_max_docs=1,
    )

    assert len(samples) == 2
    assert samples[0].context_docs is samples[1].context_docs
    assert len(samples[0].context_docs) == 1
    assert samples[0].context_docs[0].doc_id == "p1"


@pytest.mark.parametrize("bad_value", [{}, "not-a-list"])
def test_nq_rear_loader_rejects_non_list_corpus(tmp_path, bad_value):
    questions_path = tmp_path / "questions.json"
    questions_path.write_text("[]", encoding="utf-8")
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(json.dumps(bad_value), encoding="utf-8")

    with pytest.raises(ValueError, match="corpus must be a JSON list"):
        load_nq_rear(questions_path, corpus_path)
