from __future__ import annotations

import json
from pathlib import Path

from ragbench.data.loaders.msrs import load_msrs_story, load_msrs_story_corpus


def _write_fixture(root: Path) -> None:
    story = root / "story"
    documents = story / "documents"
    documents.mkdir(parents=True)
    (documents / "chapter_1.txt").write_text("First chapter.", encoding="utf-8")
    (documents / "chapter_2.txt").write_text("Second chapter.", encoding="utf-8")
    (story / "queries_test.json").write_text(
        json.dumps(
            {
                "0": {
                    "query": "What happens?",
                    "squality_query": "What happens?",
                    "gold_documents": ["chapter_1", "chapter_2"],
                    "answer": ["Reference one.", "Reference two."],
                },
                "1": {
                    "query": "What happens next?",
                    "gold_documents": ["chapter_2"],
                    "answer": ["Another reference."],
                },
            }
        ),
        encoding="utf-8",
    )


def test_msrs_story_loader_preserves_shared_corpus_and_references(tmp_path: Path):
    _write_fixture(tmp_path)

    corpus = load_msrs_story_corpus(tmp_path)
    samples = load_msrs_story(tmp_path, split="test")

    assert len(corpus) == 2
    assert len(samples) == 2
    assert samples[0].context_docs is samples[1].context_docs
    assert samples[0].metadata["corpus_scope"] == "shared"
    assert samples[0].answers == ["Reference one.", "Reference two."]
    assert samples[0].supporting_doc_ids == ["chapter_1", "chapter_2"]
    assert samples[0].metadata["reference_count"] == 2


def test_msrs_story_loader_supports_validation_alias_and_sample_limit(tmp_path: Path):
    _write_fixture(tmp_path)
    (tmp_path / "story" / "queries_dev.json").write_text(
        (tmp_path / "story" / "queries_test.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    samples = load_msrs_story(tmp_path, split="validation", n_samples=1)

    assert len(samples) == 1
    assert samples[0].metadata["split"] == "dev"
