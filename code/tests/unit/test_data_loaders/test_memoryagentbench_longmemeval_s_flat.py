from __future__ import annotations

import json

from ragbench.data.loaders.memoryagentbench_longmemeval_s_flat import (
    load_memoryagentbench_longmemeval_s,
)


def test_mab_lme_loader_flattens_questions_and_preserves_timestamps(tmp_path) -> None:
    path = tmp_path / "longmemeval_s.jsonl"
    path.write_text(
        json.dumps(
            {
                "sample_id": "context-1",
                "conversation_turns": [
                    {
                        "turn_id": "turn-1",
                        "role": "user",
                        "session_id": "session-1",
                        "timestamp": "2024-01-02T03:04:05Z",
                        "content": "Remember this.",
                    }
                ],
                "qa_items": [
                    {
                        "qid": "q-1",
                        "question": "What should be remembered?",
                        "answers": ["this"],
                        "metadata": {"question_type": "single-session-user"},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    samples = load_memoryagentbench_longmemeval_s(path)

    assert len(samples) == 1
    assert samples[0].qid == "context-1:q-1"
    assert samples[0].metadata["type"] == "single-session-user"
    assert samples[0].context_docs[0].text == (
        "[Session time: 2024-01-02T03:04:05Z]\nuser: Remember this."
    )
    assert samples[0].context_docs[0].metadata["timestamp"] == "2024-01-02T03:04:05Z"


def test_mab_lme_loader_respects_flat_sample_limit(tmp_path) -> None:
    path = tmp_path / "longmemeval_s.jsonl"
    path.write_text(
        json.dumps(
            {
                "sample_id": "context-1",
                "conversation_turns": [],
                "qa_items": [
                    {"qid": "q-1", "question": "Q1", "answers": ["A1"]},
                    {"qid": "q-2", "question": "Q2", "answers": ["A2"]},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    samples = load_memoryagentbench_longmemeval_s(path, n_samples=1)

    assert [sample.qid for sample in samples] == ["context-1:q-1"]
