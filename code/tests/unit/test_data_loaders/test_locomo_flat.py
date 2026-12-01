from __future__ import annotations

import json

from ragbench.data.loaders.locomo_flat import load_locomo


def test_locomo_loader_matches_agentic_suite_protocol(tmp_path) -> None:
    path = tmp_path / "locomo.json"
    path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "sample-1",
                    "conversation": {
                        "speaker_a": "Alice",
                        "speaker_b": "Bob",
                        "session_1_date_time": "1:56 pm on 8 May, 2023",
                        "session_1": [
                            {"speaker": "Alice", "dia_id": "D1:1", "text": "Hello."},
                            {"speaker": "Bob", "dia_id": "D1:2", "text": "Hi."},
                        ],
                    },
                    "qa": [
                        {"question": "Who spoke first?", "answer": "Alice", "category": 1},
                        {"question": "Ignored", "answer": "ignored", "category": 5},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    samples = load_locomo(path)

    assert len(samples) == 1
    assert samples[0].qid == "sample-1_q0"
    assert samples[0].answers == ["Alice"]
    assert samples[0].context_docs[0].text == (
        "[Session time: 1:56 pm on 8 May, 2023]\nAlice: Hello."
    )
    assert samples[0].context_docs[0].metadata["timestamp"] == "1:56 pm on 8 May, 2023"


def test_locomo_loader_respects_flat_sample_limit(tmp_path) -> None:
    path = tmp_path / "locomo.json"
    path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "sample-1",
                    "conversation": {
                        "session_1_date_time": "2023-05-08",
                        "session_1": [{"speaker": "Alice", "text": "Hello."}],
                    },
                    "qa": [
                        {"question": "Q1", "answer": "A1", "category": 1},
                        {"question": "Q2", "answer": "A2", "category": 2},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    samples = load_locomo(path, n_samples=1)

    assert [sample.qid for sample in samples] == ["sample-1_q0"]
