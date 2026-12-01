import json

from ragbench.data.loaders.locomo import load_locomo


def test_locomo_context_docs_repeat_session_timestamp_per_turn(tmp_path) -> None:
    dataset_path = tmp_path / "locomo.json"
    dataset_path.write_text(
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
                    "qa": [],
                }
            ]
        ),
        encoding="utf-8",
    )

    sample = load_locomo(dataset_path)[0]

    assert len(sample.context_docs) == 2
    assert all("[Session time: 1:56 pm on 8 May, 2023]" in doc.text for doc in sample.context_docs)
    assert [turn["content"] for turn in sample.conversation_turns] == ["Hello.", "Hi."]
    assert all(
        doc.metadata["timestamp"] == "1:56 pm on 8 May, 2023" for doc in sample.context_docs
    )


def test_conversation_loader_excludes_category_five(tmp_path) -> None:
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps([{
        "sample_id": "s", "conversation": {},
        "qa": [{"question": "q1", "answer": "a", "category": 1},
               {"question": "q5", "adversarial_answer": "bad", "category": 5}],
    }]))
    sample = load_locomo(path)[0]
    assert [(q["qid"], q["category"]) for q in sample.qa_items] == [("s_q0", 1)]
