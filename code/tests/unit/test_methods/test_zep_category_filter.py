from ragbench.methods.memory._run_zep_async import _select_qa_items


def test_zep_category_filter_keeps_only_requested_categories():
    qa_items = [
        {"qid": "q1", "category": 1},
        {"qid": "q2", "category": "2"},
        {"qid": "q5", "category": 5},
    ]

    selected = _select_qa_items(qa_items, {"1", "2", "3", "4"})

    assert [item["qid"] for item in selected] == ["q1", "q2"]


def test_zep_category_filter_none_preserves_all_questions():
    qa_items = [{"qid": "q1", "category": 1}, {"qid": "q5", "category": 5}]

    assert _select_qa_items(qa_items) == qa_items
