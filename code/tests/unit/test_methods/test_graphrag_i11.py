from types import SimpleNamespace

from scripts.graphrag_local_query import _direct_rank, _direct_relationship_context


class _WhitespaceTokenizer:
    def num_tokens(self, text: str) -> int:
        return len(text.split())


def test_i11_direct_rank_does_not_use_graph_links():
    records = [
        SimpleNamespace(source="Alice", target="Bob", description="Alice visited Paris"),
        SimpleNamespace(source="Carol", target="Dave", description="sports event"),
    ]
    ranked = _direct_rank(records, "Where did Alice go?", lambda row: (
        f"{row.source} {row.target} {row.description}"
    ))
    assert ranked[0] is records[0]


def test_i11_direct_relationship_context_preserves_native_columns():
    records = [SimpleNamespace(
        short_id="r1", source="Alice", target="Bob", description="visited Paris",
        weight=1.0, attributes={},
    )]
    context, frame = _direct_relationship_context(
        records, _WhitespaceTokenizer(), max_context_tokens=100,
        include_weight=True,
    )
    assert "-----Relationships-----" in context
    assert list(frame.columns) == ["id", "source", "target", "description", "weight"]
    assert len(frame) == 1
