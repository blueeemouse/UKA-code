from graphiti_core.prompts.extract_edges import ExtractedEdges

from ragbench.methods.memory._robust_openai_client import (
    _normalize_edge_items,
    _normalize_payload_for_schema,
)


def test_edge_normalizer_preserves_current_graphiti_name_schema():
    normalized = _normalize_edge_items(
        [
            {
                "source_entity_name": "Marie Curie",
                "target_entity_name": "Pierre Curie",
                "relation_type": "married to",
                "fact": "Marie Curie married Pierre Curie in 1895.",
                "episode_indices": [0, "1"],
            }
        ]
    )

    validated = ExtractedEdges.model_validate(normalized)

    assert normalized == {
        "edges": [
            {
                "source_entity_name": "Marie Curie",
                "target_entity_name": "Pierre Curie",
                "relation_type": "MARRIED_TO",
                "fact": "Marie Curie married Pierre Curie in 1895.",
                "valid_at": None,
                "invalid_at": None,
                "episode_indices": [0, 1],
            }
        ]
    }
    assert validated.edges[0].source_entity_name == "Marie Curie"
    assert validated.edges[0].target_entity_name == "Pierre Curie"


def test_edge_normalizer_accepts_string_source_target_aliases():
    normalized = _normalize_payload_for_schema(
        {
            "source": "Marie Curie",
            "target": "Pierre Curie",
            "relation": "worked with",
            "description": "They worked together on radioactivity.",
        },
        ExtractedEdges,
    )

    assert normalized["edges"][0]["source_entity_name"] == "Marie Curie"
    assert normalized["edges"][0]["target_entity_name"] == "Pierre Curie"
    ExtractedEdges.model_validate(normalized)


def test_legacy_numeric_edge_is_not_emitted_as_current_schema():
    normalized = _normalize_edge_items(
        [
            {
                "source_entity_id": 1,
                "target_entity_id": 2,
                "relation_type": "works with",
                "fact": "The entities worked together.",
            }
        ]
    )

    assert normalized == {"edges": []}
