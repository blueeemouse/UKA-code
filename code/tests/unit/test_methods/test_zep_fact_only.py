from types import SimpleNamespace

from ragbench.methods.memory.zep_fact_only import ZepFactOnlyContextRenderer


def test_fact_only_keeps_edge_temporal_fields_and_excludes_other_sources():
    edge = SimpleNamespace(
        uuid="edge-1",
        name="Alice -- works_at -- Acme",
        fact="Alice worked at Acme.",
        expired_at="2023-04-01",
        valid_at="2023-01-01",
        invalid_at="2023-03-31",
    )
    results = SimpleNamespace(
        edges=[edge],
        nodes=[SimpleNamespace(uuid="node-1", name="Alice", summary="entity summary")],
        episodes=[SimpleNamespace(uuid="episode-1", content="raw conversation")],
        communities=[SimpleNamespace(uuid="community-1", summary="community summary")],
    )

    rendered = ZepFactOnlyContextRenderer().render(results)

    assert rendered.text == (
        "[Edges]\nAlice -- works_at -- Acme: Alice worked at Acme."
        "(Expired at: 2023-04-01)(Valid from: 2023-01-01)"
        "(Valid until: 2023-03-31)"
    )
    assert "entity summary" not in rendered.text
    assert "raw conversation" not in rendered.text
    assert "community summary" not in rendered.text
    assert rendered.trace_extra["reader_context_mode"] == "facts_only"
    assert rendered.trace_extra["reader_visible_ids"] == {"edge": ["edge-1"]}
    assert rendered.trace_extra["reader_excluded_ids"]["node"] == ["node-1"]


def test_document_qa_fact_only_uses_document_reader_edge_budget(monkeypatch):
    import asyncio
    import ragbench.methods.memory.zep_document_qa as document_qa
    import ragbench.methods.memory.zep_fact_only as fact_only

    captured = {}

    async def fake_run(samples, config, output_dir, run_id, *, context_renderer=None):
        captured["config"] = config
        captured["renderer"] = context_renderer
        return {"ok": True}

    monkeypatch.setattr(document_qa, "async_run_document_qa", fake_run)
    result = asyncio.run(
        fact_only.async_run_document_qa_fact_only(
            [], {"context_edges_limit": 2}, "/tmp", "smoke"
        )
    )

    assert result == {"ok": True}
    assert captured["config"]["method_name"] == "zep_docqa_fact_only"
    assert captured["renderer"].edge_limit == 2


def test_no_entity_summary_keeps_edges_and_episodes_but_excludes_nodes():
    from ragbench.methods.memory.zep_fact_only import ZepNoEntitySummaryContextRenderer

    edge = SimpleNamespace(uuid="edge-1", name="Alice -- likes -- tea", fact="Alice likes tea.")
    episode = SimpleNamespace(
        uuid="episode-1",
        source_description="conversation on 2023-01-01",
        content="Alice said she likes tea.",
    )
    results = SimpleNamespace(
        edges=[edge],
        nodes=[SimpleNamespace(uuid="node-1", name="Alice", summary="entity summary")],
        episodes=[episode],
        communities=[],
    )

    rendered = ZepNoEntitySummaryContextRenderer().render(results)

    assert rendered.text == (
        "[Edges]\nAlice -- likes -- tea: Alice likes tea.\n\n"
        "[Episodes]\nconversation on 2023-01-01: Alice said she likes tea."
    )
    assert "entity summary" not in rendered.text
    assert rendered.trace_extra["reader_context_mode"] == "no_entity_summary"
    assert rendered.trace_extra["reader_visible_ids"] == {
        "edge": ["edge-1"],
        "episode": ["episode-1"],
    }
    assert rendered.trace_extra["reader_excluded_ids"]["node"] == ["node-1"]


def test_document_qa_no_entity_summary_uses_episode_budget(monkeypatch):
    import asyncio
    import ragbench.methods.memory.zep_document_qa as document_qa
    import ragbench.methods.memory.zep_fact_only as fact_only

    captured = {}

    async def fake_run(samples, config, output_dir, run_id, *, context_renderer=None):
        captured["renderer"] = context_renderer
        return {"ok": True}

    monkeypatch.setattr(document_qa, "async_run_document_qa", fake_run)
    result = asyncio.run(
        fact_only.async_run_document_qa_no_entity_summary(
            [], {"context_edges_limit": 2, "context_episodes_limit": 1}, "/tmp", "smoke"
        )
    )

    assert result == {"ok": True}
    assert captured["renderer"].edge_limit == 2
    assert captured["renderer"].episode_limit == 1


def test_document_qa_global_accepts_fact_only_renderer():
    import inspect
    from ragbench.methods.memory.zep_document_qa import async_run_document_qa_global

    assert "context_renderer" in inspect.signature(async_run_document_qa_global).parameters


def test_fact_only_rejects_second_renderer():
    import asyncio
    import pytest
    from ragbench.methods.memory.zep_fact_only import async_run_fact_only

    with pytest.raises(ValueError, match="owns the I04 FactOnly renderer"):
        asyncio.run(async_run_fact_only([], {}, "/tmp", "smoke", context_renderer=object()))
