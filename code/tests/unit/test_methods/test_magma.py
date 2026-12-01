import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from ragbench.core.types import Query, Sample
from ragbench.core.types import Document
from ragbench.methods.memory.magma import (
    MAGMAConfig,
    MAGMADocumentQAConfig,
    MAGMADocumentQAMethod,
    MAGMAMemoryMethod,
)


class _AnswerLLM:
    def complete(self, prompt, **kwargs):
        assert "Alice visited Paris" in prompt
        return SimpleNamespace(text="Answer: Paris", prompt_tokens=4, completion_tokens=2)


class _Runtime:
    def __init__(self):
        self.nodes = []
        self.graph_db = SimpleNamespace(nodes={})
        self.llm_controller = SimpleNamespace(llm=SimpleNamespace(
            prompt_tokens=7, completion_tokens=3, call_count=4,
            usage_call_count=4, latency_ms=123.4,
        ))

    def add_event(self, content, *, timestamp, metadata):
        node_id = f"node-{len(self.nodes)}"
        node = SimpleNamespace(node_id=node_id, content_narrative=content, timestamp=timestamp, attributes=metadata)
        self.nodes.append(node)
        self.graph_db.nodes[node_id] = node
        return node_id

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "fake_nodes.json").write_text(json.dumps([
            {"node_id": n.node_id, "text": n.content_narrative, "timestamp": n.timestamp.isoformat(), "attributes": n.attributes}
            for n in self.nodes
        ]), encoding="utf-8")

    def load(self, path):
        self.nodes = [SimpleNamespace(node_id=item["node_id"], content_narrative=item["text"],
            timestamp=item["timestamp"], attributes=item["attributes"])
            for item in json.loads((Path(path) / "fake_nodes.json").read_text(encoding="utf-8"))]
        self.graph_db.nodes = {node.node_id: node for node in self.nodes}


class _Builder:
    calls = []

    def __init__(self, *, cache_dir, llm_model, use_episodes, embedding_model, trg, llm_controller, encoder_model):
        self.trg = trg
        self.llm_controller = llm_controller
        self.node_index = {}

    def build_memory(self, sample):
        self.__class__.calls.append(sample)
        events_created = 0
        for session_id, session in sample.conversation.sessions.items():
            for turn_index, turn in enumerate(session.turns):
                self.trg.add_event(
                    f"[{turn.speaker}]: {turn.text}",
                    timestamp=datetime(2000, 1, 1) + timedelta(seconds=turn_index),
                    metadata={"session_id": session_id, "dia_id": turn.dia_id, "original_text": turn.text},
                )
                events_created += 1
        return {"events_added": events_created, "link_breakdown": {"context": 1, "causal": 2}}


class _QueryEngine:
    def __init__(self, runtime, index):
        self.runtime = runtime
        self.index = index
        self.top_k = None

    def query(self, question, *, top_k):
        self.top_k = top_k
        return SimpleNamespace(anchor_nodes=self.runtime.nodes[:top_k], metadata={"query_type": "general"}), "Alice visited Paris."


class _AnswerFormatter:
    def build_qa_prompt(self, context, question, *, use_enhanced, category):
        return f"UPSTREAM PROMPT\n{context}\nQUESTION: {question}"

    def extract_answer(self, response, question):
        return response.removeprefix("Answer: ").strip()


def _fake_modules():
    _Builder.calls = []
    return {
        "builder": SimpleNamespace(MemoryBuilder=_Builder),
        "query": SimpleNamespace(QueryEngine=_QueryEngine),
        "formatter": SimpleNamespace(AnswerFormatter=_AnswerFormatter),
    }


def _configure_fake_runtime(method, runtime, modules):
    method._create_runtime = lambda: runtime  # type: ignore[method-assign]
    method._import_modules = lambda: modules  # type: ignore[method-assign]


def test_magma_uses_upstream_builder_and_preserves_source_ids_and_native_prompt(tmp_path):
    method = MAGMAMemoryMethod(MAGMAConfig(memory_dir=str(tmp_path), top_k=10), _AnswerLLM())
    runtime, modules = _Runtime(), _fake_modules()
    _configure_fake_runtime(method, runtime, modules)
    sample = Sample(qid="s", question="", answers=[], metadata={"dataset": "locomo", "session_summary": {"session_1_summary": "Alice and Bob discuss travel"}}, conversation_turns=[
        {"speaker": "Alice", "content": "I visited Paris", "session_id": "session_1", "turn_id": "1:0"},
        {"speaker": "Bob", "content": "That sounds lovely", "session_id": "session_1", "turn_id": "1:1"},
    ])

    method.prepare_sample(sample)
    answer, trace = method.answer(Query(qid="q", question="Where did Alice visit?"))

    prepared = _Builder.calls[0]
    assert list(prepared.conversation.sessions) == [1]
    assert prepared.session_summary == {"session_1_summary": "Alice and Bob discuss travel"}
    assert answer.text == "Paris"
    assert method._node_source_map == {"node-0": ["1:0"], "node-1": ["1:1"]}
    assert trace.retrieved_docs[0].metadata["source_ids"] == ["1:0"]
    assert trace.prompt.startswith("UPSTREAM PROMPT")
    assert method.query_engine.top_k == 10
    assert method.get_prepare_metadata()["memory_llm_total_tokens"] == 10
    assert method.get_prepare_metadata()["prepare_llm_call_count"] == 4
    assert method.get_prepare_metadata()["prepare_llm_latency_ms"] == 123.4
    assert method.get_prepare_metadata()["prepare_llm_prompt_tokens"] == 7
    assert method.get_prepare_metadata()["prepare_token_usage_available"] is True
    assert method.get_prepare_metadata()["link_stats"] == {"context": 1, "causal": 2}


def test_magma_longmemeval_source_attribution_is_session_level(tmp_path):
    sample = Sample(qid="s", question="", answers=[], metadata={"dataset": "longmemeval"})
    assert MAGMAMemoryMethod._source_ids(sample, {"session_id": "session-2"}, 0) == ["session-2"]


def test_magma_leaves_missing_timestamp_for_upstream_fallback(tmp_path):
    method = MAGMAMemoryMethod(MAGMAConfig(memory_dir=str(tmp_path)), _AnswerLLM())
    method._modules = _fake_modules()
    sample = Sample(qid="s", question="", answers=[], conversation_turns=[
        {"speaker": "Alice", "content": "Hello", "session_id": "session_1", "turn_id": "1:0"},
    ])

    native, _ = method._to_magma_sample(sample)

    assert native.conversation.sessions[1].date_time == ""


def test_magma_timestamp_keeps_locomo_format_and_normalizes_iso_for_upstream():
    assert MAGMAMemoryMethod._timestamp("1:56 pm on 8 May, 2023") == "1:56 pm on 8 May, 2023"
    assert MAGMAMemoryMethod._timestamp("2023-05-08T13:56:00") == "2023-05-08 13:56:00"


def test_magma_docqa_adapts_context_docs_and_preserves_ids(tmp_path):
    method = MAGMADocumentQAMethod(
        MAGMADocumentQAConfig(memory_dir=str(tmp_path)),
        _AnswerLLM(),
    )
    runtime, modules = _Runtime(), _fake_modules()
    _configure_fake_runtime(method, runtime, modules)
    sample = Sample(qid="q1", question="Where did Alice visit?", answers=["Paris"], context_docs=[
        Document(doc_id="wiki-17", title="Alice", text="Alice visited Paris."),
        Document(doc_id="wiki-18", title="Alice trip", text="Alice also visited Rome."),
    ])

    method.prepare_sample(sample)

    native = _Builder.calls[0]
    session = next(iter(native.conversation.sessions.values()))
    assert list(native.conversation.sessions) == ["document_0", "document_1"]
    assert session.date_time == ""
    assert method._node_source_map == {"node-0": ["wiki-17"], "node-1": ["wiki-18"]}
    assert all("session_id" not in node.attributes for node in runtime.nodes)
    assert all(node.timestamp is None for node in runtime.nodes)
    assert method.config.top_k == 5


def test_magma_docqa_removes_session_and_fallback_time_signals_only():
    event = SimpleNamespace(
        node_id="event-1",
        node_type="EVENT",
        timestamp=datetime(2026, 1, 1),
        attributes={"session_id": "document_0", "dia_id": "wiki-17", "dates_mentioned": [{"original": "yesterday"}]},
    )
    session = SimpleNamespace(node_id="session-1", node_type="SESSION", attributes={"session_id": "document_0"})
    links = {
        "belongs": SimpleNamespace(properties={"sub_type": "BELONGS_TO_SESSION"}),
        "close": SimpleNamespace(properties={"sub_type": "TEMPORALLY_CLOSE"}),
        "before": SimpleNamespace(properties={"sub_type": "PRECEDES"}),
        "context": SimpleNamespace(properties={"sub_type": "CONTEXT_NEIGHBOR"}),
    }

    class _Graph:
        def __init__(self):
            self.nodes = {"event-1": event, "session-1": session}
            self.links = dict(links)

        def delete_node(self, node_id):
            self.nodes.pop(node_id, None)
            self.links.pop("belongs", None)

        def delete_link(self, link_id):
            self.links.pop(link_id, None)

        def update_node(self, node_id, updates):
            for key, value in updates.items():
                setattr(self.nodes[node_id], key, value)

    method = MAGMADocumentQAMethod(MAGMADocumentQAConfig(memory_dir="/tmp/magma-docqa-policy-test"), _AnswerLLM())
    method.runtime = SimpleNamespace(graph_db=_Graph())

    policy = method._apply_runtime_adapter_policy()

    assert "session-1" not in method.runtime.graph_db.nodes
    assert "session_id" not in event.attributes
    assert "dates_mentioned" not in event.attributes
    assert event.timestamp is None
    assert set(method.runtime.graph_db.links) == {"before", "context"}
    assert policy["docqa_adapter_policy"]["temporal_proximity_links_removed"] == 1
    assert policy["docqa_adapter_policy"]["sequence_and_context_links_preserved"] is True


def test_magma_snapshot_load_reuses_graph_without_reingestion(tmp_path):
    modules = _fake_modules()
    sample = Sample(qid="s", question="", answers=[], metadata={"dataset": "locomo"}, conversation_turns=[
        {"speaker": "Alice", "content": "I visited Paris", "session_id": "s1", "turn_id": "s1:0"},
    ])
    saved_runtime = _Runtime()
    save = MAGMAMemoryMethod(MAGMAConfig(memory_dir=str(tmp_path), memory_snapshot_mode="save", memory_snapshot_dir=str(tmp_path / "snapshots")), _AnswerLLM())
    _configure_fake_runtime(save, saved_runtime, modules)
    save.prepare_sample(sample)

    loaded_runtime = _Runtime()
    load = MAGMAMemoryMethod(MAGMAConfig(memory_dir=str(tmp_path), memory_snapshot_mode="load", memory_snapshot_dir=str(tmp_path / "snapshots")), _AnswerLLM())
    _configure_fake_runtime(load, loaded_runtime, modules)
    load.prepare_sample(sample)

    assert loaded_runtime.nodes[0].node_id == "node-0"
    assert load._node_source_map == {"node-0": ["s1:0"]}
    assert load.get_prepare_metadata()["memory_snapshot_mode"] == "load"
