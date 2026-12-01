from pathlib import Path

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.structure.graphrag_ms import (
    GraphRAGConfig,
    GraphRAGContext,
    MicrosoftGraphRAG,
    _select_hybrid_docs,
    _tokens,
)


class FakeLLM:
    model = "fake-model"
    base_url = "http://localhost:8000/v1"

    def __init__(self):
        self.calls = []

    def complete(self, prompt, *, system=None, max_tokens=256, temperature=0.0, stop=None):
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })
        return LLMResponse("short answer", prompt_tokens=11, completion_tokens=2)


def _sample() -> Sample:
    return Sample(
        qid="conversation-1",
        sample_id="conversation-1",
        question="",
        answers=[],
        context_docs=[
            Document("doc-a", "Alice likes tea.", title="Alice"),
            Document("doc-b", "Bob likes coffee.", title="Bob"),
        ],
    )


def test_hybrid_selection_uses_current_question_and_bridge_docs():
    docs = _sample().context_docs
    selected = _select_hybrid_docs(docs, "Who likes tea?", 1)
    assert [doc.doc_id for doc in selected] == ["doc-a"]


def test_main_hybrid_tokenization_and_graph_settings_are_preserved(tmp_path: Path):
    assert _tokens("hello_world an tea") == {"hello", "world", "tea"}
    method = MicrosoftGraphRAG(FakeLLM(), GraphRAGConfig(workspace_root=str(tmp_path)))
    assert method._settings()["embed_text"]["names"] == [
        "text_unit_text",
        "entity_description",
    ]


def test_community_reports_use_independent_completion_budget(tmp_path: Path):
    config = GraphRAGConfig(
        workspace_root=str(tmp_path),
        index_max_tokens=4096,
        answer_max_tokens=128,
        community_report_max_tokens=4096,
    )
    settings = MicrosoftGraphRAG(FakeLLM(), config)._settings()

    assert settings["completion_models"]["default_completion_model"]["call_args"]["max_tokens"] == 128
    assert settings["completion_models"]["index_completion_model"]["call_args"]["max_tokens"] == 4096
    assert settings["completion_models"]["community_report_completion_model"]["call_args"]["max_tokens"] == 4096
    assert settings["community_reports"]["completion_model_id"] == "community_report_completion_model"


def test_index_and_query_models_are_explicitly_separate(tmp_path: Path):
    config = GraphRAGConfig(
        workspace_root=str(tmp_path),
        index_max_tokens=4096,
        answer_max_tokens=128,
    )
    settings = MicrosoftGraphRAG(FakeLLM(), config)._settings()

    assert settings["completion_models"]["index_completion_model"]["call_args"]["max_tokens"] == 4096
    assert settings["completion_models"]["query_completion_model"]["call_args"]["max_tokens"] == 128
    assert settings["extract_graph"]["completion_model_id"] == "index_completion_model"
    assert settings["summarize_descriptions"]["completion_model_id"] == "index_completion_model"


def test_official_queries_use_answer_limits(tmp_path: Path):
    config = GraphRAGConfig(
        workspace_root=str(tmp_path),
        answer_max_tokens=37,
        temperature=0.25,
    )
    settings = MicrosoftGraphRAG(FakeLLM(), config)._settings()

    query_model = settings["completion_models"]["query_completion_model"]
    assert query_model["call_args"]["max_tokens"] == 37
    assert query_model["call_args"]["temperature"] == 0.25
    assert settings["local_search"]["completion_model_id"] == "query_completion_model"
    assert settings["global_search"]["completion_model_id"] == "index_completion_model"


def test_local_settings_follow_main_prompt_and_lcc_default(tmp_path: Path):
    settings = MicrosoftGraphRAG(
        FakeLLM(), GraphRAGConfig(workspace_root=str(tmp_path))
    )._settings()

    assert settings["local_search"]["prompt"] == "prompts/graphrag_short_answer.txt"
    assert settings["cluster_graph"]["use_lcc"] is True


def test_official_local_query_uses_main_query_adapter(tmp_path: Path, monkeypatch):
    import scripts.graphrag_local_query as local_query

    prompt = tmp_path / "prompts" / "graphrag_short_answer.txt"
    prompt.parent.mkdir()
    prompt.write_text("short prompt", encoding="utf-8")
    calls = {}

    def fake_query(workspace, args, question):
        calls.update(workspace=workspace, args=args, question=question)
        return "answer", {"entities": [{"id": "e1"}]}

    monkeypatch.setattr(local_query, "query_local", fake_query)
    method = MicrosoftGraphRAG(
        FakeLLM(),
        GraphRAGConfig(
            workspace_root=str(tmp_path),
            query_method="local",
            local_search_prompt=str(prompt),
            embedding_base_url="http://localhost:8017/v1",
            community_level=2,
        ),
    )
    method._workspace = tmp_path

    prediction, context, _ = method._official_query(Query(qid="q1", question="Who?"))

    assert prediction == "answer"
    assert context == {"entities": [{"id": "e1"}]}
    assert calls["question"] == "Who?"
    assert calls["args"].llm_base_url == "http://localhost:8000/v1"
    assert calls["args"].embed_base_url == "http://localhost:8017/v1"
    assert calls["args"].local_search_prompt == str(prompt)


def test_corpus_workspace_is_shared_across_query_run_ids(tmp_path: Path):
    local = MicrosoftGraphRAG(
        FakeLLM(),
        GraphRAGConfig(workspace_root=str(tmp_path), dataset_name="medical", run_id="local"),
    )
    global_method = MicrosoftGraphRAG(
        FakeLLM(),
        GraphRAGConfig(workspace_root=str(tmp_path), dataset_name="medical", run_id="global"),
    )

    assert local._workspace_for_corpus() == global_method._workspace_for_corpus()


def test_corpus_workspace_isolated_across_models(tmp_path: Path):
    qwen = MicrosoftGraphRAG(
        FakeLLM(),
        GraphRAGConfig(
            workspace_root=str(tmp_path),
            dataset_name="medical",
            graphrag_llm_model="qwen2.5-7b-instruct",
        ),
    )
    llama = MicrosoftGraphRAG(
        FakeLLM(),
        GraphRAGConfig(
            workspace_root=str(tmp_path),
            dataset_name="medical",
            graphrag_llm_model="llama-3.1-8b-instruct",
        ),
    )

    assert qwen._workspace_for_corpus() != llama._workspace_for_corpus()


def test_answer_uses_framework_answer_limits_and_trace(tmp_path: Path):
    llm = FakeLLM()
    config = GraphRAGConfig(
        workspace_root=str(tmp_path),
        answer_max_tokens=37,
        temperature=0.25,
    )
    method = MicrosoftGraphRAG(llm, config)
    method._sample = _sample()
    method._graph = GraphRAGContext(tmp_path / "missing-output")
    method._prepare_meta = {"workspace": str(tmp_path), "index_reused": True}

    answer, trace = method.answer(Query(qid="conversation-1-q1", question="Who likes tea?"))

    # Sample.question is intentionally empty; the query passed to answer is
    # what drives hybrid source selection in the memory benchmark.
    assert answer.text == "short answer"
    assert llm.calls[0]["max_tokens"] == 37
    assert llm.calls[0]["temperature"] == 0.25
    assert trace.token_usage == {"prompt_tokens": 11, "completion_tokens": 2}
    assert trace.extra["query_method"] == "hybrid"
    assert trace.extra["answer_max_tokens"] == 37
