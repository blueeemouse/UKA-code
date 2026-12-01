"""Tier 1/2 paper-alignment behaviour for the MemGPT/Letta adapter.

Covers the pure logic that can be verified without a live Letta server:
paper system prompt / core-memory blocks, chunk-level ingestion with turn-level
source ids, rank scoring, answer extraction, and agent-loop retrieval
reconstruction.
"""

from __future__ import annotations

from ragbench.core.types import Query, Sample
from ragbench.methods.memory.letta import (
    MEMGPT_INGESTION_SYSTEM_PROMPT,
    MEMGPT_PAPER_SYSTEM_PROMPT,
    MemGPTLettaConfig,
    MemGPTLettaMemoryMethod,
    MemoryChunk,
)


class _AnswerLLM:
    model = "/local/test-model"

    def complete(self, prompt, *, max_tokens, temperature):  # pragma: no cover - not called
        raise AssertionError("these helpers must not call the answer LLM")


def _method(**overrides) -> MemGPTLettaMemoryMethod:
    return MemGPTLettaMemoryMethod(MemGPTLettaConfig(**overrides), _AnswerLLM())


def _sample() -> Sample:
    turns = [
        {"session_id": "session_1", "turn_id": "D1:0", "speaker": "A", "content": "hello", "timestamp": "t1"},
        {"session_id": "session_1", "turn_id": "D1:1", "speaker": "B", "content": "x" * 400, "timestamp": "t1"},
        {"session_id": "session_1", "turn_id": "D1:2", "speaker": "A", "content": "bye", "timestamp": "t1"},
        {"session_id": "session_2", "turn_id": "D2:0", "speaker": "A", "content": "other", "timestamp": "t2"},
    ]
    return Sample(qid="q0", question="q", answers=["a"], conversation_turns=turns)


# --- Tier 1: system prompt / core memory --------------------------------


def test_default_mode_keeps_letta_prompt_when_no_archival_tools():
    method = _method(answer_mode="agent_loop")
    assert method._resolve_system_prompt("<memory>default</memory>") is None


def test_paper_mode_replaces_prompt_without_needing_server_default():
    method = _method(answer_mode="agent_loop", system_prompt_mode="memgpt_paper")
    resolved = method._resolve_system_prompt(None)
    assert resolved == MEMGPT_PAPER_SYSTEM_PROMPT
    assert "archival_memory_search" in resolved


def test_paper_prompt_override_is_honoured():
    method = _method(answer_mode="agent_loop", system_prompt_mode="memgpt_paper", paper_system_prompt="CUSTOM")
    assert method._resolve_system_prompt(None) == "CUSTOM"


def test_default_mode_still_augments_archival_guidance():
    method = _method(answer_mode="agent_loop", additional_tools=["archival_memory_search"])
    resolved = method._resolve_system_prompt("<memory>\n</memory>")
    assert resolved is not None and "<archival_memory>" in resolved


def test_backend_modes_never_rewrite_the_system_prompt():
    # The agent loop is unused in backend modes, so the paper prompt must not be
    # applied even if inherited from the shared method config.
    method = _method(answer_mode="workflow", system_prompt_mode="memgpt_paper")
    assert method._resolve_system_prompt("<memory></memory>") is None


def test_core_memory_blocks_are_opt_in():
    assert _method(answer_mode="agent_loop")._core_memory_blocks_payload() is None
    blocks = _method(answer_mode="agent_loop", core_memory_blocks=True)._core_memory_blocks_payload()
    assert [block["label"] for block in blocks] == ["persona", "human"]


def test_isolated_qa_sets_autoclear_and_detaches_cross_query_tools():
    method = _method(answer_mode="agent_loop", core_memory_blocks=True)
    calls: list[tuple[str, str, dict]] = []

    def fake_request(http_method: str, path: str, **kwargs):
        calls.append((http_method, path, kwargs))
        if http_method == "POST" and path == "/v1/agents/agent-1/recompile":
            return {}
        if http_method == "GET":
            return [
                {"id": "conv", "name": "conversation_search"},
                {"id": "archival-search", "name": "archival_memory_search"},
                {"id": "core", "name": "core_memory_replace"},
            ]
        return {"id": "agent-1", "system": "default"}

    method._request = fake_request  # type: ignore[assignment]
    method._current_answer_system_prompt = "QA SYSTEM"

    # Creation payload is the first request in this mocked sequence.
    method._create_agent("sample-1")
    create_payload = calls[0][2]["json"]
    assert create_payload["message_buffer_autoclear"] is True

    method._configure_isolated_qa("agent-1")
    detach_paths = [path for http_method, path, _ in calls if http_method == "PATCH" and "/detach/" in path]
    assert "/v1/agents/agent-1/tools/detach/conv" in detach_paths
    assert "/v1/agents/agent-1/tools/detach/core" in detach_paths
    assert not any("detach/archival-search" in path for path in detach_paths)
    assert any(path.endswith("/reset-messages") for _, path, _ in calls)


# --- Tier 2: chunk ingestion + turn-level provenance --------------------


def test_session_granularity_is_one_unit_per_session_with_all_turn_ids():
    chunks = _method(ingestion_granularity="session")._memory_chunks(_sample())
    assert [chunk.session_id for chunk in chunks] == ["session_1", "session_2"]
    assert chunks[0].turn_ids == ["D1:0", "D1:1", "D1:2"]
    assert chunks[0].tag is None


def test_chunk_granularity_splits_and_tags_each_chunk():
    chunks = _method(ingestion_granularity="chunk", ingestion_chunk_tokens=60)._memory_chunks(_sample())
    session_1 = [chunk for chunk in chunks if chunk.session_id == "session_1"]
    assert len(session_1) >= 2
    # every turn id is preserved, first occurrence in order (a sentence-split turn
    # may repeat across chunks, hence the dedupe)
    preserved = [turn_id for chunk in session_1 for turn_id in chunk.turn_ids]
    assert list(dict.fromkeys(preserved)) == ["D1:0", "D1:1", "D1:2"]
    assert all(chunk.tag and chunk.tag.startswith("chunk:session_1:") for chunk in session_1)
    assert all("(chunk " in chunk.text for chunk in session_1)


# --- Tier 2: sentence-boundary splitting inside an oversized turn --------


def test_split_sentences_keeps_delimiters_and_handles_cjk():
    method = _method()
    assert method._split_sentences("A. B! C?") == ["A.", "B!", "C?"]
    assert method._split_sentences("你好。我好！") == ["你好。", "我好！"]


def test_line_under_budget_is_returned_unchanged():
    method = _method()
    line = "A: short sentence."
    assert method._split_oversized_line(line, 100) == [line]


def test_oversized_turn_is_split_to_budget_without_losing_words():
    method = _method()
    sentences = [f"Sentence number {i} with some extra words to add tokens." for i in range(30)]
    line = "A: " + " ".join(sentences)
    pieces = method._split_oversized_line(line, 50)
    assert len(pieces) > 1
    assert all(method._approx_token_count(piece) <= 50 for piece in pieces)
    assert set(line.split()) == set(" ".join(pieces).split())


def test_monster_sentence_without_boundaries_is_hard_split():
    method = _method()
    pieces = method._split_oversized_line("A: " + "x" * 4000, 100)
    assert len(pieces) > 1
    assert all(method._approx_token_count(piece) <= 100 for piece in pieces)


def test_chunk_mode_splits_one_oversized_turn_across_chunks_keeping_turn_id():
    long_turn = {
        "session_id": "session_1",
        "turn_id": "D1:0",
        "speaker": "A",
        "content": " ".join(f"Sentence {i} with enough words to matter here." for i in range(60)),
        "timestamp": "t1",
    }
    sample = Sample(qid="q0", question="q", answers=["a"], conversation_turns=[long_turn])
    chunks = _method(ingestion_granularity="chunk", ingestion_chunk_tokens=80)._memory_chunks(sample)

    assert len(chunks) > 1
    # a sentence-split turn keeps its turn id in every chunk it spans (deduped)
    assert all(chunk.turn_ids == ["D1:0"] for chunk in chunks)
    # no chunk body exceeds the configured budget
    for chunk in chunks:
        body = chunk.text.split("\n", 1)[1]
        assert MemGPTLettaMemoryMethod._approx_token_count(body) <= 80


def test_source_ids_prefers_chunk_level_then_session_level():
    method = _method(answer_mode="retrieval_prompt")
    method._chunk_source_map = {"chunk:s1:1": ["D1:0"]}
    method._session_turn_ids_map = {"s1": ["D1:0", "D1:1"]}

    assert method._source_ids_for_tags(["chunk:s1:1", "s1"]) == ["D1:0"]
    assert method._source_ids_for_tags(["s1"]) == ["D1:0", "D1:1"]
    assert method._source_ids_for_tags(["unknown"]) == []


# --- Tier 2: rank score --------------------------------------------------


def _search_result(passage_id: str, tags: list[str], score: float = 0.0) -> dict:
    return {"passage": {"id": passage_id, "text": passage_id, "tags": tags}, "score": score, "metadata": {}}


def test_letta_score_mode_preserves_raw_score():
    docs = _method(retrieval_score_mode="letta")._results_to_docs([_search_result("p1", ["s1"], 0.0)])
    assert docs[0].score == 0.0


def test_rank_score_mode_orders_top_hit_highest():
    results = [_search_result("p1", []), _search_result("p2", []), _search_result("p3", [])]
    docs = _method(retrieval_score_mode="rank")._results_to_docs(results)
    assert [doc.score for doc in docs] == [3.0, 2.0, 1.0]


# --- Tier 1: answer extraction ------------------------------------------


def test_agent_answer_accepts_message_content_and_assistant_message_keys():
    for key in ("message", "content", "assistant_message"):
        method = _method(answer_mode="agent_loop")
        response = {
            "messages": [
                {
                    "message_type": "tool_call_message",
                    "tool_call": {"name": "send_message", "arguments": {key: f"answer via {key}"}},
                }
            ]
        }
        assert method._extract_agent_answer(response) == f"answer via {key}"


# --- Tier 1: agent-loop retrieval reconstruction ------------------------


def _tool_call(query: str) -> dict:
    return {
        "message_type": "tool_call_message",
        "tool_call": {"name": "archival_memory_search", "arguments": {"query": query}},
    }


def test_agent_archival_queries_dedupes_and_filters_other_tools():
    method = _method(answer_mode="agent_loop")
    messages = [
        _tool_call("six flags"),
        _tool_call("six flags"),
        _tool_call("birthday"),
        {"message_type": "tool_call_message", "tool_call": {"name": "send_message", "arguments": {"message": "hi"}}},
    ]
    assert method._agent_archival_queries(messages) == ["six flags", "birthday"]


def test_reconstruction_replays_queries_and_keeps_provenance():
    method = _method(answer_mode="agent_loop", agent_loop_reconstruct_retrieval=True)
    method._chunk_source_map = {"chunk:s1:1": ["D1:0"]}
    method._current_agent_id = "agent-1"

    calls: list[str] = []

    def fake_search(query: str):
        calls.append(query)
        return [_search_result("p1", ["chunk:s1:1"]), _search_result("p2", ["chunk:s1:1"])], 1.0

    method._search_passages = fake_search  # type: ignore[assignment]
    docs, queries, latency_ms, error = method._reconstruct_agent_retrieval([_tool_call("six flags")])

    assert calls == ["six flags"]
    assert queries == ["six flags"]
    assert latency_ms == 1.0
    assert error is None
    assert [doc.doc_id for doc in docs] == ["p1", "p2"]
    assert docs[0].metadata["source_ids"] == ["D1:0"]


def test_reconstruction_records_search_errors_without_raising():
    method = _method(answer_mode="agent_loop", agent_loop_reconstruct_retrieval=True)
    method._current_agent_id = "agent-1"

    def failing_search(query: str):
        raise RuntimeError("letta down")

    method._search_passages = failing_search  # type: ignore[assignment]
    docs, queries, _latency, error = method._reconstruct_agent_retrieval([_tool_call("q")])

    assert docs == [] and queries == ["q"]
    assert error is not None and "letta down" in error


def test_memory_chunk_is_a_plain_dataclass():
    chunk = MemoryChunk(session_id="s", timestamp="t", text="x", turn_ids=["a"], tag="chunk:s:1")
    assert chunk.tag == "chunk:s:1"


def test_agentic_ingestion_sends_each_unit_through_agent_and_restores_qa_prompt():
    method = _method(
        answer_mode="agent_loop",
        ingestion_mode="agentic_ingest",
        additional_tools=["archival_memory_insert"],
        max_steps=7,
    )
    method._current_answer_system_prompt = "QA SYSTEM"
    calls: list[tuple[str, str, dict]] = []

    def fake_request(http_method: str, path: str, **kwargs):
        calls.append((http_method, path, kwargs))
        if path.endswith("/messages"):
            return {
                "messages": [
                    {
                        "message_type": "tool_call_message",
                        "tool_call": {"name": "archival_memory_insert", "arguments": {}},
                    },
                    {
                        "message_type": "tool_call_message",
                        "tool_call": {"name": "send_message", "arguments": {"message": "ok"}},
                    },
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "step_count": 2},
            }
        return {}

    method._request = fake_request  # type: ignore[assignment]
    stats = method._run_agentic_ingestion(
        "agent-1",
        [
            MemoryChunk(session_id="s", timestamp="t", text="first", turn_ids=["t1"]),
            MemoryChunk(session_id="s", timestamp="t", text="second", turn_ids=["t2"]),
        ],
    )

    message_calls = [call for call in calls if call[1].endswith("/messages")]
    assert len(message_calls) == 2
    assert message_calls[0][2]["json"]["max_steps"] == 7
    assert "first" in message_calls[0][2]["json"]["messages"][0]["content"]
    assert "second" in message_calls[1][2]["json"]["messages"][0]["content"]
    assert stats["prepare_llm_call_count"] == 2
    assert stats["prepare_llm_total_tokens"] == 28
    assert stats["agentic_ingestion_step_count"] == 4
    assert stats["agentic_ingestion_tool_call_count"] == 4
    assert stats["agentic_ingestion_tool_names"] == [
        "archival_memory_insert",
        "send_message",
        "archival_memory_insert",
        "send_message",
    ]
    patch_calls = [call for call in calls if call[0] == "PATCH"]
    assert [call[2]["json"]["system"] for call in patch_calls] == [MEMGPT_INGESTION_SYSTEM_PROMPT, "QA SYSTEM"]


def test_agentic_ingestion_requires_agent_loop_and_archival_insert_tool():
    method = _method(ingestion_mode="agentic_ingest", answer_mode="workflow")
    try:
        method._validate_ingestion_config()
    except ValueError as exc:
        assert "answer_mode" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("agentic ingestion must require the Letta agent loop")

    method = _method(ingestion_mode="agentic_ingest", answer_mode="agent_loop")
    try:
        method._validate_ingestion_config()
    except ValueError as exc:
        assert "archival_memory_insert" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("agentic ingestion must expose archival insert")


# --- Integration: full agent-loop answer path (mocked HTTP) -------------


def test_agent_loop_applies_prefix_reconstructs_and_labels_trace():
    method = _method(
        answer_mode="agent_loop",
        agent_loop_user_prefix="SEARCH FIRST",
        agent_loop_reconstruct_retrieval=True,
        retrieval_score_mode="rank",
        core_memory_blocks=True,
        system_prompt_mode="memgpt_paper",
    )
    method._current_agent_id = "agent-1"
    method._chunk_source_map = {"chunk:s1:1": ["D1:0"]}
    method._last_prepare_stats = {}
    captured: dict = {}

    def fake_request(http_method: str, path: str, **kwargs):
        if path.endswith("/reset-messages"):
            return {}
        assert path == "/v1/agents/agent-1/messages"
        captured["payload"] = kwargs["json"]
        return {
            "messages": [
                {
                    "message_type": "tool_call_message",
                    "tool_call": {"name": "archival_memory_search", "arguments": {"query": "six flags"}},
                },
                {
                    "message_type": "tool_call_message",
                    "tool_call": {"name": "send_message", "arguments": {"message": "Six Flags"}},
                },
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3, "step_count": 2},
            "stop_reason": "end_turn",
        }

    method._request = fake_request  # type: ignore[assignment]
    method._search_passages = lambda query: ([_search_result("p1", ["chunk:s1:1"])], 0.5)  # type: ignore[assignment]

    answer, trace = method.answer(Query(qid="q0", question="Where did we go?"))

    assert captured["payload"]["messages"][0]["content"].startswith("SEARCH FIRST")
    assert answer.text == "Six Flags"
    assert trace.prompt.startswith("SEARCH FIRST")
    assert [doc.doc_id for doc in trace.retrieved_docs] == ["p1"]
    assert trace.retrieved_docs[0].score == 1.0
    assert trace.retrieved_docs[0].metadata["source_ids"] == ["D1:0"]
    assert trace.extra["agent_loop_retrieval_reconstructed"] is True
    assert trace.extra["agent_loop_retrieval_queries"] == ["six flags"]
    assert trace.extra["retrieval_score_mode"] == "rank"
    assert trace.extra["paper_aligned"] is True
    assert trace.extra["paper_components"]["core_memory_blocks"] is True
