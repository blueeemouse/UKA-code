"""Method-identity labelling for the MemGPT/Letta adapter.

Guards the Tier 0 split: ``agent_loop`` is the only MemGPT paper-aligned
identity; ``retrieval_prompt``/``workflow`` are Letta-as-memory baselines and
must be machine-labelled as such in every trace.
"""

from __future__ import annotations

import logging

from ragbench.methods.memory.letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod


class _AnswerLLM:
    model = "/local/test-model"

    def complete(self, prompt, *, max_tokens, temperature):  # pragma: no cover - not called
        raise AssertionError("identity helpers must not call the answer LLM")


def _method(**overrides) -> MemGPTLettaMemoryMethod:
    config = MemGPTLettaConfig(**overrides)
    return MemGPTLettaMemoryMethod(config, _AnswerLLM())


def test_agent_loop_is_the_only_paper_aligned_identity():
    method = _method(answer_mode="agent_loop")
    identity = method._identity_trace_fields()

    assert method.method_family() == "memgpt_paper_agentloop"
    assert identity["method_family"] == "memgpt_paper_agentloop"
    assert identity["paper_aligned"] is True
    assert identity["paper_components"]["self_directed_tool_loop"] is True
    # C5 is declared out of scope for single-question benchmarks.
    assert identity["paper_components"]["queue_manager_memory_pressure"] is False


def test_retrieval_prompt_is_labelled_as_memory_backend():
    identity = _method(answer_mode="retrieval_prompt")._identity_trace_fields()

    assert identity["method_family"] == "letta_memory_backend"
    assert identity["paper_aligned"] is False
    assert identity["paper_components"]["self_directed_tool_loop"] is False
    assert "not a MemGPT reproduction" in identity["identity_note"]


def test_workflow_is_labelled_as_memory_backend():
    identity = _method(answer_mode="workflow")._identity_trace_fields()

    assert identity["method_family"] == "letta_memory_backend"
    assert identity["paper_aligned"] is False


def test_backend_mode_under_memgpt_letta_name_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="ragbench.methods.memory.letta"):
        _method(method_name="memgpt_letta", answer_mode="workflow")

    assert any("not a MemGPT reproduction" in record.getMessage() for record in caplog.records)


def test_explicit_backend_method_name_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="ragbench.methods.memory.letta"):
        method = _method(method_name="letta_retrieval", answer_mode="retrieval_prompt")

    assert method.method_family() == "letta_memory_backend"
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
