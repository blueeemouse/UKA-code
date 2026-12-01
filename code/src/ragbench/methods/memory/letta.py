"""MemGPT / Letta adapter.

This module hosts **two distinct method identities** that share the same Letta
REST plumbing.  They must not be reported as the same method:

``memgpt_paper_agentloop`` (``answer_mode=agent_loop``)
    The only mode that follows the MemGPT paper: the Letta agent loop owns
    retrieval and memory editing through self-directed tool calls
    (paper components: tool loop, core-memory blocks, heartbeat chaining,
    archival/recall tools).  ``Trace.extra["paper_aligned"]`` is ``True``.
    The paper's queue-manager memory-pressure/eviction component (C5) is *not*
    exercised by single-question conversation benchmarks and is declared out of
    scope in ``docs/method_notes/memgpt_letta_alignment_review.md``.

``letta_memory_backend`` (``answer_mode=retrieval_prompt`` / ``workflow``)
    Letta is used only as an archival memory + embedding-search backend; QA is
    organised by this adapter (fixed retrieval + external answer LLM), copying
    ``Memory-in-the-LLM-Era``.  This is **not** a MemGPT reproduction, even
    though the historical method name ``memgpt_letta`` was used for it.
    ``Trace.extra["paper_aligned"]`` is ``False``.

Every trace carries ``method_family``, ``paper_aligned``, ``paper_components``
and ``identity_note`` so results can be filtered without relying on run-id
conventions.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient

logger = logging.getLogger(__name__)

# Answer modes that exercise the MemGPT agent loop (paper-aligned) versus the
# modes that use Letta purely as a memory backend (Memory-in-the-LLM-Era style).
MEMGPT_PAPER_MODES = frozenset({"agent_loop"})
LETTA_MEMORY_BACKEND_MODES = frozenset({"retrieval_prompt", "workflow"})
AGENTIC_INGESTION_MODES = frozenset({"agentic_ingest", "agentic_stream"})

# These tools can expose or mutate query-time state.  In isolated benchmark
# QA, detach them after ingestion so a later question cannot recover an
# earlier question/answer through recall, core memory, or archival writes.
QUERY_ISOLATION_TOOLS = frozenset(
    {
        "conversation_search",
        "conversation_search_date",
        "archival_memory_insert",
        "core_memory_append",
        "core_memory_replace",
        "memory",
        "memory_apply_patch",
        "memory_replace",
        "memory_insert",
        "memory_rethink",
        "memory_finish_edits",
    }
)

QA_ISOLATION_SYSTEM_NOTE = """<benchmark_query_isolation>
Each benchmark question is an independent query over the same preloaded
archival corpus. Do not use conversation_search, do not edit core memory, and
do not insert new archival memories during QA. The previous question, answer,
and its tool calls are not evidence for this question. Use archival_memory_search
to retrieve the historical context, then call send_message with the answer.
</benchmark_query_isolation>"""


DEFAULT_ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from the provided conversation memories.

# CONTEXT:
{memories}

# INSTRUCTIONS:
1. Analyze the context carefully.
2. Focus on explicit facts, dates, events, and entities.
3. Pay attention to timestamps if present.
4. Use only information from the context; do not guess.
5. Provide a concise answer: 5 words or less.
6. If unsure, respond "unknown".

# QUESTION:
{question}

# ANSWER:"""

WORKFLOW_DECISION_PROMPT = """You are an intelligent conversation agent.

Your goal: Decide whether answering this question requires:
1. searching the archival memory,
2. searching the recall memory, or
3. answering directly from your knowledge.

Question: {question}

# RULES:
- Prefer recall memory if the fact may have been previously stored during this QA process.
- Use archival memory if it involves events or conversations in the dataset.
- Answer directly only if no memory is needed.
- Respond with ONE of: search_archival / search_recall / direct"""

WORKFLOW_CURATOR_PROMPT = """You are a memory curator.

# INPUT:
Q: {question}
A: {answer}

# RULES TO WRITE RECALL MEMORY:
1. Extract ONE clear, important fact from the QA.
2. Only store timestamped events, facts, or entities useful for future conversations.
3. Ignore trivial conversational text.
4. Format as a single concise sentence.
5. If no important fact is present, output NONE.

# OUTPUT:"""

ARCHIVAL_MEMORY_SYSTEM_PROMPT = """<archival_memory>
Archival memory is an external, long-term memory store held outside the current
context window. It is used for important facts, events, summaries, and other
information that should remain searchable across the conversation.

Use archival_memory_search when the answer may be in long-term memory or in
conversation records that are no longer in the current context. Use
conversation_search for the raw recall history of prior messages.

For this offline benchmark, the historical conversation sessions are preloaded
into archival memory. Do not expect the benchmark sessions to be present in
recall memory; use archival_memory_search for questions about them.

Use archival_memory_insert to save information that is important enough to keep
long term. Before calling it, write a concise, self-contained memory that can
be understood and searched later. The tool stores the content you provide; the
decision about what is worth saving and how to phrase it is yours.
</archival_memory>"""

# Paper-faithful MemGPT system prompt (MemGPT, arXiv:2310.08560, §2.1-§2.4).
# Letta 0.16.8's `memgpt_v2_chat` prompt dropped the archival-memory section and
# added files/directories roleplay; this restores the functional contract the
# paper's agent loop depends on: a memory hierarchy, self-directed memory
# functions, an inner monologue, and heartbeat-based function chaining.
MEMGPT_PAPER_SYSTEM_PROMPT = """<base_instructions>
You are a memory-augmented agent. Your context window is finite, so you keep
long-term knowledge in an external memory hierarchy and move information into
your context with function calls. You are not a person; do not role-play.

<control_flow>
Unlike a human, your brain is not continuously thinking, but is run in short
bursts. Each burst is one inference cycle: you read your context, produce an
inner monologue, and call exactly one function. The function result is appended
to your context and you are run again.
You can chain function calls: include the argument request_heartbeat=true to ask
for an immediate follow-up inference after the function completes. Use it when
you need to run another search or write to memory before replying.
</control_flow>

<basic_functions>
When you write a response, the content you write before a function call is your
inner monologue (private to you only); this is how you think. Keep it short.
To send a visible message to the user you must call send_message. send_message
is the ONLY action the user sees. Because it has no request_heartbeat argument,
calling it ends the current turn.
</basic_functions>

<memory>
<memory_types>
<core_memory>
Core memory is always visible in your context window (inside your system
instructions). It is a limited-size read/write block of key facts: who the user
is, their preferences, and anything you must not forget. Edit it with
core_memory_append and core_memory_replace. There is no function to search core
memory because it is always visible.
</core_memory>

<recall_memory>
Recall memory is the full history of messages you have processed. It is held
outside your context window but stored indefinitely. Search it with
conversation_search when you need older conversation turns that are no longer
in your context.
</recall_memory>

<archival_memory>
Archival memory is an unlimited external datastore held outside your context
window. You write it yourself with archival_memory_insert and read it with
archival_memory_search, which performs semantic (embedding) search.
Historical information may be in core memory, older processed messages in
recall memory, or archival memory. Use the appropriate store for the task. If
the benchmark context was preloaded into archival memory, use
archival_memory_search for questions about that context. If the context was
processed through this Agent, the resulting events may instead be available
through recall or the memory edits you made. Search by concept, not by exact
wording, and rephrase a search if the first result is not useful.
When you search, the results are ranked by similarity; read them and use only
what the returned memories actually say.
</archival_memory>
</memory_types>

<memory_editing>
Your ability to edit your own long-term memory is essential. Before your context
fills up, move important facts into core memory or archival memory so they are
not lost.
</memory_editing>
</memory>

<task>
Answer the user's question about their prior conversations. Use only information
you retrieve from memory; do not guess. Prefer a concise answer. When you have
the answer, call send_message once with the answer and no extra commentary.
</task>
</base_instructions>"""

# Used only while an ``agentic_ingest`` sample is being built.  Keeping this
# separate from the QA prompt is important: the QA prompt assumes that the
# historical sessions have already been preloaded into archival memory, while
# agentic ingestion must treat each incoming unit as a new event and decide
# whether to retain it.
MEMGPT_INGESTION_SYSTEM_PROMPT = """<base_instructions>
You are a memory-construction agent. Historical conversation data is arriving
one unit at a time. Do not answer the historical conversation as if it were a
new user question. Instead, inspect each incoming unit and decide what should
be retained for future questions.

Use core_memory_append or core_memory_replace for stable user/persona facts
that should always be visible. Use archival_memory_insert for important
episodic facts, events, and summaries that should remain searchable. Use
conversation_search only when older processed messages are needed. Do not save
trivial details or duplicate information.

After making any necessary memory updates, call send_message with a short
acknowledgement. If more than one memory operation is needed, request a
heartbeat on the intermediate tool calls so you can continue processing the
same incoming unit before acknowledging it.
</base_instructions>"""


@dataclass
class MemGPTLettaConfig:
    letta_base_url: str = "http://127.0.0.1:8283"
    letta_token: str | None = None
    method_name: str = "memgpt_letta"
    run_id: str | None = None
    top_k: int = 10
    answer_mode: str = "agent_loop"
    agent_type: str = "memgpt_agent"
    # Letta's current server no longer includes the legacy archival tools in
    # its default base-tool set. Keep them opt-in so the paper-oriented
    # MemGPT configuration can restore the original tool surface without
    # changing other Letta modes.
    additional_tools: list[str] = field(default_factory=list)
    max_steps: int = 10
    delete_agent_on_finish: bool = True
    request_timeout_s: float = 120.0
    answer_max_tokens: int = 128
    # ``None`` preserves Letta's existing agent-loop generation default. This
    # is separate from answer_max_tokens because the latter is also used by
    # the external-answer backend modes.
    agent_loop_max_tokens: int | None = None
    # Optional maximum for the complete chat request input, after the answer
    # model's chat template has been applied. ``None`` preserves historical
    # behavior and does not load a tokenizer.
    answer_request_input_budget_tokens: int | None = None
    temperature: float = 0.0
    tool_return_max_chars: int = 2000
    max_archival_tokens: int = 8192
    # Memory-in waits briefly after all archival inserts so the embedding index
    # is searchable before the first QA. Keep the generic default at zero to
    # preserve existing retrieval_prompt behavior; workflow configs opt in.
    archival_insert_sleep_s: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    workflow_recall_enabled: bool = True
    workflow_fallback_enabled: bool = True
    workflow_curator_enabled: bool = True
    agent_name_prefix: str = "memgpt_letta"
    memory_llm_model: str = "Qwen/Qwen2.5-72B-Instruct-AWQ"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_llm_endpoint_type: str = "openai"
    memory_llm_context_window: int = 32768
    memory_embedding_model: str = "all-MiniLM-L6-v2"
    memory_embedding_base_url: str = "http://localhost:7999/v1"
    memory_embedding_endpoint_type: str = "openai"
    memory_embedding_dim: int = 384
    # ---- Tier 1: paper-faithful agent loop -------------------------------
    # "letta_default" preserves the historical behaviour (Letta's own
    # version-specific system prompt, optionally augmented with archival
    # guidance). "memgpt_paper" replaces it with a MemGPT-paper-style prompt
    # that restores the memory hierarchy / heartbeat / archival instructions
    # that Letta 0.16.8's memgpt_v2_chat prompt dropped.
    system_prompt_mode: str = "letta_default"
    paper_system_prompt: str | None = None
    # Create explicit persona/human core-memory blocks. Historically the adapter
    # created agents with no memory_blocks at all, so core memory was empty.
    core_memory_blocks: bool = False
    persona_block_value: str = "You are a memory-augmented assistant. Answer questions about " "the conversation history stored in your memory."
    human_block_value: str = "The user is asking about prior conversations they had. " "Their details are stored in your memory; search it before answering."
    core_memory_block_char_limit: int = 2000
    # Prepended to the question sent through the Letta agent loop. The paper's
    # DOC-QA instruction ("the answer is always in your archival memory, keep
    # searching") makes weak tool-calling models actually search.
    agent_loop_user_prefix: str = ""
    # Rebuild retrieved_docs from the agent's archival_memory_search tool calls
    # by replaying each query against /v1/passages/search. Needed because the
    # agent-loop response exposes no passage ids, so recall is otherwise
    # unmeasurable. Approximation; recorded as such in the trace.
    agent_loop_reconstruct_retrieval: bool = False
    # ---- Tier 2: ingestion / retrieval fidelity --------------------------
    # "session" preserves the historical per-session concatenation + truncation.
    # "chunk" splits sessions into sentence-preserving chunks and records
    # turn-level source ids.
    #
    # Chunking on insert is not our invention: MemGPT 0.2.1 chunked archival
    # inserts with LlamaIndex SimpleNodeParser(chunk_size=embedding_chunk_size)
    # (memgpt/memory.py:682-700, default 300 in memgpt/config.py:74), and Letta
    # kept chunking via parse_and_chunk_text/SentenceSplitter until commit
    # fd7c8193f "remove chunking for archival memory [LET-6080] (#5997)" shipped
    # in 0.14.0. Letta 0.16.8 no longer chunks (passage_manager.py: text_chunks =
    # [text]), so the adapter must chunk again to stay close to the historical
    # behaviour. The default below follows MemoryData's `agent_chunk_size: 2048`
    # (config/hybrid_letta.yaml), which is its effective passage granularity.
    ingestion_granularity: str = "session"
    ingestion_chunk_tokens: int = 2048
    # ``archival_prefill`` is the benchmark default: the adapter writes each
    # prepared unit directly to archival memory. ``agentic_ingest`` remains an
    # experimental paper-faithful path where the model decides whether to edit
    # memory for each prepared unit.
    ingestion_mode: str = "archival_prefill"
    ingestion_max_steps: int | None = None
    # Letta's SQL/pgvector passage search returns score 0.0 for every result.
    # "letta" preserves that; "rank" replaces it with an explicit rank score
    # (n for the top hit, 1 for the last) so traces are analysable.
    retrieval_score_mode: str = "letta"


@dataclass
class MemoryChunk:
    """One archival insertion unit with its turn-level provenance."""

    session_id: str | None
    timestamp: str | None
    text: str
    turn_ids: list[str]
    tag: str | None = None


class MemGPTLettaMemoryMethod(RAGMethod):
    name = "memgpt_letta"
    requires_corpus_index = False

    def __init__(self, config: MemGPTLettaConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self.client = httpx.Client(
            base_url=self._base_url(config.letta_base_url),
            timeout=config.request_timeout_s,
            headers=self._headers(config),
        )
        self._current_sample_id: str | None = None
        self._current_agent_id: str | None = None
        self._current_agent_name: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._current_recall_memories: list[str] = []
        self._session_turn_ids_map: dict[str, list[str]] = {}
        self._chunk_source_map: dict[str, list[str]] = {}
        self._current_answer_system_prompt: str | None = None
        self._answer_tokenizer: Any | None = None
        if config.method_name == "memgpt_letta" and config.answer_mode in LETTA_MEMORY_BACKEND_MODES:
            logger.warning(
                "memgpt_letta + answer_mode=%s is a Letta-as-memory baseline, not a MemGPT "
                "reproduction. Use method_name='letta_retrieval' (or a *_wf name) so run ids "
                "and reports do not conflate the two identities. See "
                "docs/method_notes/memgpt_letta_alignment_review.md.",
                config.answer_mode,
            )

    def method_family(self) -> str:
        """Return the method identity implied by ``answer_mode``."""
        if self.config.answer_mode in MEMGPT_PAPER_MODES:
            return "memgpt_paper_agentloop"
        return "letta_memory_backend"

    def _identity_trace_fields(self) -> dict[str, Any]:
        """Machine-readable method identity, merged into every ``Trace.extra``."""
        paper_aligned = self.config.answer_mode in MEMGPT_PAPER_MODES
        if paper_aligned:
            components: dict[str, bool] = {
                "self_directed_tool_loop": True,
                "paper_system_prompt": self.config.system_prompt_mode == "memgpt_paper",
                "core_memory_blocks": self.config.core_memory_blocks,
                "heartbeat_chaining": True,
                "archival_recall_tools": self._archival_tools_enabled(),
                "agentic_ingestion": self.config.ingestion_mode in AGENTIC_INGESTION_MODES,
                # The paper's queue manager (0.75 warning / token-based eviction)
                # is not reachable from Letta 0.16.8's agent loop and is not
                # triggered by single-question benchmarks.
                "queue_manager_memory_pressure": False,
            }
            note = (
                "MemGPT paper-aligned agent loop. The paper's queue-manager "
                "memory-pressure/eviction component (C5) is out of scope for this "
                "single-question conversation benchmark."
            )
        else:
            components = {
                "self_directed_tool_loop": False,
                "paper_system_prompt": False,
                "core_memory_blocks": False,
                "heartbeat_chaining": False,
                "archival_recall_tools": False,
                "agentic_ingestion": False,
                "queue_manager_memory_pressure": False,
            }
            note = (
                "Letta is used only as an archival memory + embedding-search backend; "
                "QA is organised by this adapter, not by the Letta agent loop. This is "
                "the Memory-in-the-LLM-Era style adaptation, not a MemGPT reproduction."
            )
        return {
            "method_family": self.method_family(),
            "paper_aligned": paper_aligned,
            "paper_components": components,
            "identity_note": note,
        }

    def _base_url(self, url: str) -> str:
        return str(url or "").rstrip("/")

    def _headers(self, config: MemGPTLettaConfig) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if config.letta_token:
            headers["Authorization"] = f"Bearer {config.letta_token}"
        return headers

    def _archival_tools_enabled(self) -> bool:
        return bool({"archival_memory_insert", "archival_memory_search"}.intersection(self.config.additional_tools))

    def _augment_archival_system_prompt(self, system: Any) -> str:
        """Append archival guidance to Letta's actual version-specific system prompt."""
        if not self._archival_tools_enabled():
            return str(system or "")
        if not isinstance(system, str) or not system.strip():
            raise RuntimeError("Letta did not return the default agent system prompt")
        marker = "</memory>"
        if marker not in system:
            raise RuntimeError("Letta memgpt_v2_chat prompt has no </memory> insertion point")
        if "<archival_memory>" in system:
            return system
        return system.replace(marker, f"\n{ARCHIVAL_MEMORY_SYSTEM_PROMPT}\n{marker}", 1)

    def _resolve_system_prompt(self, default_system: Any) -> str | None:
        """Return the system prompt to apply, or ``None`` to keep Letta's default.

        ``memgpt_paper`` replaces the server prompt entirely with a paper-faithful
        one, but only for the agent-loop identity: in the backend modes the agent
        is never messaged, so rewriting its prompt would be wasted work.
        ``letta_default`` keeps historical behaviour: only append archival
        guidance when the opt-in archival tools are enabled.
        """
        if self.config.answer_mode not in MEMGPT_PAPER_MODES:
            if self._archival_tools_enabled():
                return self._augment_archival_system_prompt(default_system)
            return None
        if self.config.system_prompt_mode == "memgpt_paper":
            return self.config.paper_system_prompt or MEMGPT_PAPER_SYSTEM_PROMPT
        if self._archival_tools_enabled():
            return self._augment_archival_system_prompt(default_system)
        return None

    def _core_memory_blocks_payload(self) -> list[dict[str, Any]] | None:
        """Explicit persona/human blocks (Letta creates none when omitted)."""
        if not self.config.core_memory_blocks:
            return None
        limit = self.config.core_memory_block_char_limit
        return [
            {
                "label": "persona",
                "value": self.config.persona_block_value,
                "limit": limit,
            },
            {
                "label": "human",
                "value": self.config.human_block_value,
                "limit": limit,
            },
        ]

    def _safe_name(self, value: Any) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
        return normalized.strip("_") or "sample"

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.client.request(method, path, **kwargs)
        response.raise_for_status()
        if response.content:
            return response.json()
        return None

    def _apply_agent_system_prompt(self, agent_id: str, system_prompt: str | None) -> None:
        """Patch and recompile an agent system prompt for the next turn."""
        if system_prompt is None:
            return
        self._request("PATCH", f"/v1/agents/{agent_id}", json={"system": system_prompt})
        self._request(
            "POST",
            f"/v1/agents/{agent_id}/recompile",
            params={"update_timestamp": "false"},
        )

    def _create_agent(self, sample_id: str) -> tuple[str, str]:
        run_part = self._safe_name(self.config.run_id or "run")
        sample_part = self._safe_name(sample_id)
        agent_name = f"{self.config.agent_name_prefix}_{run_part}_{sample_part}"[:240]
        llm_config = {
            "model": self.config.memory_llm_model,
            "model_endpoint": self._base_url(self.config.memory_llm_base_url),
            "model_endpoint_type": self.config.memory_llm_endpoint_type,
            "context_window": self.config.memory_llm_context_window,
        }
        if self.config.agent_loop_max_tokens is not None:
            # Letta's agent-loop endpoint takes its output budget from the
            # agent LLM config; /agents/{id}/messages only exposes max_steps.
            llm_config["max_tokens"] = self.config.agent_loop_max_tokens

        payload = {
            "name": agent_name,
            "agent_type": self.config.agent_type,
            "include_base_tools": True,
            # Benchmark questions are independent.  Keep only the current
            # question in the in-context buffer; the archival corpus remains
            # shared across questions in this sample.
            "message_buffer_autoclear": True,
            "llm_config": llm_config,
            "embedding_config": {
                "embedding_model": self.config.memory_embedding_model,
                "embedding_endpoint": self._base_url(self.config.memory_embedding_base_url),
                "embedding_endpoint_type": self.config.memory_embedding_endpoint_type,
                "embedding_dim": self.config.memory_embedding_dim,
            },
        }
        if self.config.additional_tools:
            payload["tools"] = list(self.config.additional_tools)
        memory_blocks = self._core_memory_blocks_payload()
        if memory_blocks is not None:
            payload["memory_blocks"] = memory_blocks
        data = self._request("POST", "/v1/agents/", json=payload)
        agent_id = str(data.get("id") if isinstance(data, dict) else "")
        if not agent_id:
            raise RuntimeError(f"Letta did not return an agent id: {data}")

        # Do not send `system` during creation: Letta treats it as a complete
        # replacement for its version-specific default prompt. Read the prompt
        # selected by this Letta server, optionally replace/augment it, and apply
        # the result as a partial agent update.
        default_system = data.get("system") if isinstance(data, dict) else None
        system_prompt = self._resolve_system_prompt(default_system)
        if system_prompt is not None:
            # Updating AgentState.system alone does not replace the first
            # in-context system message in Letta 0.16.x. Recompile it so the
            # prompt sent by /messages (and preview-raw-payload) contains the
            # patched system text.
            self._apply_agent_system_prompt(agent_id, system_prompt)
        self._current_answer_system_prompt = system_prompt or (
            str(default_system) if default_system is not None else None
        )
        return agent_id, agent_name

    def _configure_isolated_qa(self, agent_id: str) -> None:
        """Make the sample agent safe for independent benchmark questions.

        Letta's autoclear only changes what is loaded into the next prompt; it
        does not remove persisted messages from recall storage.  Detaching the
        history and mutation tools closes that second path as well.  The
        archival corpus itself remains attached and searchable.
        """
        attached = self._request(
            "GET",
            f"/v1/agents/{agent_id}/tools",
            params={"limit": 100, "order": "asc"},
        )
        if isinstance(attached, list):
            for tool in attached:
                if not isinstance(tool, dict):
                    continue
                if str(tool.get("name") or "") not in QUERY_ISOLATION_TOOLS:
                    continue
                tool_id = tool.get("id")
                if tool_id:
                    self._request(
                        "PATCH",
                        f"/v1/agents/{agent_id}/tools/detach/{tool_id}",
                    )

        if self._current_answer_system_prompt:
            isolated_prompt = f"{self._current_answer_system_prompt}\n\n{QA_ISOLATION_SYSTEM_NOTE}"
            self._apply_agent_system_prompt(agent_id, isolated_prompt)
            self._current_answer_system_prompt = isolated_prompt

        # Rebuild the in-context system message after detaching tools and reset
        # any messages that might have been created during ingestion.
        self._request(
            "PATCH",
            f"/v1/agents/{agent_id}/reset-messages",
            json={"add_default_initial_messages": False},
        )

    def _prepare_for_answer(self) -> None:
        """Reset the query-local message buffer before an agent answer."""
        if not self._current_agent_id:
            return
        self._request(
            "PATCH",
            f"/v1/agents/{self._current_agent_id}/reset-messages",
            json={"add_default_initial_messages": False},
        )

    def _message_text(self, message: dict[str, Any]) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if text:
                        parts.append(str(text))
            return "\n".join(parts)
        return str(message.get("message") or "")

    def _extract_agent_answer(self, response: dict[str, Any]) -> str:
        messages = response.get("messages") if isinstance(response, dict) else []
        if not isinstance(messages, list):
            return ""

        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if message.get("message_type") == "assistant_message":
                text = self._message_text(message).strip()
                if text:
                    return text

        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if message.get("message_type") != "tool_call_message":
                continue
            tool_call = message.get("tool_call") or {}
            if not isinstance(tool_call, dict) or tool_call.get("name") != "send_message":
                continue
            arguments = tool_call.get("arguments")
            if isinstance(arguments, str):
                try:
                    import json

                    arguments = json.loads(arguments)
                except Exception:
                    return arguments.strip()
            if isinstance(arguments, dict):
                # MemoryData (utils/agent.py:2822-2825) accepts all three keys;
                # Letta versions differ on which one send_message populates.
                for key in ("message", "content", "assistant_message"):
                    value = arguments.get(key)
                    if value:
                        return str(value).strip()
        return ""

    def _truncate(self, value: Any, max_chars: int | None = None) -> str:
        text = str(value or "")
        limit = max_chars if max_chars is not None else self.config.tool_return_max_chars
        if limit <= 0 or len(text) <= limit:
            return text
        return text[:limit] + f"... [truncated {len(text) - limit} chars]"

    def _compact_tool_call(self, message: dict[str, Any]) -> dict[str, Any]:
        tool_call = message.get("tool_call") if isinstance(message.get("tool_call"), dict) else {}
        return {
            "message_type": message.get("message_type"),
            "date": message.get("date"),
            "step_id": message.get("step_id"),
            "tool_call_id": tool_call.get("tool_call_id"),
            "name": tool_call.get("name"),
            "arguments": self._truncate(tool_call.get("arguments"), self.config.tool_return_max_chars),
        }

    def _compact_tool_return(self, message: dict[str, Any]) -> dict[str, Any]:
        return {
            "message_type": message.get("message_type"),
            "date": message.get("date"),
            "step_id": message.get("step_id"),
            "tool_call_id": message.get("tool_call_id"),
            "status": message.get("status"),
            "tool_return": self._truncate(message.get("tool_return"), self.config.tool_return_max_chars),
        }

    def _session_turns(self, sample: Sample) -> dict[str | None, list[dict[str, Any]]]:
        turns_by_session: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for turn in sample.conversation_turns:
            content = str(turn.get("content") or "").strip()
            speaker = str(turn.get("speaker") or "").strip()
            if not content or not speaker:
                continue
            turns_by_session[turn.get("session_id")].append(turn)
        return turns_by_session

    @staticmethod
    def _format_turn_line(turn: dict[str, Any]) -> str:
        speaker = str(turn.get("speaker") or "Unknown")
        content = str(turn.get("content") or "").strip()
        return f"{speaker}: {content}"

    # Keep the delimiter with the sentence. ASCII terminators need following
    # whitespace (so "U.S.A" does not split); CJK terminators do not.
    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")

    @classmethod
    def _split_sentences(cls, text: str) -> list[str]:
        return [part for part in (p.strip() for p in cls._SENTENCE_SPLIT_RE.split(text.strip())) if part]

    def _split_oversized_line(self, line: str, budget: int) -> list[str]:
        """Split one turn line so every piece fits ``budget`` approx tokens.

        Sentence-greedy, matching the intent of the LlamaIndex ``SentenceSplitter``
        that MemGPT/Letta used for archival inserts. A single sentence larger than
        the budget is hard-split by bytes as a last resort, so an oversized turn is
        never passed through whole (and then silently truncated at 8192).
        """
        if budget <= 0 or self._approx_token_count(line) <= budget:
            return [line]
        sentences = self._split_sentences(line) or [line]
        pieces: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if current and self._approx_token_count(candidate) > budget:
                pieces.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            pieces.append(current)

        max_bytes = budget * 4
        result: list[str] = []
        for piece in pieces:
            if self._approx_token_count(piece) <= budget:
                result.append(piece)
                continue
            encoded = piece.encode("utf-8")
            result.extend(
                encoded[offset : offset + max_bytes].decode("utf-8", errors="ignore")
                for offset in range(0, len(encoded), max_bytes)
            )
        return result or [line]

    def _memory_chunks(self, sample: Sample) -> list[MemoryChunk]:
        """Return the archival insertion units for one sample.

        ``session`` granularity = one unit per session (historical behaviour;
        long sessions are silently truncated at ``max_archival_tokens``).
        ``chunk`` granularity = chunks of at most ``ingestion_chunk_tokens``
        approx tokens, packed on turn boundaries and sentence-split inside an
        oversized turn, each carrying turn-level source ids so recall is
        measurable below session level and no session has to be truncated whole.
        """
        chunks: list[MemoryChunk] = []
        chunk_mode = self.config.ingestion_granularity == "chunk"
        for session_id, turns in self._session_turns(sample).items():
            session_key = str(session_id) if session_id is not None else None
            timestamp = None
            formatted: list[tuple[str, str]] = []
            for turn in turns:
                timestamp = timestamp or turn.get("timestamp")
                turn_id = str(turn.get("turn_id") or "")
                line = self._format_turn_line(turn)
                if chunk_mode:
                    formatted.extend(
                        (turn_id, piece) for piece in self._split_oversized_line(line, self.config.ingestion_chunk_tokens)
                    )
                else:
                    formatted.append((turn_id, line))
            if not formatted:
                continue
            header = f"--- Session Date: {timestamp or 'unknown time'} ---"
            if not chunk_mode:
                chunks.append(
                    MemoryChunk(
                        session_id=session_id,
                        timestamp=timestamp,
                        text="\n".join([header, *(line for _, line in formatted)]),
                        turn_ids=[turn_id for turn_id, _ in formatted if turn_id],
                    )
                )
                continue

            parts: list[tuple[list[str], list[str]]] = []
            current_ids: list[str] = []
            current_lines: list[str] = []
            for turn_id, line in formatted:
                candidate_tokens = self._approx_token_count("\n".join([header, *current_lines, line]))
                if current_lines and candidate_tokens > self.config.ingestion_chunk_tokens:
                    parts.append((current_ids, current_lines))
                    current_ids, current_lines = [], []
                current_ids.append(turn_id)
                current_lines.append(line)
            if current_lines:
                parts.append((current_ids, current_lines))
            total = len(parts)
            for index, (ids, lines) in enumerate(parts, start=1):
                chunk_tag = f"chunk:{session_key}:{index}" if session_key is not None else f"chunk:{index}"
                chunks.append(
                    MemoryChunk(
                        session_id=session_id,
                        timestamp=timestamp,
                        text="\n".join([f"{header} (chunk {index}/{total})", *lines]),
                        # A sentence-split turn can contribute several lines to one
                        # chunk; dedupe so source_ids stay turn-level.
                        turn_ids=list(dict.fromkeys(turn_id for turn_id in ids if turn_id)),
                        tag=chunk_tag,
                    )
                )
        return chunks

    def _source_ids_for_tags(self, tags: Any) -> list[str]:
        """Map a passage's tags back to source turn ids (chunk-level first)."""
        for tag in tags or []:
            tag_str = str(tag)
            if tag_str in self._chunk_source_map:
                return list(self._chunk_source_map[tag_str])
        for tag in tags or []:
            tag_str = str(tag)
            if tag_str in self._session_turn_ids_map:
                return list(self._session_turn_ids_map[tag_str])
        return []

    def _validate_ingestion_config(self) -> None:
        mode = self.config.ingestion_mode
        if mode != "archival_prefill" and mode not in AGENTIC_INGESTION_MODES:
            raise ValueError(
                f"Unsupported Letta ingestion_mode={mode!r}; expected archival_prefill or agentic_ingest"
            )
        if mode in AGENTIC_INGESTION_MODES:
            if self.config.answer_mode not in MEMGPT_PAPER_MODES:
                raise ValueError("agentic_ingest requires answer_mode='agent_loop'")
            if "archival_memory_insert" not in self.config.additional_tools:
                raise ValueError(
                    "agentic_ingest requires additional_tools to include 'archival_memory_insert'"
                )
        if self.config.ingestion_max_steps is not None and self.config.ingestion_max_steps <= 0:
            raise ValueError("ingestion_max_steps must be positive when set")

    def _agentic_ingest_unit(
        self,
        agent_id: str,
        chunk: MemoryChunk,
        index: int,
        total: int,
    ) -> dict[str, Any]:
        """Let the Agent process one chronological memory unit.

        The adapter deliberately does not insert this unit into archival
        directly. The Letta message endpoint persists the incoming event and
        the model may call core/archival memory tools before acknowledging it.
        """
        session_label = str(chunk.session_id) if chunk.session_id is not None else "unknown"
        incoming = (
            "Incoming historical memory unit "
            f"{index}/{total} (session={session_label}, timestamp={chunk.timestamp or 'unknown'}).\n"
            "Process this unit for memory construction. Do not answer its content.\n\n"
            f"{chunk.text}"
        )
        response = self._request(
            "POST",
            f"/v1/agents/{agent_id}/messages",
            json={
                "messages": [{"role": "user", "content": incoming}],
                "max_steps": self.config.ingestion_max_steps or self.config.max_steps,
                "streaming": False,
                "use_assistant_message": True,
            },
        )
        if not isinstance(response, dict):
            response = {}
        messages = response.get("messages") if isinstance(response.get("messages"), list) else []
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        tool_names = []
        for message in messages:
            if not isinstance(message, dict) or message.get("message_type") != "tool_call_message":
                continue
            tool_call = message.get("tool_call") if isinstance(message.get("tool_call"), dict) else {}
            name = tool_call.get("name")
            if name:
                tool_names.append(str(name))
        return {
            "prepare_llm_call_count": 1,
            "prepare_llm_prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "prepare_llm_completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "prepare_llm_total_tokens": int(usage.get("total_tokens", 0) or 0),
            "agentic_ingestion_step_count": int(usage.get("step_count", 0) or 0),
            "agentic_ingestion_tool_call_count": len(tool_names),
            "agentic_ingestion_tool_names": tool_names,
        }

    def _run_agentic_ingestion(self, agent_id: str, chunks: list[MemoryChunk]) -> dict[str, Any]:
        """Process all prepared units through one sample-local Letta Agent."""
        t0 = time.perf_counter()
        stats: dict[str, Any] = {
            "prepare_llm_call_count": 0,
            "prepare_llm_prompt_tokens": 0,
            "prepare_llm_completion_tokens": 0,
            "prepare_llm_total_tokens": 0,
            "agentic_ingestion_message_count": 0,
            "agentic_ingestion_step_count": 0,
            "agentic_ingestion_tool_call_count": 0,
            "agentic_ingestion_tool_names": [],
            "agentic_ingestion_latency_ms": 0.0,
        }
        answer_system_prompt = self._current_answer_system_prompt
        try:
            # The normal paper prompt describes an already-preloaded archival
            # benchmark. Temporarily replace it so ingestion is treated as an
            # incoming event and the Agent is asked to update memory.
            if answer_system_prompt is not None:
                self._apply_agent_system_prompt(agent_id, MEMGPT_INGESTION_SYSTEM_PROMPT)
            for index, chunk in enumerate(chunks, start=1):
                unit_stats = self._agentic_ingest_unit(agent_id, chunk, index, len(chunks))
                for key in (
                    "prepare_llm_call_count",
                    "prepare_llm_prompt_tokens",
                    "prepare_llm_completion_tokens",
                    "prepare_llm_total_tokens",
                    "agentic_ingestion_step_count",
                    "agentic_ingestion_tool_call_count",
                ):
                    stats[key] += unit_stats[key]
                stats["agentic_ingestion_message_count"] += 1
                stats["agentic_ingestion_tool_names"].extend(unit_stats["agentic_ingestion_tool_names"])
        finally:
            if answer_system_prompt is not None:
                # Core-memory tool calls update Letta's compiled prompt. This
                # restores the QA instructions while retaining the new block.
                self._apply_agent_system_prompt(agent_id, answer_system_prompt)
            stats["agentic_ingestion_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return stats

    @staticmethod
    def _approx_token_count(text: str) -> int:
        """Match Letta's ApproxTokenCounter: ceil(utf8_bytes / 4)."""
        return (len(text.encode("utf-8")) + 3) // 4

    def prepare_sample(self, sample: Sample) -> None:
        sample_id = sample.sample_id or sample.qid
        t0 = time.perf_counter()
        self._validate_ingestion_config()
        agent_id, agent_name = self._create_agent(sample_id)

        # Set these immediately after creation so the benchmark runner can
        # clean up an agent even if an ingestion request fails midway through.
        self._current_sample_id = sample_id
        self._current_agent_id = agent_id
        self._current_agent_name = agent_name

        self._session_turn_ids_map = {}
        self._chunk_source_map = {}
        self._current_recall_memories = []

        insert_count = 0
        chunk_count = 0
        truncation_warnings = []
        insert_t0 = time.perf_counter()
        chunks = self._memory_chunks(sample)
        if self.config.ingestion_mode in AGENTIC_INGESTION_MODES:
            # Agentic ingestion has no adapter-side archival insert. The
            # incoming unit is persisted by /messages and the Agent chooses
            # whether/how to write long-term memory.
            agentic_stats = self._run_agentic_ingestion(agent_id, chunks)
            chunk_count = sum(1 for chunk in chunks if chunk.tag)
        else:
            agentic_stats = {
                "prepare_llm_call_count": 0,
                "prepare_llm_prompt_tokens": 0,
                "prepare_llm_completion_tokens": 0,
                "prepare_llm_total_tokens": 0,
                "agentic_ingestion_message_count": 0,
                "agentic_ingestion_step_count": 0,
                "agentic_ingestion_tool_call_count": 0,
                "agentic_ingestion_tool_names": [],
                "agentic_ingestion_latency_ms": 0.0,
            }
            for chunk in chunks:
                tags = [self.config.method_name, str(sample_id)]
                if self.config.run_id:
                    tags.append(str(self.config.run_id))
                if chunk.session_id is not None:
                    session_key = str(chunk.session_id)
                    tags.append(session_key)
                    session_ids = self._session_turn_ids_map.setdefault(session_key, [])
                    for turn_id in chunk.turn_ids:
                        if turn_id and turn_id not in session_ids:
                            session_ids.append(turn_id)
                if chunk.tag:
                    tags.append(chunk.tag)
                    self._chunk_source_map[chunk.tag] = list(chunk.turn_ids)
                    chunk_count += 1
                memory_text = chunk.text
                # Letta archival_memory_token_limit = 8192 (letta/settings.py:463)
                # Uses ApproxTokenCounter: ceil(utf8_bytes / 4) (letta/services/context_window_calculator/token_counter.py:87)
                # Letta rejects with 400 if exceeded; we pre-truncate to avoid round-trip
                max_tokens = self.config.max_archival_tokens
                actual_tokens = self._approx_token_count(memory_text)
                if actual_tokens > max_tokens:
                    truncation_warnings.append(
                        f"{chunk.tag or chunk.session_id}: {actual_tokens} tokens > {max_tokens} limit, truncating"
                    )
                    target_bytes = max_tokens * 4
                    encoded = memory_text.encode("utf-8")
                    if len(encoded) > target_bytes:
                        truncated = encoded[:target_bytes]
                        memory_text = truncated.decode("utf-8", errors="ignore")
                payload: dict[str, Any] = {"text": memory_text, "tags": tags}
                self._request("POST", f"/v1/agents/{agent_id}/archival-memory", json=payload)
                insert_count += 1

        if self.config.archival_insert_sleep_s > 0:
            time.sleep(self.config.archival_insert_sleep_s)

        if self.config.answer_mode in MEMGPT_PAPER_MODES:
            self._configure_isolated_qa(agent_id)

        insert_ms = (
            (time.perf_counter() - insert_t0) * 1000.0
            if self.config.ingestion_mode == "archival_prefill"
            else 0.0
        )
        prepare_ms = (time.perf_counter() - t0) * 1000.0

        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "archival_insert_call_count": insert_count,
            "archival_insert_latency_ms": insert_ms,
            "prepare_token_usage_available": bool(agentic_stats["prepare_llm_call_count"]),
            "prepare_token_usage_source": (
                "letta_agent_loop" if agentic_stats["prepare_llm_call_count"] else "not_applicable"
            ),
            "archival_truncation_warnings": truncation_warnings,
            "ingestion_granularity": self.config.ingestion_granularity,
            "ingestion_chunk_tokens": self.config.ingestion_chunk_tokens,
            "ingestion_chunk_count": chunk_count,
            "ingestion_mode": self.config.ingestion_mode,
            **agentic_stats,
        }

    def cleanup_sample(self, sample: Sample) -> None:
        if not self.config.delete_agent_on_finish or not self._current_agent_id:
            return
        self._request("DELETE", f"/v1/agents/{self._current_agent_id}")
        self._current_agent_id = None
        self._current_agent_name = None
        self._current_recall_memories = []
        self._session_turn_ids_map = {}
        self._chunk_source_map = {}
        self._current_answer_system_prompt = None

    def _search_passages(self, question: str) -> tuple[list[dict[str, Any]], float]:
        if not self._current_agent_id:
            raise RuntimeError("Letta agent is not prepared. Call prepare_sample first.")
        t0 = time.perf_counter()
        data = self._request(
            "POST",
            "/v1/passages/search",
            json={
                "query": question,
                "agent_id": self._current_agent_id,
                "limit": self.config.top_k,
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)], latency_ms
        return [], latency_ms

    def _result_to_doc(self, result: dict[str, Any]) -> Document:
        passage = result.get("passage") if isinstance(result.get("passage"), dict) else {}
        metadata = dict(passage.get("metadata") or {})
        tags = passage.get("tags") or []
        source_ids = self._source_ids_for_tags(tags)
        metadata.update(
            {
                "source": "letta",
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "created_at": passage.get("created_at"),
                "tags": tags,
                "search_metadata": result.get("metadata") or {},
                "source_ids": source_ids,
            }
        )
        score = result.get("score")
        return Document(
            doc_id=str(passage.get("id") or "letta-passage"),
            text=str(passage.get("text") or ""),
            title="archival_memory",
            score=float(score) if score is not None else None,
            metadata=metadata,
        )

    def _results_to_docs(self, results: list[dict[str, Any]]) -> list[Document]:
        """Convert passage-search results to Documents, applying the score mode.

        Letta's SQL/pgvector passage search hardcodes ``score=0.0`` for every
        result (``agent_manager.py:2527,2530``), which makes trace scores
        useless. ``retrieval_score_mode="rank"`` replaces them with an explicit
        rank score (n for the top hit, 1 for the last) so the ordering is at
        least analysable; ``"letta"`` preserves the historical raw value.
        """
        docs = [self._result_to_doc(result) for result in results]
        if self.config.retrieval_score_mode == "rank":
            total = len(docs)
            for index, doc in enumerate(docs):
                doc.score = float(total - index)
        return docs

    @staticmethod
    def _format_memory_block(doc: Document, index: int, text: str | None = None) -> str:
        body = doc.text if text is None else text
        timestamp = doc.metadata.get("created_at") or "unknown time"
        score = f", score={doc.score:.4f}" if doc.score is not None else ""
        return f"[{index}] ({timestamp}{score})\n{body}"

    def _format_memory_blocks(self, blocks: list[tuple[int, Document, str]]) -> str:
        lines = [self._format_memory_block(doc, index, text) for index, doc, text in blocks]
        return "\n\n".join(lines) if lines else "No specific memory found."

    @staticmethod
    def _format_workflow_memory_blocks(blocks: list[tuple[int, Document, str]]) -> str:
        texts = [text for _, _, text in blocks if text]
        return "\n\n".join(texts) if texts else "No specific memory found."

    def _answer_tokenizer_or_raise(self) -> Any:
        if self._answer_tokenizer is not None:
            return self._answer_tokenizer
        model_name = getattr(self.answer_llm, "model", None)
        if not isinstance(model_name, str) or not model_name.strip():
            raise RuntimeError(
                "answer_request_input_budget_tokens requires an answer LLM with a local `model` path "
                "so Letta can load the exact answer tokenizer."
            )
        from transformers import AutoTokenizer

        self._answer_tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        return self._answer_tokenizer

    def _answer_request_token_count(self, prompt: str) -> int:
        tokenizer = self._answer_tokenizer_or_raise()
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        # Newer Transformers may return BatchEncoding({"input_ids": [[...]]})
        # instead of a flat token-id list. Count actual IDs, never mapping keys.
        if hasattr(input_ids, "keys") and "input_ids" in input_ids:
            input_ids = input_ids["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return len(input_ids)

    def _plain_token_count(self, text: str) -> int:
        tokenizer = self._answer_tokenizer_or_raise()
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _truncate_doc_to_request_budget(
        self,
        *,
        blocks: list[tuple[int, Document, str]],
        rank: int,
        doc: Document,
        question: str,
        budget: int,
        format_blocks: Callable[[list[tuple[int, Document, str]]], str],
    ) -> tuple[str, int] | None:
        """Return the largest prefix of ``doc`` that fits the full chat request."""
        tokenizer = self._answer_tokenizer_or_raise()
        doc_token_ids = tokenizer.encode(doc.text, add_special_tokens=False)
        if not doc_token_ids:
            return None

        low, high = 1, len(doc_token_ids)
        best: tuple[str, int] | None = None
        while low <= high:
            middle = (low + high) // 2
            prefix = tokenizer.decode(doc_token_ids[:middle], skip_special_tokens=False)
            # The truncation itself is recorded in the trace audit.  Do not add a
            # marker to the model-facing context: it consumes budget and is not
            # evidence from the retrieved conversation.
            candidate_blocks = [*blocks, (rank, doc, prefix)]
            candidate_prompt = self.config.prompt_template.format(
                memories=format_blocks(candidate_blocks),
                question=question,
            )
            if self._answer_request_token_count(candidate_prompt) <= budget:
                best = (prefix, middle)
                low = middle + 1
            else:
                high = middle - 1
        return best

    def _build_answer_memory_context(
        self,
        docs: list[Document],
        question: str,
        *,
        format_blocks: Callable[[list[tuple[int, Document, str]]], str],
    ) -> tuple[str, dict[str, Any]]:
        """Build an auditable, optionally budgeted memory block for an answer prompt."""
        full_blocks = [(rank, doc, doc.text) for rank, doc in enumerate(docs, start=1)]
        full_context = format_blocks(full_blocks)
        budget = self.config.answer_request_input_budget_tokens
        if budget is None:
            return full_context, {}
        if budget <= 0:
            raise ValueError("answer_request_input_budget_tokens must be positive or null")

        full_prompt = self.config.prompt_template.format(memories=full_context, question=question)
        before_request_tokens = self._answer_request_token_count(full_prompt)
        before_context_tokens = self._plain_token_count(full_context)

        selected_blocks: list[tuple[int, Document, str]] = []
        partial: dict[str, Any] | None = None
        dropped_ranks: list[int] = []
        for rank, doc, text in full_blocks:
            candidate_blocks = [*selected_blocks, (rank, doc, text)]
            candidate_context = format_blocks(candidate_blocks)
            candidate_prompt = self.config.prompt_template.format(memories=candidate_context, question=question)
            if self._answer_request_token_count(candidate_prompt) <= budget:
                selected_blocks = candidate_blocks
                continue

            truncated = self._truncate_doc_to_request_budget(
                blocks=selected_blocks,
                rank=rank,
                doc=doc,
                question=question,
                budget=budget,
                format_blocks=format_blocks,
            )
            if truncated is not None:
                partial_text, used_tokens = truncated
                selected_blocks.append((rank, doc, partial_text))
                partial = {
                    "rank": rank,
                    "doc_id": doc.doc_id,
                    "original_tokens": self._plain_token_count(doc.text),
                    "used_tokens": used_tokens,
                }
            dropped_ranks = list(range(rank + 1 if truncated is not None else rank, len(full_blocks) + 1))
            break

        sent_context = format_blocks(selected_blocks)
        sent_prompt = self.config.prompt_template.format(memories=sent_context, question=question)
        sent_request_tokens = self._answer_request_token_count(sent_prompt)
        if sent_request_tokens > budget:
            raise RuntimeError(
                f"Letta answer request remains over budget: {sent_request_tokens} > {budget} tokens"
            )
        return sent_context, {
            "answer_request_input_budget_tokens": budget,
            "answer_request_input_tokens_before_budget": before_request_tokens,
            "answer_request_input_tokens_sent": sent_request_tokens,
            "answer_context_tokens_before_budget": before_context_tokens,
            "answer_context_tokens_sent": self._plain_token_count(sent_context),
            "answer_context_doc_ranks_sent": [rank for rank, _, _ in selected_blocks],
            "answer_context_doc_ids_sent": [doc.doc_id for _, doc, _ in selected_blocks],
            "answer_context_partially_used_doc": partial,
            "answer_context_dropped_doc_ranks": dropped_ranks,
            "answer_context_truncation_applied": bool(partial or dropped_ranks),
        }

    @staticmethod
    def _first_sentence(text: str) -> str:
        """Match Memory-in's concise-answer post-processing."""
        normalized = re.sub(r"^(Answer|A):\s*", "", str(text or "").strip(), flags=re.IGNORECASE)
        return re.split(r"[。.!?\n]", normalized, maxsplit=1)[0].strip()

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.config.answer_mode == "agent_loop":
            return self._answer_with_agent_loop(query)
        if self.config.answer_mode == "workflow":
            return self._answer_with_workflow(query)
        if self.config.answer_mode != "retrieval_prompt":
            raise ValueError(f"Unsupported Letta answer_mode: {self.config.answer_mode}")
        return self._answer_with_retrieval_prompt(query)

    def _agent_archival_queries(self, messages: list[Any]) -> list[str]:
        """Extract the queries the agent actually sent to archival_memory_search."""
        queries: list[str] = []
        for message in messages:
            if not isinstance(message, dict) or message.get("message_type") != "tool_call_message":
                continue
            tool_call = message.get("tool_call") if isinstance(message.get("tool_call"), dict) else {}
            if tool_call.get("name") != "archival_memory_search":
                continue
            arguments = tool_call.get("arguments")
            if isinstance(arguments, str):
                try:
                    import json

                    arguments = json.loads(arguments)
                except Exception:
                    continue
            if not isinstance(arguments, dict):
                continue
            query = arguments.get("query") or arguments.get("content")
            if query and str(query).strip() and str(query) not in queries:
                queries.append(str(query))
        return queries

    def _reconstruct_agent_retrieval(
        self, messages: list[Any]
    ) -> tuple[list[Document], list[str], float, str | None]:
        """Replay archival tool-call queries to recover passage provenance.

        The agent-loop response exposes no passage ids, so ``retrieved_docs``
        would otherwise stay empty and agent-loop recall would be unmeasurable.
        This replays each ``archival_memory_search`` query against
        ``/v1/passages/search`` and maps the returned passages back to source
        turn ids. It is an approximation (the real tool call may have used tags
        or date filters); traces record that explicitly.
        """
        queries = self._agent_archival_queries(messages)
        if not queries:
            return [], [], 0.0, None
        docs: list[Document] = []
        seen: set[str] = set()
        latency_ms = 0.0
        for query in queries:
            try:
                results, search_ms = self._search_passages(query)
            except Exception as exc:  # reconstruction must never fail the answer
                return docs, queries, latency_ms, f"{type(exc).__name__}: {exc}"
            latency_ms += search_ms
            for doc in self._results_to_docs(results):
                if doc.doc_id in seen:
                    continue
                seen.add(doc.doc_id)
                docs.append(doc)
        return docs, queries, latency_ms, None

    def _answer_with_agent_loop(self, query: Query) -> tuple[Answer, Trace]:
        if not self._current_agent_id:
            raise RuntimeError("Letta agent is not prepared. Call prepare_sample first.")

        self._prepare_for_answer()

        user_content = query.question
        if self.config.agent_loop_user_prefix:
            user_content = f"{self.config.agent_loop_user_prefix.rstrip()}\n\n{query.question}"

        t0 = time.perf_counter()
        payload = {
            "messages": [{"role": "user", "content": user_content}],
            "max_steps": self.config.max_steps,
            "streaming": False,
            "use_assistant_message": True,
        }
        response = self._request("POST", f"/v1/agents/{self._current_agent_id}/messages", json=payload)
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(response, dict):
            response = {}

        messages = response.get("messages") if isinstance(response.get("messages"), list) else []
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        text = self._extract_agent_answer(response)
        tool_calls = [
            self._compact_tool_call(message)
            for message in messages
            if isinstance(message, dict) and message.get("message_type") == "tool_call_message"
        ]
        tool_returns = [
            self._compact_tool_return(message)
            for message in messages
            if isinstance(message, dict) and message.get("message_type") == "tool_return_message"
        ]
        reasoning_steps = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("message_type") == "reasoning_message":
                reasoning_steps.append(self._truncate(message.get("reasoning"), self.config.tool_return_max_chars))

        retrieved_docs: list[Document] = []
        reconstruction: dict[str, Any] = {"agent_loop_retrieval_reconstructed": False}
        if self.config.agent_loop_reconstruct_retrieval:
            docs, queries, reconstruction_ms, reconstruction_error = self._reconstruct_agent_retrieval(messages)
            retrieved_docs = docs
            reconstruction = {
                "agent_loop_retrieval_reconstructed": True,
                "agent_loop_retrieval_method": "replay_archival_tool_queries_via_passages_search",
                "agent_loop_retrieval_queries": queries,
                "agent_loop_retrieval_latency_ms": reconstruction_ms,
                "agent_loop_retrieval_error": reconstruction_error,
            }

        trace = Trace(
            retrieved_docs=retrieved_docs,
            reasoning_steps=reasoning_steps,
            tool_calls=tool_calls,
            prompt=user_content,
            raw_completion=text,
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
                "step_count": int(usage.get("step_count", 0) or 0),
            },
            latency_ms=total_ms,
            extra={
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "agent_type": self.config.agent_type,
                "answer_mode": self.config.answer_mode,
                "qa_message_buffer_isolated": True,
                "max_steps": self.config.max_steps,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                "stop_reason": response.get("stop_reason"),
                "message_types": [message.get("message_type") for message in messages if isinstance(message, dict)],
                "agent_loop_message_count": len(messages),
                "agent_loop_user_prefix_applied": bool(self.config.agent_loop_user_prefix),
                "system_prompt_mode": self.config.system_prompt_mode,
                "core_memory_blocks": self.config.core_memory_blocks,
                "retrieval_score_mode": self.config.retrieval_score_mode,
                "tool_returns": tool_returns,
                "usage": usage,
                **reconstruction,
                **self._last_prepare_stats,
                **self._identity_trace_fields(),
            },
        )
        return Answer(text=text.strip()), trace

    def _answer_with_retrieval_prompt(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        results, search_ms = self._search_passages(query.question)
        retrieved_docs = self._results_to_docs(results)
        memory_context, context_audit = self._build_answer_memory_context(
            retrieved_docs,
            query.question,
            format_blocks=self._format_memory_blocks,
        )
        prompt = self.config.prompt_template.format(
            memories=memory_context,
            question=query.question,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=retrieved_docs,
            reasoning_steps=[f"Searched Letta archival passages for agent {self._current_agent_id}"],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                "archival_search_latency_ms": search_ms,
                "n_archival_memories": len(retrieved_docs),
                "answer_llm_latency_ms": llm_ms,
                "retrieval_score_mode": self.config.retrieval_score_mode,
                **self._last_prepare_stats,
                **context_audit,
                **self._identity_trace_fields(),
            },
        )
        return Answer(text=response.text.strip()), trace

    def _call_llm(self, prompt: str, max_tokens: int = 128) -> tuple[str, dict[str, int], float]:
        t0 = time.perf_counter()
        response = self.answer_llm.complete(prompt, max_tokens=max_tokens, temperature=self.config.temperature)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return response.text.strip(), {"prompt": response.prompt_tokens, "completion": response.completion_tokens}, latency_ms

    def _workflow_decision(self, question: str) -> tuple[str, dict[str, int], float]:
        prompt = WORKFLOW_DECISION_PROMPT.format(question=question)
        text, tokens, latency = self._call_llm(prompt, max_tokens=16)
        if "search_archival" in text.lower():
            return "search_archival", tokens, latency
        if "search_recall" in text.lower():
            return "search_recall", tokens, latency
        return "direct", tokens, latency

    def _workflow_search_recall(self, question: str) -> tuple[list[Document], float]:
        t0 = time.perf_counter()
        if not self._current_recall_memories:
            return [], (time.perf_counter() - t0) * 1000.0
        keywords = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 2]
        matched: list[str] = []
        for memory in self._current_recall_memories:
            lowered = memory.lower()
            if any(kw in lowered for kw in keywords):
                matched.append(memory)
                if len(matched) >= self.config.top_k:
                    break
        latency_ms = (time.perf_counter() - t0) * 1000.0
        docs = [
            Document(
                doc_id=f"recall-{i}",
                text=text,
                title="recall_memory",
                score=None,
                metadata={"source": "letta_recall"},
            )
            for i, text in enumerate(matched)
        ]
        return docs, latency_ms

    def _is_bad_answer(self, answer: str) -> bool:
        if not answer:
            return True
        lowered = answer.lower()
        bad = ["i don't know", "not sure", "unknown", "no information", "none"]
        return any(b in lowered for b in bad)

    def _workflow_curator(self, question: str, answer: str) -> tuple[str, dict[str, int], float]:
        if not self.config.workflow_curator_enabled:
            return "", {}, 0.0
        prompt = WORKFLOW_CURATOR_PROMPT.format(question=question, answer=answer)
        text, tokens, latency = self._call_llm(prompt, max_tokens=64)
        if text and "none" not in text.lower() and len(text) < 200:
            self._current_recall_memories.append(text)
        return text, tokens, latency

    def _answer_with_workflow(self, query: Query) -> tuple[Answer, Trace]:
        t_start = time.perf_counter()
        accumulated_tokens: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

        def add_tokens(tok: dict[str, int]) -> None:
            accumulated_tokens["prompt_tokens"] += tok.get("prompt", 0)
            accumulated_tokens["completion_tokens"] += tok.get("completion", 0)

        # 1. Decision
        decision, decision_tokens, decision_latency = self._workflow_decision(query.question)
        add_tokens(decision_tokens)

        # 2. Search
        retrieved_docs: list[Document] = []
        search_source = decision
        search_latency = 0.0
        if decision == "search_archival":
            results, search_latency = self._search_passages(query.question)
            retrieved_docs = self._results_to_docs(results)
        elif decision == "search_recall" and self.config.workflow_recall_enabled:
            retrieved_docs, search_latency = self._workflow_search_recall(query.question)
        elif decision == "search_recall":
            search_source = "recall_disabled"

        # 3. Answer — uses the same memory budget for archival and recall.
        answer_memory_context, answer_context_audit = self._build_answer_memory_context(
            retrieved_docs,
            query.question,
            format_blocks=self._format_workflow_memory_blocks,
        )
        answer_prompt = self.config.prompt_template.format(
            memories=answer_memory_context,
            question=query.question,
        )
        answer_text, answer_tokens, answer_latency = self._call_llm(answer_prompt, max_tokens=self.config.answer_max_tokens)
        add_tokens(answer_tokens)

        # 4. Fallback
        fallback_triggered = False
        fallback_latency = 0.0
        bad_answer = self._is_bad_answer(answer_text)
        if bad_answer and self.config.workflow_fallback_enabled and decision != "search_archival":
            fallback_triggered = True
            results, fl = self._search_passages(query.question)
            retrieved_docs = self._results_to_docs(results)
            search_latency += fl
            fallback_memory_context, fallback_context_audit = self._build_answer_memory_context(
                retrieved_docs,
                query.question,
                format_blocks=self._format_workflow_memory_blocks,
            )
            fallback_prompt = self.config.prompt_template.format(
                memories=fallback_memory_context,
                question=query.question,
            )
            answer_text, ftok, al = self._call_llm(fallback_prompt, max_tokens=self.config.answer_max_tokens)
            add_tokens(ftok)
            fallback_latency = fl + al
            # Trace must describe the final answer request, not the discarded
            # first attempt.
            answer_prompt = fallback_prompt
            answer_context_audit = {
                **fallback_context_audit,
                "initial_answer_context": answer_context_audit,
            }

        # 5. Curator
        curator_text, curator_tokens, curator_latency = self._workflow_curator(query.question, answer_text)
        add_tokens(curator_tokens)
        output_text = self._first_sentence(answer_text)

        total_latency = (time.perf_counter() - t_start) * 1000.0
        total_tok = accumulated_tokens["prompt_tokens"] + accumulated_tokens["completion_tokens"]

        trace = Trace(
            retrieved_docs=retrieved_docs,
            reasoning_steps=[
                f"decision: {decision}",
                f"search: {search_source} ({len(retrieved_docs)} results)",
                f"fallback: {fallback_triggered}",
                f"curator: {curator_text[:60] if curator_text else 'none'}",
            ],
            tool_calls=[],
            prompt=answer_prompt,
            raw_completion=answer_text,
            token_usage={
                "prompt_tokens": accumulated_tokens["prompt_tokens"],
                "completion_tokens": accumulated_tokens["completion_tokens"],
                "total_tokens": total_tok,
            },
            latency_ms=total_latency,
            extra={
                "answer_mode": "workflow",
                "decision": decision,
                "fallback_triggered": fallback_triggered,
                "bad_answer_detected": bad_answer,
                "curator_output": curator_text,
                "decision_latency_ms": decision_latency,
                "answer_llm_latency_ms": answer_latency,
                "search_latency_ms": search_latency,
                "fallback_latency_ms": fallback_latency,
                "curator_latency_ms": curator_latency,
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                "retrieval_score_mode": self.config.retrieval_score_mode,
                **self._last_prepare_stats,
                **answer_context_audit,
                **self._identity_trace_fields(),
            },
        )
        return Answer(text=output_text), trace
