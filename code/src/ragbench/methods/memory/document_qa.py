"""Shared document-QA conventions for memory-method variants.

These helpers deliberately preserve the source documents as documents.  They
must not be used by the conversation-oriented adapters: document QA has no
speaker, user preference, or event-time semantics to fabricate.
"""

from __future__ import annotations

from dataclasses import replace
from ...core.types import Document, Sample


_DEFAULT_ANSWER_STAGE = "external"
_SUPPORTED_ANSWER_STAGES = {
    "external",
    "integrated",
    "agent_loop",
}


DOCUMENT_QA_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "context to answer. If the answer is a named entity, date, number, or short "
    "phrase, reply with that span only (no extra words, no full sentences). "
    "If the context is insufficient, answer with your best guess based on the context."
)


DOCUMENT_QA_ANSWER_PROMPT = """Context:
{context}

Question: {question}
Answer:"""


# MSRS-Story gold answers are long-form summaries rather than short entity
# spans.  Keep this profile in code so the wording is shared by every memory
# adapter, while the dataset YAML controls when it is enabled and how many
# tokens may be generated.
MSRS_STORY_ANSWER_SYSTEM_PROMPT = (
    "Write a coherent, evidence-grounded summary answering the question. "
    "Include relevant details from the supplied sources. Do not force a short "
    "entity answer. Do not invent facts. Return only the answer, without "
    "source identifiers."
)

MSRS_STORY_ANSWER_PROMPT = """Context:
{context}
Question: {question}"""

MSRS_STORY_AGENT_LOOP_USER_PREFIX = (
    "Search archival memory before replying when the answer depends on the "
    "context. Do not guess, and do not modify memory during QA. "
    "Write a coherent, evidence-grounded summary answering the question. "
    "Include relevant details from the supplied sources. Do not force a short "
    "entity answer. Do not invent facts. Return only the answer, without "
    "source identifiers."
)


def apply_msrs_story_answer_profile(
    method_config: dict[str, object],
    config_field_names: set[str],
    dataset_config: dict[str, object],
    *,
    answer_stage: str = _DEFAULT_ANSWER_STAGE,
) -> None:
    """Apply the MSRS-Story long-form answer profile to a document-QA method.

    The answer prompt is method-configured, but the same semantic fields have
    two names across the adapters (``prompt_template`` and ``answer_prompt``).
    This keeps the MSRS-Story exception in one place without changing the
    conversation-memory defaults or the short-answer document-QA defaults.
    Explicit method YAML/experiment values win; the dataset profile only
    supplies missing fields. ``answer_stage`` is declared by the method
    YAML, so this helper does not infer method capabilities from dataclass
    field names.
    """
    profile = dataset_config.get("answer_prompt_profile")
    if profile is None:
        return
    if profile != "msrs_story_long_form":
        raise ValueError(f"Unsupported document-QA answer prompt profile: {profile!r}")
    if answer_stage not in _SUPPORTED_ANSWER_STAGES:
        raise ValueError(f"Unsupported document-QA answer stage: {answer_stage!r}")
    if answer_stage == "integrated":
        return

    max_tokens = dataset_config.get("answer_max_tokens")
    if max_tokens is not None:
        # The method YAML/experiment override is authoritative.  The dataset
        # profile only supplies a default for methods that expose the relevant
        # answer-stage field and did not configure it explicitly.
        if "answer_max_tokens" in config_field_names and "answer_max_tokens" not in method_config:
            method_config["answer_max_tokens"] = int(max_tokens)
        if "agent_loop_max_tokens" in config_field_names and "agent_loop_max_tokens" not in method_config:
            method_config["agent_loop_max_tokens"] = int(max_tokens)

    if answer_stage == "agent_loop":
        # Letta's MSRS path uses the agent loop. Its answer_prompt and
        # answer_system_prompt fields belong to the old external-answer
        # workflow and are not consumed by that path.
        method_config["answer_mode"] = "agent_loop"
        # Letta's ``include_base_tools`` no longer implies the legacy archival
        # tools.  The MSRS agent-loop profile must therefore opt in explicitly
        # so the agent can search the passages inserted by archival_prefill.
        additional_tools = list(method_config.get("additional_tools") or [])
        if "archival_memory_search" not in additional_tools:
            additional_tools.append("archival_memory_search")
        method_config["additional_tools"] = additional_tools
        # Use the same paper-aligned agent-loop system prompt as memgpt_letta;
        # the user prefix below is still retained as a short per-question cue.
        method_config["system_prompt_mode"] = "memgpt_paper"
        if "agent_loop_user_prefix" in config_field_names:
            method_config["agent_loop_user_prefix"] = MSRS_STORY_AGENT_LOOP_USER_PREFIX
    elif answer_stage == "external":
        # External-answer document-QA adapters (for example Mem0-G and Zep)
        # consume these fields directly after retrieval.
        if "answer_system_prompt" in config_field_names and "answer_system_prompt" not in method_config:
            method_config["answer_system_prompt"] = MSRS_STORY_ANSWER_SYSTEM_PROMPT
        if "prompt_template" in config_field_names and "prompt_template" not in method_config:
            method_config["prompt_template"] = MSRS_STORY_ANSWER_PROMPT
        if "answer_prompt" in config_field_names and "answer_prompt" not in method_config:
            method_config["answer_prompt"] = MSRS_STORY_ANSWER_PROMPT


# This is deliberately phrased as an input-specific refinement, not as a
# contradiction of a conversation-memory method's system prompt.  Methods may
# use it only through an upstream-supported custom-instruction hook.
DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS = """For this memory-creation call, treat the new-message content as a reference source for downstream factual question answering.

Extract atomic, self-contained factual memories explicitly supported by the source. Preserve named entities, dates, quantities, relations, and qualifiers. Retain source-specific facts that may answer factual questions.

Write facts directly rather than attributing them to a user, speaker, or conversation. Do not infer preferences, intentions, or facts not stated in the source."""


DOCUMENT_QA_GRAPH_RELATION_INSTRUCTIONS = (
    "Extract only entity relationships explicitly supported by the reference source. "
    "Treat the source as factual evidence for downstream question answering, not as "
    "a personal conversation or user profile. Do not infer unstated relationships, "
    "preferences, intentions, or events. This input is not a user message: never "
    "introduce USER_ID as an entity, source, or destination."
)


def format_document_qa_context(documents: list[Document]) -> str:
    """Use main's QA context layout while retaining memory provenance."""
    parts: list[str] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        # A few adapters retain the original rendered ``Title / Source``
        # payload as their memory text for provenance.  Do not add a second
        # title wrapper when that exact payload is retrieved for answering.
        if metadata.get("document_qa_rendered"):
            parts.append(f"[{index}]\n{document.text}")
            continue
        source_ids = metadata.get("source_ids")
        source_title = metadata.get("title") or metadata.get("source_id")
        if not source_title and isinstance(source_ids, list) and source_ids:
            source_title = ", ".join(str(source_id) for source_id in source_ids)
        title = str(source_title or document.title or document.doc_id)
        parts.append(f"[{index}] Title: {title}\n{document.text}")
    return "\n\n".join(parts)


def fit_document_qa_answer_prompt(
    documents: list[Document],
    *,
    question: str,
    system_prompt: str,
    prompt_template: str,
    tokenizer: object | None,
    input_budget_tokens: int | None,
) -> tuple[str, list[Document], dict[str, object]]:
    """Fit the complete DocQA chat request while preserving retrieval ranking.

    ``documents`` remains the unmodified retrieval result.  The returned list
    is only the evidence actually sent to the answer LLM.  Documents are added
    in rank order; the first document that does not fit may be prefix-truncated
    and all later documents are dropped.  Counting uses the target tokenizer's
    chat template, including system prompt and generation prompt.
    """

    def build_prompt(sent_documents: list[Document]) -> tuple[str, str]:
        context = format_document_qa_context(sent_documents) or "No retrieved documents."
        return prompt_template.format(context=context, question=question), context

    def chat_token_count(user_prompt: str) -> int:
        if tokenizer is None:
            raise RuntimeError("An answer tokenizer is required when answer input budgeting is enabled.")
        encoded = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=True,
            add_generation_prompt=True,
        )
        token_ids = encoded.get("input_ids") if hasattr(encoded, "get") else encoded
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        return len(token_ids)

    def context_token_count(context: str) -> int:
        if tokenizer is None:
            return 0
        return len(tokenizer.encode(context, add_special_tokens=False))  # type: ignore[attr-defined]

    full_prompt, full_context = build_prompt(documents)
    before_request_tokens = chat_token_count(full_prompt) if input_budget_tokens is not None else None
    audit: dict[str, object] = {
        "answer_input_budget_tokens": input_budget_tokens,
        "answer_request_input_tokens_before_budget": before_request_tokens,
        "answer_request_input_tokens_sent": before_request_tokens,
        "answer_context_tokens_before_budget": context_token_count(full_context),
        "answer_context_tokens_sent": context_token_count(full_context),
        "answer_context_doc_ranks_sent": list(range(1, len(documents) + 1)),
        "answer_context_doc_ids_sent": [str(document.doc_id) for document in documents],
        "answer_context_partially_used_doc": None,
        "answer_context_dropped_doc_ranks": [],
    }
    if input_budget_tokens is None or before_request_tokens is None or before_request_tokens <= input_budget_tokens:
        return full_prompt, list(documents), audit
    if input_budget_tokens <= 0:
        raise ValueError("answer_input_budget_tokens must be positive or null")

    selected: list[Document] = []
    partial: dict[str, object] | None = None
    dropped_ranks: list[int] = []
    for rank, document in enumerate(documents, 1):
        candidate = [*selected, document]
        candidate_prompt, _candidate_context = build_prompt(candidate)
        if chat_token_count(candidate_prompt) <= input_budget_tokens:
            selected.append(document)
            continue

        # Only the first overflowing document may be partially included.  This
        # preserves the higher-ranked evidence and makes the trace auditable.
        source_tokens = tokenizer.encode(document.text, add_special_tokens=False)  # type: ignore[attr-defined]
        low, high = 0, len(source_tokens)
        best_count = 0
        best_document: Document | None = None
        while low <= high:
            middle = (low + high) // 2
            prefix = tokenizer.decode(  # type: ignore[attr-defined]
                source_tokens[:middle],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            candidate_document = replace(document, text=prefix)
            candidate_prompt, _ = build_prompt([*selected, candidate_document])
            if chat_token_count(candidate_prompt) <= input_budget_tokens:
                best_count = middle
                best_document = candidate_document
                low = middle + 1
            else:
                high = middle - 1

        if best_document is not None and best_count > 0:
            selected.append(best_document)
            partial = {
                "rank": rank,
                "doc_id": str(document.doc_id),
                "original_tokens": len(source_tokens),
                "used_tokens": best_count,
            }
            dropped_start = rank + 1
        else:
            # The overflowing document itself was not sent when no prefix fit.
            dropped_start = rank
        dropped_ranks = list(range(dropped_start, len(documents) + 1))
        break

    sent_prompt, sent_context = build_prompt(selected)
    sent_request_tokens = chat_token_count(sent_prompt)
    audit.update(
        {
            "answer_request_input_tokens_sent": sent_request_tokens,
            "answer_context_tokens_sent": context_token_count(sent_context),
            "answer_context_doc_ranks_sent": list(range(1, len(selected) + 1)),
            "answer_context_doc_ids_sent": [str(document.doc_id) for document in selected],
            "answer_context_partially_used_doc": partial,
            "answer_context_dropped_doc_ranks": dropped_ranks,
        }
    )
    return sent_prompt, selected, audit


def render_document(document: Document) -> str:
    """Render a source document without inventing dialogue metadata."""
    title = (document.title or "").strip()
    source = str(document.doc_id)
    header = f"Source: {source}"
    if title:
        header = f"Title: {title}\n{header}"
    return f"{header}\n\n{document.text.strip()}"


def truncate_rendered_document(
    document: Document,
    *,
    tokenizer: object | None,
    token_budget: int | None,
) -> tuple[Document, dict[str, object] | None]:
    """Return a document safe for one memory-ingestion call.

    ``token_budget`` deliberately applies only to the rendered source document,
    not to an upstream method's private extraction prompt.  Callers choose a
    conservative value that leaves room for that prompt and for generation.
    """
    if token_budget is None:
        return document, None
    if token_budget <= 0:
        raise ValueError("ingest_document_token_budget must be positive when enabled.")
    if tokenizer is None:
        raise RuntimeError("An ingest tokenizer is required when token budgeting is enabled.")

    rendered = render_document(document)
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)  # type: ignore[attr-defined]
    original_tokens = len(token_ids)
    if original_tokens <= token_budget:
        return document, None

    truncated_text = tokenizer.decode(  # type: ignore[attr-defined]
        token_ids[:token_budget],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    limited = Document(
        doc_id=document.doc_id,
        title=document.title,
        # ``render_document`` must not add the title/source twice after a
        # token-level cut, so retain the already rendered representation.
        text=truncated_text,
        metadata={**document.metadata, "document_qa_rendered": True},
    )
    return limited, {
        "source_id": document.doc_id,
        "original_rendered_document_tokens": original_tokens,
        "sent_rendered_document_tokens": token_budget,
        "token_count_scope": "rendered_document_without_upstream_prompt",
    }


def render_ingest_document(document: Document) -> str:
    """Render a normal source document or an already token-truncated payload."""
    if document.metadata.get("document_qa_rendered"):
        return document.text
    return render_document(document)


def document_turns(sample: Sample) -> list[dict[str, object]]:
    """Adapt source documents to A-MEM's note API, retaining provenance."""
    return [
        {
            "turn_id": document.doc_id,
            "content": document.text,
            "role": "document",
            "timestamp": None,
            "metadata": {
                **document.metadata,
                "source_ids": [document.doc_id],
                "title": document.title or "",
                "source_rank": index,
                "input_mode": "document_qa",
            },
        }
        for index, document in enumerate(sample.context_docs)
        if document.text.strip()
    ]
