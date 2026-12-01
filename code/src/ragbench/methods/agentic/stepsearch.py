"""StepSearch inference adapter.

StepSearch is released from a Search-R1-derived training stack, but its
training prompt and rollout use an explicit plan/observation loop.  This
adapter preserves the model-facing ``<search>``/``<answer>`` protocol and
replaces the upstream HTTP retriever with the benchmark-local retriever.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever
from ..prepare_metadata import no_llm_prepare_metadata

STEPSEARCH_QA_PROMPT = """## Background
You are a deep AI research assistant with search tool
 You should first think about your research plan or what to search for next. 

## Response format
1. You must make search plan inside <plan> and </plan> for in the beginning and after observation.
2. After plan, if you find you lack some knowledge, you can call a search engine by <search> search keyword </search> and it will return the search results between <information> and </information>.
3. You must conduct observation inside <observation> and </observation> for EVERY searched document, e.g.<observation>Based on retrieved inforamtion, Doc1 ....; Doc2...; Doc3 ...;</observation>
4. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer> without detailed illustrations. For example, <answer> Beijing </answer>

Please follow the loop of plan, search, information, observation, plan ... until the you can answer original question.
 Question: {question}
"""


STEPSEARCH_MEMORY_PROMPT = """## Background
You are a deep AI research assistant with a search tool over the provided conversation memory. You should first think about your research plan or what to search for next.

## Response format
1. You must make a search plan inside <plan> and </plan> in the beginning and after observation.
2. After plan, if you lack information from the conversation memory, call the search tool by <search> search keyword </search>. It will return relevant memory items between <information> and </information>.
3. You must conduct observation inside <observation> and </observation> for every searched memory result.
4. If you have enough information, provide the answer inside <answer> and </answer> without detailed illustrations.

Please follow the loop of plan, search, information, observation, plan ... until you can answer the original question. Treat the conversation memory as the complete external source.
Question: {question}
"""


STEPSEARCH_LONG_FORM_QA_PROMPT = """## Background
You are a deep AI research assistant with search tool. You should first think about your research plan or what to search for next.

## Response format
1. You must make search plan inside <plan> and </plan> in the beginning and after observation.
2. After plan, if you find you lack some knowledge, you can call a search engine by <search> search keyword </search> and it will return the search results between <information> and </information>.
3. You must conduct observation inside <observation> and </observation> for every searched document.
4. If you find no further external knowledge needed, provide a complete answer inside <answer> and </answer>. Include the relevant details and relationships needed to answer the question; do not omit important context merely to be brief.

Please follow the loop of plan, search, information, observation, plan ... until you can answer the original question.
Question: {question}
"""


STEPSEARCH_FINAL_WARNING = (
    "<warning> Now, I can no longer call <search></search> for external information. "
    "I must analyze and answer based on the existing information. "
    "Now let me make a final thought and give an answer. </warning>\n\n"
)


STEPSEARCH_INVALID_ACTION_WARNING = (
    "\n<warning> My previous action is invalid. If I want to search, I should put the "
    "query between <search> and </search>. If I want to give the final answer, I "
    "should put the answer between <answer> and </answer>. Let me try again. "
    "</warning>\n"
)


_ACTION_RE = re.compile(
    r"<(search|answer)>\s*(.*?)\s*</\1>", re.IGNORECASE | re.DOTALL
)
_OPEN_SEARCH_RE = re.compile(r"<search>\s*(.*)$", re.IGNORECASE | re.DOTALL)
_OPEN_ANSWER_RE = re.compile(r"<answer>\s*(.*)$", re.IGNORECASE | re.DOTALL)
_PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.IGNORECASE | re.DOTALL)
_OBSERVATION_RE = re.compile(
    r"<observation>\s*(.*?)\s*</observation>", re.IGNORECASE | re.DOTALL
)


def _document_record(doc: Document) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "score": doc.score,
        "metadata": dict(doc.metadata),
    }


def extract_action(text: str) -> tuple[str | None, str | None]:
    """Extract the first complete or stop-truncated StepSearch action."""
    match = _ACTION_RE.search(text)
    if match:
        content = match.group(2).strip()
        return match.group(1).lower(), content

    search_match = _OPEN_SEARCH_RE.search(text)
    answer_match = _OPEN_ANSWER_RE.search(text)
    candidates = [
        (m.start(), "search", m.group(1).strip())
        for m in [search_match]
        if m is not None
    ] + [
        (m.start(), "answer", m.group(1).strip())
        for m in [answer_match]
        if m is not None
    ]
    if not candidates:
        return None, None
    _, action, content = min(candidates, key=lambda item: item[0])
    return action, content


def extract_search_query(text: str) -> str | None:
    action, content = extract_action(text)
    return content if action == "search" else None


def extract_answer(text: str) -> str | None:
    action, content = extract_action(text)
    return content if action == "answer" else None


def extract_plan(text: str) -> str | None:
    matches = [item.strip() for item in _PLAN_RE.findall(text) if item.strip()]
    return matches[-1] if matches else None


def extract_observation(text: str) -> str | None:
    matches = [item.strip() for item in _OBSERVATION_RE.findall(text) if item.strip()]
    return matches[-1] if matches else None


def canonicalize_response(text: str, action: str | None = None) -> str:
    """Keep only the model-facing protocol segment used by the upstream code.

    vLLM may return a stop-truncated action without its closing tag.  The
    official StepSearch postprocessor clips at the first completed action;
    for the same reason, this adapter adds the expected closing tag when the
    configured transport stop sequence removed it.
    """
    # Match the official postprocessor's precedence: a response containing a
    # completed search action is clipped at </search>; otherwise answer is
    # clipped at </answer>.
    search_match = re.search(r"</search>", text, re.IGNORECASE)
    if search_match:
        return text[: search_match.end()]
    answer_match = re.search(r"</answer>", text, re.IGNORECASE)
    if answer_match:
        return text[: answer_match.end()]
    if action in {"search", "answer"}:
        return text + f"</{action}>"
    return text


@dataclass
class StepSearchConfig:
    method_name: str = "stepsearch"
    top_k: int = 3
    # The released training config uses max_turns=5, max_response_length=800,
    # and max_obs_length=800.  Keep these values as the initial inference
    # budget; temperature remains deterministic for benchmark evaluation.
    max_turns: int = 5
    max_generation_tokens: int = 800
    max_observation_tokens: int = 800
    # Local serving window. The upstream 4096 max_prompt_length is a
    # training/rollout setting; standalone inference uses the model's 32K
    # window while reserving room for the current generation.
    max_context_tokens: int = 32768
    temperature: float = 0.0
    checkpoint_path: str = "/raid5/zhiyangli/model/StepSearch-7B-Instruct"
    memory_mode: bool = False
    answer_style: str = "concise"
    stop_sequences: tuple[str, ...] = ("</search>", "</answer>")


class StepSearchRAG(RAGMethod):
    """End-to-end StepSearch policy with a benchmark-local retriever."""

    name = "stepsearch"
    requires_corpus_index = False
    requires_shared_retriever = True
    requires_training = False
    requires_pretrained_checkpoint = True

    def __init__(
        self,
        retriever: DenseRetriever | None = None,
        llm: LLMClient | None = None,
        config: StepSearchConfig | None = None,
        *,
        answer_llm: LLMClient | None = None,
        tokenizer: Any | None = None,
    ):
        self.config = config or StepSearchConfig()
        self.llm = llm or answer_llm
        if self.llm is None:
            raise ValueError("StepSearchRAG requires llm or answer_llm")
        if retriever is None:
            raise ValueError("StepSearchRAG requires the shared benchmark retriever")
        self.retriever = retriever
        self._tokenizer = tokenizer
        self._last_prepare_stats: dict[str, Any] = {}
        self._validate_instruct_checkpoint(self.config.checkpoint_path)
        if self.config.answer_style not in {"concise", "long_form"}:
            raise ValueError("answer_style must be 'concise' or 'long_form'")
        for field_name in (
            "top_k",
            "max_turns",
            "max_generation_tokens",
            "max_observation_tokens",
            "max_context_tokens",
        ):
            if getattr(self.config, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")

    @staticmethod
    def _validate_instruct_checkpoint(checkpoint_path: str) -> None:
        checkpoint_dir = Path(checkpoint_path)
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                "StepSearch checkpoint directory does not exist: "
                f"{checkpoint_dir}"
            )
        config_path = Path(checkpoint_path) / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                "StepSearch checkpoint is missing config.json: "
                f"{config_path}"
            )
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        base_name = str(payload.get("_name_or_path", ""))
        if "instruct" not in base_name.lower():
            raise ValueError(
                "StepSearch requires the Qwen2.5-7B-Instruct checkpoint; "
                f"found {base_name!r} in {config_path}"
            )

    def prepare_sample(self, sample: Sample) -> None:
        self.retriever.index_documents(list(sample.context_docs))
        self._last_prepare_stats = no_llm_prepare_metadata(
            prepare_document_count=len(sample.context_docs),
            prepare_chunk_count=len(sample.context_docs),
        )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("StepSearch prompt fitting requires transformers") from exc
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.checkpoint_path,
                local_files_only=True,
            )
        return self._tokenizer

    def _truncate_tokens(self, text: str, max_tokens: int) -> tuple[str, bool]:
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text, False
        return tokenizer.decode(
            token_ids[:max_tokens], skip_special_tokens=False
        ), True

    def _count_tokens(self, text: str) -> int:
        """Count serialized text with the checkpoint tokenizer."""
        return len(self._get_tokenizer().encode(text, add_special_tokens=False))

    def _fit_prompt(self, prompt: str) -> tuple[str, bool]:
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        # max_context_tokens is the local serving window. Reserve room for
        # the current model generation, matching the Search-R1 adapter.
        prompt_budget = (
            self.config.max_context_tokens - self.config.max_generation_tokens
        )
        if prompt_budget <= 0:
            raise ValueError("max_context_tokens must exceed max_generation_tokens")
        if len(token_ids) <= prompt_budget:
            return prompt, False
        clipped = tokenizer.decode(
            token_ids[-prompt_budget:], skip_special_tokens=False
        )
        return clipped, True

    def _initial_prompt(self, question: str) -> str:
        if self.config.memory_mode:
            template = STEPSEARCH_MEMORY_PROMPT
        elif self.config.answer_style == "long_form":
            template = STEPSEARCH_LONG_FORM_QA_PROMPT
        else:
            template = STEPSEARCH_QA_PROMPT
        raw_prompt = template.format(question=question.strip())
        if getattr(self.llm, "endpoint", "chat") != "completions":
            return raw_prompt
        tokenizer = self._get_tokenizer()
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
        return raw_prompt

    def _format_information(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            # Keep the official StepSearch passage serialization.  The
            # memory/QA distinction belongs in the prompt, not in the action
            # protocol or observation shape.
            parts.append(f"Doc {idx}<## Title: {title} ##> {doc.text}\n")
        return "".join(parts)

    @staticmethod
    def _model_segment(raw: str, action: str | None) -> str:
        return canonicalize_response(raw, action)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        prompt = self._initial_prompt(query.question)
        raw_outputs: list[str] = []
        trajectory: list[dict[str, Any]] = []
        retrieval_records: list[dict[str, Any]] = []
        retrieved_by_id: dict[str, Document] = {}
        search_queries: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        retrieved_tokens = 0
        parse_failures = 0
        final_answer: str | None = None
        stop_reason = "max_turns"
        prompt_truncated = False
        interactive_turns = 0
        forced_final_generation = False
        forced_final_search_attempt = False

        def generate(current_prompt: str, turn: int, phase: str, search_allowed: bool):
            nonlocal prompt_truncated, prompt_tokens, completion_tokens
            request_prompt, was_truncated = self._fit_prompt(current_prompt)
            prompt_truncated |= was_truncated

            call_started = time.perf_counter()
            response = self.llm.complete(
                request_prompt,
                max_tokens=self.config.max_generation_tokens,
                temperature=self.config.temperature,
                stop=list(self.config.stop_sequences),
            )
            generation_latency_ms = (time.perf_counter() - call_started) * 1000.0
            raw = response.text.strip()
            raw_outputs.append(raw)
            response_prompt_tokens = int(response.prompt_tokens or 0)
            response_completion_tokens = int(response.completion_tokens or 0)
            prompt_tokens += response_prompt_tokens
            completion_tokens += response_completion_tokens

            action, content = extract_action(raw)
            protocol_output = self._model_segment(raw, action)
            # Parse the canonicalized output as well, so a transport-level
            # stop that removed </search> or </answer> follows the official
            # post-processing path.
            action, content = extract_action(protocol_output)
            event = {
                "type": "generation",
                "turn": turn,
                "phase": phase,
                "search_allowed": search_allowed,
                "prompt": request_prompt,
                "raw_text": raw,
                "protocol_output": protocol_output,
                "action": action,
                "content": content,
                "plan": extract_plan(protocol_output),
                "observation": extract_observation(protocol_output),
                "latency_ms": generation_latency_ms,
                "prompt_tokens": response_prompt_tokens,
                "completion_tokens": response_completion_tokens,
            }
            trajectory.append(event)
            return raw, protocol_output, action, content

        # The upstream rollout has exactly max_turns interactive generations.
        # A search on the final interactive turn is executed, but the final
        # warning disables further search before a separate answer generation.
        for turn in range(1, self.config.max_turns + 1):
            interactive_turns = turn
            raw, protocol_output, action, content = generate(
                prompt, turn, "interactive", True
            )

            if action == "answer":
                final_answer = content or ""
                stop_reason = "answer_tag"
                break

            if action == "search":
                search_query = content or ""
                search_queries.append(search_query)
                retrieval_started = time.perf_counter()
                docs = self.retriever.search(search_query, top_k=self.config.top_k)
                retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000.0
                for doc in docs:
                    retrieved_by_id[doc.doc_id] = doc
                information = self._format_information(docs)
                observation = f"\n\n<information> {information} </information>\n\n"
                if turn == self.config.max_turns:
                    observation += STEPSEARCH_FINAL_WARNING
                observation, observation_truncated = self._truncate_tokens(
                    observation, self.config.max_observation_tokens
                )
                observation_tokens = self._count_tokens(observation)
                retrieved_tokens += observation_tokens
                prior_doc_ids = {
                    doc_id
                    for record in retrieval_records
                    for doc_id in record["doc_ids"]
                }
                new_doc_ids = [
                    doc.doc_id for doc in docs if doc.doc_id not in prior_doc_ids
                ]
                record = {
                    "turn": turn,
                    "step": len(search_queries),
                    "query": search_query,
                    "doc_ids": [doc.doc_id for doc in docs],
                    "documents": [_document_record(doc) for doc in docs],
                    "information": information,
                    "observation": observation,
                    "observation_truncated": observation_truncated,
                    "retrieved_tokens": observation_tokens,
                    "new_doc_ids": new_doc_ids,
                    "duplicate_doc_ids": [
                        doc.doc_id for doc in docs if doc.doc_id in prior_doc_ids
                    ],
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "final_warning_injected": turn == self.config.max_turns,
                }
                retrieval_records.append(record)
                trajectory.append(
                    {
                        "type": "search",
                        "turn": turn,
                        "step": len(search_queries),
                        "query": search_query,
                    }
                )
                trajectory.append(
                    {
                        "type": "retrieval",
                        "turn": turn,
                        "step": len(search_queries),
                        "documents": [_document_record(doc) for doc in docs],
                        "information": information,
                        "observation": observation,
                        "new_doc_ids": new_doc_ids,
                    }
                )
                prompt = (
                    prompt
                    + protocol_output
                    + observation
                )
                if turn == self.config.max_turns:
                    trajectory.append(
                        {
                            "type": "warning",
                            "turn": turn,
                            "warning_type": "final_search_disabled",
                            "text": STEPSEARCH_FINAL_WARNING.strip(),
                        }
                    )
                continue

            parse_failures += 1
            trajectory.append(
                {
                    "type": "invalid_action",
                    "turn": turn,
                    "raw_text": raw,
                    "observation": STEPSEARCH_INVALID_ACTION_WARNING,
                }
            )
            prompt = prompt + protocol_output + STEPSEARCH_INVALID_ACTION_WARNING
            if turn == self.config.max_turns:
                prompt += STEPSEARCH_FINAL_WARNING
                trajectory.append(
                    {
                        "type": "warning",
                        "turn": turn,
                        "warning_type": "final_search_disabled",
                        "text": STEPSEARCH_FINAL_WARNING.strip(),
                    }
                )

        # If no interactive answer was produced, the official implementation
        # makes one final generation with search disabled.  It is a distinct
        # phase and its search-looking output is never sent to the retriever.
        if final_answer is None:
            forced_final_generation = True
            raw, protocol_output, action, content = generate(
                prompt, self.config.max_turns + 1, "forced_final", False
            )
            if action == "answer":
                final_answer = content or ""
                stop_reason = "forced_final_answer_tag"
            else:
                if action == "search":
                    forced_final_search_attempt = True
                    trajectory.append(
                        {
                            "type": "search_blocked",
                            "turn": self.config.max_turns + 1,
                            "query": content,
                            "reason": "forced_final_search_disabled",
                        }
                    )
                parse_failures += 1
                # Do not turn an unparsed search/invalid response into the
                # benchmark answer. The official evaluator has no answer in
                # this case.
                final_answer = ""
                stop_reason = "forced_final_unparsed"

        total_ms = (time.perf_counter() - started) * 1000.0
        trace = Trace(
            retrieved_docs=list(retrieved_by_id.values()),
            reasoning_steps=[
                item["plan"]
                for item in trajectory
                if item.get("type") == "generation" and item.get("plan")
            ],
            tool_calls=[
                {
                    "tool": "search",
                    "query": record["query"],
                    "step": record["step"],
                    "doc_ids": record["doc_ids"],
                }
                for record in retrieval_records
            ],
            prompt=prompt,
            raw_completion="\n\n".join(raw_outputs),
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "retrieved_tokens": retrieved_tokens,
            },
            latency_ms=total_ms,
            extra={
                "method": self.name,
                "model": getattr(self.llm, "model", None),
                "model_protocol": "stepsearch_search_answer",
                "prompt_mode": "memory" if self.config.memory_mode else "qa",
                "answer_style": self.config.answer_style,
                "search_queries": search_queries,
                "retrieval_records": retrieval_records,
                "num_searches": len(search_queries),
                "trajectory": trajectory,
                "raw_model_outputs": raw_outputs,
                "stop_reason": stop_reason,
                "parse_failures": parse_failures,
                "interactive_turns": interactive_turns,
                "num_generation_calls": len(raw_outputs),
                "forced_final_generation": forced_final_generation,
                "forced_final_search_attempt": forced_final_search_attempt,
                "retrieved_tokens": retrieved_tokens,
                "prompt_context_truncated": prompt_truncated,
                "top_k": self.config.top_k,
                "max_turns": self.config.max_turns,
                "max_generation_tokens": self.config.max_generation_tokens,
                "max_observation_tokens": self.config.max_observation_tokens,
                "max_context_tokens": self.config.max_context_tokens,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=final_answer or ""), trace
