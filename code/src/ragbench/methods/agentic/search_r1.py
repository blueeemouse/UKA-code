"""Search-R1 inference adapter.

The upstream Search-R1 policy emits reasoning and search actions in a single
completion using ``<think>``, ``<search>``, and ``<answer>`` tags.  This adapter
keeps that model-facing protocol intact while replacing the upstream HTTP
retriever with the benchmark's in-process retriever.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever
from ..prepare_metadata import no_llm_prepare_metadata


SEARCH_R1_PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)

_SEARCH_RE = re.compile(r"<search>\s*(.*?)\s*</search>", re.IGNORECASE | re.DOTALL)
_OPEN_SEARCH_RE = re.compile(r"<search>\s*(.*)$", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL)


def extract_search_query(text: str) -> str | None:
    """Extract a complete or stop-truncated Search-R1 search tag."""
    matches = _SEARCH_RE.findall(text)
    if matches:
        return matches[-1].strip() or None
    match = _OPEN_SEARCH_RE.search(text)
    if match:
        query = match.group(1).strip()
        return query or None
    return None


def extract_answer(text: str) -> str | None:
    """Extract a tagged final answer, preserving the model's answer span."""
    matches = _ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip() or None
    return None


def extract_reasoning(text: str) -> str:
    """Return the model's explicit think content for trajectory logging."""
    matches = [item.strip() for item in _THINK_RE.findall(text) if item.strip()]
    return "\n\n".join(matches)


def _estimate_tokens(text: str) -> int:
    """Cheap retrieval-token estimate when the LLM transport gives no split."""
    return max(0, len(re.findall(r"\S+", text)))


def _document_record(doc: Document) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "score": doc.score,
        "metadata": dict(doc.metadata),
    }


@dataclass
class SearchR1Config:
    method_name: str = "search_r1"
    top_k: int = 3
    max_search_turns: int = 4
    max_generation_tokens: int = 1024
    max_context_tokens: int = 32768
    max_observation_tokens: int = 500
    checkpoint_path: str = "/raid5/zhiyangli/model/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3"
    # Deterministic evaluation setting. The upstream demo uses sampling with
    # temperature=0.7, but benchmark runs use the project's temperature=0
    # convention unless a deliberate ablation overrides it.
    temperature: float = 0.0
    prompt_template: str = SEARCH_R1_PROMPT
    # vLLM omits the stop string from the returned text. The parser therefore
    # accepts an open <search> tag and the runner restores the protocol marker
    # before appending <information>.
    stop_sequences: tuple[str, ...] = ("</search>",)


class SearchR1RAG(RAGMethod):
    """End-to-end Search-R1 policy with a local benchmark retriever."""

    name = "search_r1"
    requires_corpus_index = False
    requires_shared_retriever = True
    # The adapter consumes the author's trained checkpoint; this project does
    # not train Search-R1 as part of a memory run.
    requires_training = False

    def __init__(
        self,
        retriever: DenseRetriever | None = None,
        llm: LLMClient | None = None,
        config: SearchR1Config | None = None,
        *,
        answer_llm: LLMClient | None = None,
        tokenizer: Any | None = None,
    ):
        self.config = config or SearchR1Config()
        self.llm = llm or answer_llm
        if self.llm is None:
            raise ValueError("SearchR1RAG requires llm or answer_llm")
        if retriever is None:
            raise ValueError("SearchR1RAG requires the shared benchmark retriever")
        self._validate_instruct_checkpoint(self.config.checkpoint_path)
        self.retriever = retriever
        if self.config.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.config.max_search_turns <= 0:
            raise ValueError("max_search_turns must be positive")
        if self.config.max_generation_tokens <= 0:
            raise ValueError("max_generation_tokens must be positive")
        if self.config.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if self.config.max_observation_tokens <= 0:
            raise ValueError("max_observation_tokens must be positive")
        self._last_prepare_stats: dict[str, Any] = {}
        self._tokenizer = tokenizer

    @staticmethod
    def _validate_instruct_checkpoint(checkpoint_path: str) -> None:
        """Reject a local Search-R1 base checkpoint when metadata is present."""
        config_path = Path(checkpoint_path) / "config.json"
        if not config_path.is_file():
            return
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        base_name = str(payload.get("_name_or_path", ""))
        if "instruct" not in base_name.lower():
            raise ValueError(
                "Search-R1 requires the Qwen2.5-7B-Instruct checkpoint; "
                f"found {base_name!r} in {config_path}"
            )

    def prepare_sample(self, sample: Sample) -> None:
        """Index the corpus supplied by the benchmark loader for this sample."""
        self.retriever.index_documents(list(sample.context_docs))
        self._last_prepare_stats = no_llm_prepare_metadata(
            prepare_document_count=len(sample.context_docs),
            prepare_chunk_count=len(sample.context_docs),
        )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:  # pragma: no cover - environment guard
                raise RuntimeError(
                    "Search-R1 token truncation requires transformers or an "
                    "injected tokenizer"
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.checkpoint_path,
                local_files_only=True,
            )
        return self._tokenizer

    def _truncate_tokens(self, text: str, max_tokens: int) -> tuple[str, bool]:
        """Truncate text with the checkpoint tokenizer, preserving raw text in trace."""
        if max_tokens <= 0:
            return "", bool(text)
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text, False
        return tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=False), True

    def _format_information(self, docs: list[Document]) -> tuple[str, bool]:
        parts: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            # The upstream corpus contract is title on the first line followed
            # by passage text. Keep the same semantic serialization locally.
            parts.append(f"Doc {idx}(Title: {title}) {doc.text}")
        return self._truncate_tokens(
            "\n".join(parts), self.config.max_observation_tokens
        )

    def _fit_prompt(self, prompt: str) -> tuple[str, bool]:
        """Fit input plus the next generation within the model context window.

        Search-R1's upstream rolling state keeps the newest prompt tokens. In
        this inference adapter ``max_context_tokens`` is the total serving
        window, so the prompt itself must leave room for the requested agent
        turn generation.
        """
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompt_budget = self.config.max_context_tokens - self.config.max_generation_tokens
        if prompt_budget <= 0:
            raise ValueError("max_context_tokens must exceed max_generation_tokens")
        if len(token_ids) <= prompt_budget:
            return prompt, False
        clipped = tokenizer.decode(
            token_ids[-prompt_budget:],
            skip_special_tokens=False,
        )
        return clipped, True

    def _initial_prompt(self, question: str) -> str:
        """Build the official user prompt and apply Qwen's chat template once."""
        question = question.strip()
        if not question.endswith("?"):
            question += "?"
        raw_prompt = self.config.prompt_template.format(question=question)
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
        final_answer = ""
        stop_reason = "max_search_turns"
        prompt_was_truncated = False

        # A search limit still needs one additional generation turn so the
        # policy can answer after its last observation.
        for turn in range(1, self.config.max_search_turns + 2):
            request_prompt, truncated = self._fit_prompt(prompt)
            prompt_was_truncated |= truncated
            response = self.llm.complete(
                request_prompt,
                max_tokens=self.config.max_generation_tokens,
                temperature=self.config.temperature,
                stop=list(self.config.stop_sequences),
            )
            raw = response.text.strip()
            raw_outputs.append(raw)
            prompt_tokens += int(response.prompt_tokens or 0)
            completion_tokens += int(response.completion_tokens or 0)

            reasoning = extract_reasoning(raw)
            if reasoning:
                trajectory.append({"type": "reasoning", "turn": turn, "text": reasoning})

            tagged_answer = extract_answer(raw)
            if tagged_answer is not None:
                final_answer = tagged_answer
                trajectory.append({
                    "type": "answer",
                    "turn": turn,
                    "text": final_answer,
                    "raw_text": tagged_answer,
                })
                stop_reason = "answer_tag"
                break

            search_query = extract_search_query(raw)
            if search_query is None:
                parse_failures += 1
                invalid_observation = (
                    "\nMy previous action is invalid. If I want to search, I should put the query "
                    "between <search> and </search>. If I want to give the final answer, I should "
                    "put the answer between <answer> and </answer>. Let me try again.\n"
                )
                trajectory.append({
                    "type": "invalid_action",
                    "turn": turn,
                    "raw_text": raw,
                    "observation": invalid_observation,
                })
                if turn < self.config.max_search_turns + 1:
                    prompt = prompt + raw + invalid_observation
                    continue
                final_answer = raw.strip()
                stop_reason = "unparsed_final_generation"
                break

            if len(search_queries) >= self.config.max_search_turns:
                parse_failures += 1
                final_answer = raw.strip()
                trajectory.append({
                    "type": "search_limit_reached",
                    "turn": turn,
                    "query": search_query,
                    "text": raw,
                })
                stop_reason = "search_limit_reached"
                break

            search_queries.append(search_query)
            docs = self.retriever.search(search_query, top_k=self.config.top_k)
            for doc in docs:
                retrieved_by_id[doc.doc_id] = doc
            information, observation_truncated = self._format_information(docs)
            retrieved_tokens += _estimate_tokens(information)
            record = {
                "turn": turn,
                "query": search_query,
                "doc_ids": [doc.doc_id for doc in docs],
                "documents": [_document_record(doc) for doc in docs],
                "retrieved_tokens_estimate": _estimate_tokens(information),
                "observation_truncated": observation_truncated,
            }
            retrieval_records.append(record)
            trajectory.append({"type": "search", "turn": turn, "query": search_query})
            trajectory.append({
                "type": "retrieval",
                "turn": turn,
                "documents": [_document_record(doc) for doc in docs],
            })

            # With OpenAI-compatible serving, </search> is normally removed by
            # the stop sequence. Restore it exactly once before observation.
            model_segment = raw if "</search>" in raw.lower() else raw + "</search>"
            prompt = (
                prompt
                + "\n\n"
                + model_segment
                + "<information>"
                + information
                + "</information>\n\n"
            )
        if not final_answer:
            parse_failures += 1
            final_answer = "No answer was produced."
            trajectory.append({
                "type": "missing_answer",
                "text": final_answer,
            })

        total_ms = (time.perf_counter() - started) * 1000.0
        trace = Trace(
            retrieved_docs=list(retrieved_by_id.values()),
            reasoning_steps=[
                item["text"] for item in trajectory if item["type"] == "reasoning"
            ],
            tool_calls=[
                {
                    "tool": "search",
                    "query": record["query"],
                    "turn": record["turn"],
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
                "model_protocol": "search_r1_v0.3",
                "search_queries": search_queries,
                "retrieval_records": retrieval_records,
                "num_searches": len(search_queries),
                "trajectory": trajectory,
                "raw_model_outputs": raw_outputs,
                "stop_reason": stop_reason,
                "parse_failures": parse_failures,
                "retrieved_tokens_estimate": retrieved_tokens,
                "prompt_context_truncated": prompt_was_truncated,
                "top_k": self.config.top_k,
                "max_search_turns": self.config.max_search_turns,
                "max_generation_tokens": self.config.max_generation_tokens,
                "max_observation_tokens": self.config.max_observation_tokens,
                "max_context_tokens": self.config.max_context_tokens,
                "prompt_budget_tokens": self.config.max_context_tokens - self.config.max_generation_tokens,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=final_answer), trace
