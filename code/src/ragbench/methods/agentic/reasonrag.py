"""ReasonRAG inference adapter.

ReasonRAG uses a small state machine rather than the Search-R1 protocol. The
policy alternates between reasoning, query generation, document analysis, and
answer generation. QA mode keeps the upstream prompts and tags. Memory mode
keeps the same model-facing tags and state machine, but uses a separate
conversation-memory prompt profile so retrieved turns are treated as archival
evidence rather than Wikipedia passages. FlashRAG's retriever/generator
objects are replaced with the shared retriever and LLM client used by this
project.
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
from ...llm.base import LLMClient, LLMResponse
from ...retrievers.dense import DenseRetriever
from ..prepare_metadata import no_llm_prepare_metadata


BEGIN_REASONING_PROMPT = """You are an assistant for question answering with access to a retrieval tool. Upon receiving a question, your task is to:
* Analyze and Decompose the Question: Break the question into smaller, manageable sub-questions to ensure all aspects are addressed.
* Evaluate Your Knowledge: Assess each sub-question or component:
- Identify parts you can confidently answer based on your existing knowledge.
- Pinpoint parts that require additional information or verification through retrieval tools.
* Conciseness: Ensure both queries and answers are concise, using nouns or short phrases whenever possible.
* Respond Format:
If your knowledge is sufficient to answer the question, conclude with:
"So the answer is <answer>{answer_format}</answer>"
If retrieval is necessary to provide a complete answer, conclude with:
"So the next query is <query>query</query>"
"""

DOCUMENT_ANALYSIS_PROMPT = """You are an information retrieval assistant. Your task is to extract relevant evidence from the provided documents based on the latest query.

    Instructions:

    * Identify key terms or concepts in the query.
    * Search the documents for evidence that supports the query.
    * Response format:
    If relevant evidence is found, output:
       Based on the query, the relevant evidence is <evidence>evidence</evidence>.
    If no relevant evidence is found, output:
       <evidence>None</evidence>.
"""

MEMORY_DOCUMENT_ANALYSIS_PROMPT = """You are a conversational-memory retrieval assistant. Your task is to extract relevant evidence from the provided conversation turns based on the latest query.

Instructions:
* Identify key people, events, dates, preferences, and relationships in the query.
* Search the retrieved conversation turns for evidence that supports the query.
* Preserve the wording, speaker, time, and qualifiers that are stated in the turns.
* Treat the conversation turns as the complete external memory for this question; do not add facts from outside the retrieved turns.
* Response format:
If relevant evidence is found, output:
   Based on the query, the relevant evidence is <evidence>evidence</evidence>.
If no relevant evidence is found, output:
   <evidence>None</evidence>."""

MEMORY_BEGIN_REASONING_PROMPT = """You are an agentic question-answering assistant with access to an archival conversational-memory search tool. Upon receiving a question, your task is to:
* Analyze and decompose the question into the people, events, dates, preferences, and relationships that must be established.
* Treat the conversation history as external memory. If the answer depends on a remembered conversation detail, prefer searching memory instead of relying on parametric knowledge.
* Assess which parts are known and which parts require retrieval. Use a concise query containing the most discriminative names, events, or concepts.
* Do not invent a conversation, speaker, date, preference, or relationship that is not supported by retrieved turns.
* Respond in exactly one of these formats:
If the available information is sufficient, conclude with:
"So the answer is <answer>{answer_format}</answer>"
If memory retrieval is needed, conclude with:
"So the next query is <query>query</query>"""

MEMORY_REASONING_PROMPT = """You are an agentic conversational-memory question-answering assistant. Use the original question, previous thoughts, and extracted evidence to decide the next action.

Instructions:
* Correct errors in previous thoughts and distinguish explicit evidence from unsupported assumptions.
* Check whether the retrieved conversation turns fully answer the question, including any required time, speaker, comparison, or multi-hop relation.
* If an important fact is missing, generate one concise, non-redundant query for another memory search. Search for the missing fact rather than repeating a query that already produced the same evidence.
* If the evidence is sufficient, answer only from that evidence. Do not use outside facts or fabricate dialogue.
* Respond in exactly one of these formats:
If generating an answer:
"So the answer is <answer>{answer_format}</answer>"
If more memory retrieval is needed:
"So the next query is <query>query</query>"""

MEMORY_SHORT_ANSWER_GENERATION_PROMPT = """You are a careful final-answer assistant for conversational memory. Answer the question using only the supplied conversation history and extracted evidence.

* For a factoid, named entity, date, number, or short phrase, return only the answer span when that is sufficient.
* Preserve speaker, time, and uncertainty qualifiers from the conversation. Do not introduce outside facts, unsupported details, source identifiers, or tool commentary.
* Conclude with exactly: "So the answer is <answer>{answer_format}</answer>"."""

MEMORY_LONG_FORM_ANSWER_GENERATION_PROMPT = """You are a careful final-answer assistant for conversational memory. Answer the question using only the supplied conversation history and extracted evidence.

Write a concise, coherent, evidence-grounded answer that covers every requested part of a multi-part or long-form question. Preserve speaker, time, and uncertainty qualifiers from the conversation. Do not introduce outside facts, unsupported details, source identifiers, or tool commentary.
* Conclude with exactly: "So the answer is <answer>{answer_format}</answer>"."""

REASONING_PROMPT = """You are a question-answering assistant with access to a retrieval tool. Your goal is to provide a concise and accurate reasoning process.
Instructions:
* Error Reflection: If errors exist in previous thoughts, identify and correct them. Skip this step if no errors are present.
* Information Sufficiency: Evaluate whether the current information is sufficient to fully and accurately answer the question. If additional retrieval is needed, deconstruct the question and generate the next query. Avoid repeating previous queries. If no meaningful new query can be generated, explain why and provide an answer based on the current information.
* Conciseness: Ensure both queries and answers are concise, using nouns or short phrases whenever possible.
* Conclusion:
If generating an answer:
"So the answer is <answer>{answer_format}</answer>".
If more retrieval is needed:
"So the next query is <query>query</query>".
    """

# MSRS-Story is a project-defined long-form transfer profile. Retrieval
# queries remain focused and short, while an answer may cover all details
# needed by a multi-source summary.
LONG_FORM_BEGIN_REASONING_PROMPT = """You are an assistant for question answering with access to a retrieval tool. Upon receiving a question, your task is to:
* Analyze and Decompose the Question: Break the question into smaller, manageable sub-questions to ensure all aspects are addressed.
* Evaluate Your Knowledge: Assess each sub-question or component:
- Identify parts you can confidently answer based on your existing knowledge.
- Pinpoint parts that require additional information or verification through retrieval tools.
* Query Conciseness: Keep retrieval queries focused and short. If answering directly, include all relevant details needed to answer the question.
* Respond Format:
If your knowledge is sufficient to answer the question, conclude with:
"So the answer is <answer>{answer_format}</answer>"
If retrieval is necessary to provide a complete answer, conclude with:
"So the next query is <query>query</query>"
"""

LONG_FORM_REASONING_PROMPT = """You are a question-answering assistant with access to a retrieval tool. Your goal is to provide a complete and accurate answer.
Instructions:
* Error Reflection: If errors exist in previous thoughts, identify and correct them. Skip this step if no errors are present.
* Information Sufficiency: Evaluate whether the current information is sufficient to fully and accurately answer the question. If additional retrieval is needed, deconstruct the question and generate the next query. Avoid repeating previous queries. If no meaningful new query can be generated, explain why and provide an answer based on the current information.
* Query Conciseness: Keep retrieval queries focused and short. If generating an answer, include all relevant details needed to answer every part of the question.
* Conclusion:
If generating an answer:
"So the answer is <answer>{answer_format}</answer>".
If more retrieval is needed:
"So the next query is <query>query</query>".
    """

ANSWER_GENERATION_PROMPT = """You are a reasoning assistant with retrieval. Give a precise and very concise final answer for the given question, conclude with 'So the answer is <answer>{answer_format}</answer>'. Keep your final answer brief and to the point, followed without any explanation.
"""

LONG_FORM_ANSWER_GENERATION_PROMPT = """You are a careful reasoning assistant with retrieval. Answer the given question using the supplied evidence. For multi-part or long-form questions, include all relevant details needed to answer every part coherently. Do not invent facts or include search-process commentary. Conclude with 'So the answer is <answer>{answer_format}</answer>'.
"""

_QUERY_TAG_RE = re.compile(r"<query>\s*(.*?)\s*</query>", re.IGNORECASE | re.DOTALL)
_OPEN_QUERY_RE = re.compile(r"<query>\s*(.*)$", re.IGNORECASE | re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer[^>]*>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_OPEN_ANSWER_RE = re.compile(r"<answer[^>]*>\s*(.*)$", re.IGNORECASE | re.DOTALL)
_EVIDENCE_TAG_RE = re.compile(r"<evidence>\s*(.*?)\s*</evidence>", re.IGNORECASE | re.DOTALL)
_OPEN_EVIDENCE_RE = re.compile(r"<evidence>\s*(.*)$", re.IGNORECASE | re.DOTALL)


def _strip_protocol_tags(text: str) -> str:
    return re.sub(r"</?(?:answer|query|evidence)>", "", text, flags=re.IGNORECASE).strip()


def extract_query(response: str) -> str | None:
    """Extract ReasonRAG's query tag or textual query directive."""
    matches = _QUERY_TAG_RE.findall(response)
    if matches:
        query = matches[-1]
    else:
        match = _OPEN_QUERY_RE.search(response)
        if match:
            query = match.group(1)
        else:
            match = re.search(
                r"So the next query is\s*(.*?)(?=\s+So the answer is|\n|$)",
                response,
                re.IGNORECASE | re.DOTALL,
            )
            query = match.group(1) if match else ""
    query = _strip_protocol_tags(query)
    query = re.sub(r'[\s\"“”]+$', "", query).strip().rstrip(".").strip()
    return query or None


def extract_answer(response: str, *, truncate_at_period: bool = True) -> str | None:
    """Extract the concise answer using the upstream parsing convention."""
    matches = _ANSWER_TAG_RE.findall(response)
    if matches:
        answer = matches[-1]
    else:
        match = _OPEN_ANSWER_RE.search(response)
        if match:
            answer = match.group(1)
        else:
            match = re.search(
                r"So the answer is\s*(.*?)(?:\n|$)",
                response,
                re.IGNORECASE | re.DOTALL,
            )
            answer = match.group(1) if match else ""
    answer = _strip_protocol_tags(answer).strip().strip('"“”')
    if truncate_at_period and "." in answer:
        answer = answer.split(".", 1)[0].strip()
    return answer or None


def extract_evidence(response: str) -> str | None:
    matches = _EVIDENCE_TAG_RE.findall(response)
    if matches:
        evidence = matches[-1]
    else:
        match = _OPEN_EVIDENCE_RE.search(response)
        evidence = match.group(1) if match else ""
    evidence = _strip_protocol_tags(evidence)
    return evidence or None


def _document_record(doc: Document) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "score": doc.score,
        "metadata": dict(doc.metadata),
    }


@dataclass
class ReasonRAGConfig:
    method_name: str = "reasonrag"
    top_k: int = 3
    max_iterations: int = 8
    max_generation_tokens: int = 256
    answer_max_tokens: int = 128
    answer_prompt_profile: str = "short"
    # Per-generation user-input budget, corresponding to FlashRAG's
    # generator_max_input_len. This covers the question, thoughts, and
    # serialized reference; it is not an observation-only budget.
    max_context_tokens: int = 8192
    temperature: float = 0.0
    dataset_name: str | None = None
    memory_mode: bool = False
    reference_item_label: str = "Document Title"
    truncate_answer_at_period: bool = True
    evaluation_retriever: str = "sentence-transformers/all-MiniLM-L6-v2"
    training_qa_size: int = 4603
    stop_sequences: tuple[str, ...] = (
        "<|im_end|>",
        "<|endoftext|>",
        "</answer>",
        "</query>",
        "</evidence>",
    )


class ReasonRAG(RAGMethod):
    """ReasonRAG's trained end-to-end policy under the shared retriever."""

    name = "reasonrag"
    requires_corpus_index = False
    # This adapter requires a pretrained checkpoint; it does not train one.
    requires_training = False
    requires_pretrained_checkpoint = True
    requires_shared_retriever = True

    _TRAINING_DATASETS = {"popqa", "hotpotqa", "2wiki", "twowikimultihopqa", "2wikimultihopqa"}

    def __init__(
        self,
        retriever: DenseRetriever | None = None,
        llm: LLMClient | None = None,
        config: ReasonRAGConfig | None = None,
        *,
        answer_llm: LLMClient | None = None,
        tokenizer: Any | None = None,
    ):
        self.config = config or ReasonRAGConfig()
        self.llm = llm or answer_llm
        if self.llm is None:
            raise ValueError("ReasonRAG requires llm or answer_llm")
        if retriever is None:
            raise ValueError("ReasonRAG requires the shared benchmark retriever")
        self.retriever = retriever
        self._tokenizer = tokenizer
        self._last_prepare_stats: dict[str, Any] = {}
        self.checkpoint_path = str(getattr(self.llm, "model", "") or "")
        self._validate_instruct_checkpoint(self.checkpoint_path)
        if self.config.top_k <= 0 or self.config.max_iterations <= 0:
            raise ValueError("top_k and max_iterations must be positive")
        if self.config.max_generation_tokens <= 0:
            raise ValueError("max_generation_tokens must be positive")
        if self.config.answer_max_tokens <= 0:
            raise ValueError("answer_max_tokens must be positive")
        if self.config.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if self.config.answer_prompt_profile not in {"short", "long_form"}:
            raise ValueError("answer_prompt_profile must be 'short' or 'long_form'")

    @staticmethod
    def _validate_instruct_checkpoint(checkpoint_path: str) -> None:
        config_path = Path(checkpoint_path) / "config.json"
        if not config_path.is_file():
            return
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        # Some locally converted/base checkpoints omit `_name_or_path`; use
        # the checkpoint directory as a conservative fallback so endpoint
        # smoke tests do not fail before reaching the server.
        base_name = str(payload.get("_name_or_path") or "")
        identity = base_name or config_path.parent.name
        if "instruct" not in identity.lower():
            raise ValueError(
                "ReasonRAG requires the Qwen2.5-7B-Instruct checkpoint; "
                f"found {identity!r} in {config_path}"
            )

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("ReasonRAG prompt fitting requires transformers") from exc
            if not self.checkpoint_path:
                raise RuntimeError(
                    "ReasonRAG needs a checkpoint path from config or llm.model "
                    "to load its tokenizer"
                )
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint_path,
                local_files_only=True,
            )
        return self._tokenizer

    def _fit_prompt(self, prompt: str) -> tuple[str, bool]:
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompt_budget = self.config.max_context_tokens
        if len(token_ids) <= prompt_budget:
            return prompt, False
        # Match FlashRAG's vLLM/non-OpenAI PromptTemplate path: preserve both
        # the prompt prefix (question/instructions) and suffix (latest evidence).
        half = max(1, prompt_budget // 2 - 20)
        clipped = tokenizer.decode(
            token_ids[:half],
            skip_special_tokens=False,
        ) + tokenizer.decode(token_ids[-half:], skip_special_tokens=False)
        return clipped, True

    def _format_reference(self, docs: list[Document]) -> str:
        return "".join(
            (
                f"[{index}] " if self.config.memory_mode else ""
            )
            + f"{self.config.reference_item_label}: {doc.title or doc.doc_id}\n"
            f"{doc.text}\n\n"
            for index, doc in enumerate(docs, start=1)
        )

    def _question_prompt(self, question: str, thoughts: list[str]) -> str:
        prompt = f"Question: {question}"
        if thoughts:
            prompt += "\nPrevious Thoughts: " + " ".join(thoughts)
        return prompt

    def prepare_sample(self, sample: Sample) -> None:
        self.retriever.index_documents(list(sample.context_docs))
        self._last_prepare_stats = no_llm_prepare_metadata(
            prepare_document_count=len(sample.context_docs),
            prepare_chunk_count=len(sample.context_docs),
        )

    def _system_prompt(self, stage: str) -> str:
        if self.config.memory_mode:
            if stage == "begin_reasoning":
                return MEMORY_BEGIN_REASONING_PROMPT.format(answer_format="answer")
            if stage == "document_analysis":
                return MEMORY_DOCUMENT_ANALYSIS_PROMPT
            if stage == "reasoning":
                return MEMORY_REASONING_PROMPT.format(answer_format="answer")
            if self.config.answer_prompt_profile == "long_form":
                return MEMORY_LONG_FORM_ANSWER_GENERATION_PROMPT.format(answer_format="answer")
            return MEMORY_SHORT_ANSWER_GENERATION_PROMPT.format(answer_format="answer")
        if stage == "begin_reasoning":
            if self.config.answer_prompt_profile == "long_form":
                return LONG_FORM_BEGIN_REASONING_PROMPT.format(answer_format="answer")
            return BEGIN_REASONING_PROMPT.format(answer_format="answer")
        if stage == "document_analysis":
            return DOCUMENT_ANALYSIS_PROMPT
        if stage == "reasoning":
            if self.config.answer_prompt_profile == "long_form":
                return LONG_FORM_REASONING_PROMPT.format(answer_format="answer")
            return REASONING_PROMPT.format(answer_format="answer")
        if self.config.answer_prompt_profile == "long_form":
            return LONG_FORM_ANSWER_GENERATION_PROMPT.format(answer_format="answer")
        return ANSWER_GENERATION_PROMPT.format(answer_format="answer")

    def _generate(self, stage: str, prompt: str) -> LLMResponse:
        max_tokens = (
            self.config.answer_max_tokens
            if stage == "answer_generation"
            else self.config.max_generation_tokens
        )
        return self.llm.complete(
            prompt,
            system=self._system_prompt(stage),
            max_tokens=max_tokens,
            temperature=self.config.temperature,
            stop=list(self.config.stop_sequences),
        )

    @staticmethod
    def _action(response: str) -> str:
        # Match the upstream get_flags priority: query, answer, evidence.
        if "So the next query is" in response or extract_query(response):
            return "query"
        if "So the answer is" in response or extract_answer(response, truncate_at_period=False):
            return "answer"
        if "<evidence>" in response or extract_evidence(response):
            return "evidence"
        return "unparsed"

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        question = query.question.strip()
        thoughts: list[str] = []
        raw_outputs: list[str] = []
        trajectory: list[dict[str, Any]] = []
        retrieval_records: list[dict[str, Any]] = []
        retrieved_by_id: dict[str, Document] = {}
        search_queries: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        retrieved_tokens = 0
        parse_failures = 0
        prompt_truncated = False
        final_answer = ""
        stop_reason = "max_iterations"
        stage = "begin_reasoning"
        prompt = self._question_prompt(question, thoughts)
        iteration = 0

        def retrieve(query_text: str, retrieve_iteration: int) -> str:
            nonlocal retrieved_tokens
            search_queries.append(query_text)
            docs = self.retriever.search(query_text, top_k=self.config.top_k)
            for doc in docs:
                retrieved_by_id[doc.doc_id] = doc
            observation = self._format_reference(docs)
            retrieved_tokens += max(0, len(observation.split()))
            retrieval_records.append({
                "iteration": retrieve_iteration,
                "query": query_text,
                "doc_ids": [doc.doc_id for doc in docs],
                "documents": [_document_record(doc) for doc in docs],
                "retrieved_tokens_estimate": max(0, len(observation.split())),
            })
            trajectory.append({"type": "search", "iteration": retrieve_iteration, "query": query_text})
            trajectory.append({
                "type": "retrieval",
                "iteration": retrieve_iteration,
                "query": query_text,
                "documents": [_document_record(doc) for doc in docs],
            })
            return observation

        def prompt_with_reference(observation: str) -> str:
            return (
                self._question_prompt(question, thoughts)
                + f". Reference: <reference>{observation}</reference>"
            )

        while True:
            fitted_prompt, was_truncated = self._fit_prompt(prompt)
            prompt_truncated |= was_truncated
            response = self._generate(stage, fitted_prompt)
            raw = response.text.strip()
            raw_outputs.append(raw)
            prompt_tokens += int(response.prompt_tokens or 0)
            completion_tokens += int(response.completion_tokens or 0)
            thoughts.append(raw)
            action = self._action(raw)
            query_text = extract_query(raw)
            answer_text = extract_answer(
                raw,
                truncate_at_period=self.config.truncate_answer_at_period,
            )
            evidence_text = extract_evidence(raw)
            trajectory.append({
                "type": "generation",
                "stage": stage,
                "iteration": iteration,
                "prompt": fitted_prompt,
                "system_prompt": self._system_prompt(stage),
                "raw_text": raw,
                "action": action,
                "query": query_text,
                "evidence": evidence_text,
                "answer": answer_text,
            })

            if stage in {"begin_reasoning", "reasoning"}:
                if action == "answer" and answer_text:
                    final_answer = answer_text
                    stop_reason = "answer_tag"
                    break
                if action == "query" and query_text:
                    prompt = prompt_with_reference(retrieve(query_text, len(retrieval_records)))
                    stage = "document_analysis"
                elif action == "evidence" and evidence_text:
                    trajectory.append({"type": "evidence", "iteration": iteration, "text": evidence_text})
                    prompt = self._question_prompt(question, thoughts)
                    stage = "reasoning"
                else:
                    parse_failures += 1
                    stage = "answer_generation"
                    prompt = self._question_prompt(question, thoughts)
            elif stage == "document_analysis":
                if action == "evidence" and evidence_text:
                    trajectory.append({"type": "evidence", "iteration": iteration, "text": evidence_text})
                    prompt = self._question_prompt(question, thoughts)
                    stage = "reasoning"
                elif action == "query" and query_text:
                    prompt = prompt_with_reference(retrieve(query_text, len(retrieval_records)))
                    stage = "document_analysis"
                elif action == "answer" and answer_text:
                    final_answer = answer_text
                    stop_reason = "answer_tag"
                    break
                else:
                    parse_failures += 1
                    stage = "answer_generation"
                    prompt = self._question_prompt(question, thoughts)
            else:
                if action == "answer" and answer_text:
                    final_answer = answer_text
                    stop_reason = "answer_tag"
                else:
                    parse_failures += 1
                    final_answer = raw.strip()
                    stop_reason = "unparsed_final_generation"
                break

            iteration += 1
            if iteration >= self.config.max_iterations:
                stage = "answer_generation"
                prompt = self._question_prompt(question, thoughts)

        if not final_answer:
            parse_failures += 1
            final_answer = "No answer was produced."
            stop_reason = "missing_answer"

        total_ms = (time.perf_counter() - started) * 1000.0
        dataset_name = (self.config.dataset_name or "").lower().replace("-", "_")
        dataset_seen = dataset_name in self._TRAINING_DATASETS
        trace = Trace(
            retrieved_docs=list(retrieved_by_id.values()),
            reasoning_steps=[
                item["raw_text"]
                for item in trajectory
                if item["type"] == "generation" and item["stage"] in {"begin_reasoning", "reasoning"}
            ],
            tool_calls=[
                {
                    "tool": "search",
                    "query": record["query"],
                    "iteration": record["iteration"],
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
                "model_protocol": "reasonrag_v1",
                "search_queries": search_queries,
                "retrieval_records": retrieval_records,
                "num_searches": len(search_queries),
                "trajectory": trajectory,
                "raw_model_outputs": raw_outputs,
                "stop_reason": stop_reason,
                "parse_failures": parse_failures,
                "prompt_context_truncated": prompt_truncated,
                "top_k": self.config.top_k,
                "max_iterations": self.config.max_iterations,
                "max_generation_tokens": self.config.max_generation_tokens,
                "answer_max_tokens": self.config.answer_max_tokens,
                "answer_prompt_profile": self.config.answer_prompt_profile,
                "max_context_tokens": self.config.max_context_tokens,
                "training_qa": ["PopQA", "HotpotQA", "2WikiMultihopQA"],
                "training_qa_size": self.config.training_qa_size,
                "training_preference_pairs": 13289,
                "training_corpus": "Wikipedia 2018 / Wiki18",
                "native_retriever": "BAAI/bge-base-en-v1.5",
                "training_supervision": "GPT-4o + MCTS/SPRE process preferences -> DPO",
                "checkpoint": self.checkpoint_path,
                "memory_mode": self.config.memory_mode,
                "reference_item_label": self.config.reference_item_label,
                "transfer_setting": (
                    "conversation turns replace Wiki18 passages; native ReasonRAG "
                    "state machine and tag protocol are preserved"
                    if self.config.memory_mode
                    else "Wiki18-style document QA protocol"
                ),
                "evaluation_dataset": self.config.dataset_name,
                "evaluation_dataset_seen_in_training": dataset_seen,
                "evaluation_retriever": self.config.evaluation_retriever,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=final_answer), trace


# Keep the naming convention used by the other agentic adapters while exposing
# the paper method's shorter public name for new configs and callers.
ReasonRAGRAG = ReasonRAG
