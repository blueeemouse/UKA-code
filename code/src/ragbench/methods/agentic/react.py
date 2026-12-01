"""ReAct-style agent over each sample's local evidence pool.

The original ReAct HotpotQA demo alternates Thought/Action/Observation with
Wikipedia tools.  For this benchmark we keep the same action grammar while
binding Search/Lookup to the documents already attached to each sample.
"""

from __future__ import annotations

import re
import string
import time
from collections import Counter
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


REACT_EXAMPLES = """Question: Guitars for Wounded Warriors is an album that was recorded in the village in which New York county?
Thought 1: I need to find where the album was recorded, then find the county for that village.
Action 1: Search[Guitars for Wounded Warriors]
Observation 1: Guitars for Wounded Warriors is an album. All tracks were recorded at Tarquin's Jungle Room Studios in New Paltz (village), New York.
Thought 2: I need to find what county New Paltz is in.
Action 2: Search[New Paltz]
Observation 2: New Paltz is a village in Ulster County located in the U.S. state of New York.
Thought 3: New Paltz is in Ulster County.
Action 3: Finish[Ulster County]

Question: Which magazine was started first Arthur's Magazine or First for Women?
Thought 1: I need the start dates for both magazines.
Action 1: Search[Arthur's Magazine]
Observation 1: Arthur's Magazine was an American literary periodical published from 1844 to 1846.
Thought 2: Arthur's Magazine started in 1844. I need the start date for First for Women.
Action 2: Search[First for Women]
Observation 2: First for Women is a woman's magazine. The magazine was started in 1989.
Thought 3: 1844 is earlier than 1989.
Action 3: Finish[Arthur's Magazine]

Question: Were Pavel Urysohn and Leonid Levin known for the same type of work?
Thought 1: I need to identify what Pavel Urysohn was known for.
Action 1: Search[Pavel Urysohn]
Observation 1: Pavel Urysohn was a Soviet mathematician known for contributions in topology.
Thought 2: I need to identify what Leonid Levin was known for.
Action 2: Search[Leonid Levin]
Observation 2: Leonid Levin is a Soviet-American mathematician and computer scientist.
Thought 3: Both were mathematicians, so they were known for the same type of work.
Action 3: Finish[yes]
"""

SYSTEM_PROMPT = (
    "You are a ReAct question-answering agent. Alternate concise reasoning with "
    "one tool action. Valid actions are Search[query], Lookup[keyword], and "
    "Finish[answer]. Use only information from observations. When you know the "
    "answer, use Finish with a short answer span."
)

PROMPT_PREFIX = """Use Search, Lookup, and Finish to answer questions.

Search[query] finds the most relevant evidence document.
Lookup[keyword] finds the next sentence containing keyword in the current document.
Finish[answer] ends the task.

{examples}
"""

ACTION_RE = re.compile(r"(Search|Lookup|Finish)\[(.*?)\]", re.IGNORECASE | re.DOTALL)


def _tokens(text: str) -> list[str]:
    table = str.maketrans({c: " " for c in string.punctuation})
    return re.sub(r"\s+", " ", text.lower().translate(table)).strip().split()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _preview(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


@dataclass
class ReActConfig:
    max_steps: int = 6
    max_tokens_per_step: int = 128
    temperature: float = 0.0
    observation_chars: int = 900
    examples: str = REACT_EXAMPLES
    system_prompt: str = SYSTEM_PROMPT


class LocalEvidenceEnv:
    def __init__(self, observation_chars: int = 900):
        self.observation_chars = observation_chars
        self.docs: list[Document] = []
        self.current_doc: Document | None = None
        self.lookup_keyword: str | None = None
        self.lookup_matches: list[str] = []
        self.lookup_idx = 0
        self.tool_calls: list[dict] = []
        self.retrieved: dict[str, Document] = {}

    def reset(self, docs: list[Document]) -> None:
        self.docs = list(docs)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.current_doc = None
        self.lookup_keyword = None
        self.lookup_matches = []
        self.lookup_idx = 0
        self.tool_calls = []
        self.retrieved = {}

    def _score(self, query: str, doc: Document) -> float:
        q_toks = _tokens(query)
        if not q_toks:
            return 0.0
        q_counts = Counter(q_toks)
        title = doc.title or doc.doc_id
        title_text = title.lower()
        text = doc.text.lower()
        score = 0.0
        if query.lower().strip() == title_text.strip():
            score += 10.0
        if query.lower().strip() in title_text:
            score += 5.0
        if query.lower().strip() in text:
            score += 3.0
        doc_counts = Counter(_tokens(f"{title} {doc.text}"))
        overlap = sum((q_counts & doc_counts).values())
        score += overlap / max(len(q_toks), 1)
        return score

    def search(self, query: str) -> str:
        if not self.docs:
            return "No evidence documents are available."
        ranked = sorted(self.docs, key=lambda d: self._score(query, d), reverse=True)
        best = ranked[0]
        best_score = self._score(query, best)
        self.tool_calls.append({"tool": "Search", "query": query, "doc_id": best.doc_id, "score": best_score})
        if best_score <= 0:
            similar = [d.title or d.doc_id for d in ranked[:5]]
            return f"Could not find {query}. Similar: {similar}."
        self.current_doc = best
        self.lookup_keyword = None
        self.lookup_matches = []
        self.lookup_idx = 0
        self.retrieved[best.doc_id] = best
        title = best.title or best.doc_id
        return f"Title: {title}. {_preview(best.text, self.observation_chars)}"

    def lookup(self, keyword: str) -> str:
        if self.current_doc is None:
            return "No current document. Use Search first."
        if keyword != self.lookup_keyword:
            self.lookup_keyword = keyword
            key = keyword.lower()
            self.lookup_matches = [s for s in _sentences(self.current_doc.text) if key in s.lower()]
            self.lookup_idx = 0
        self.tool_calls.append(
            {"tool": "Lookup", "keyword": keyword, "doc_id": self.current_doc.doc_id}
        )
        if self.lookup_idx >= len(self.lookup_matches):
            return "No more results."
        sent = self.lookup_matches[self.lookup_idx]
        self.lookup_idx += 1
        return f"(Result {self.lookup_idx} / {len(self.lookup_matches)}) {_preview(sent, self.observation_chars)}"

    def step(self, tool: str, argument: str) -> tuple[str, bool, str | None]:
        tool_norm = tool.lower()
        if tool_norm == "search":
            return self.search(argument), False, None
        if tool_norm == "lookup":
            return self.lookup(argument), False, None
        if tool_norm == "finish":
            self.tool_calls.append({"tool": "Finish", "answer": argument})
            return "Episode finished.", True, argument.strip()
        return f"Invalid action: {tool}[{argument}]", False, None

    def retrieved_docs(self) -> list[Document]:
        return list(self.retrieved.values())


class ReActRAG(RAGMethod):
    name = "react"
    requires_corpus_index = False

    def __init__(self, llm: LLMClient, config: ReActConfig | None = None):
        self.llm = llm
        self.config = config or ReActConfig()
        self.env = LocalEvidenceEnv(observation_chars=self.config.observation_chars)

    def prepare_sample(self, sample: Sample) -> None:
        self.env.reset(sample.context_docs)

    def _base_prompt(self, question: str) -> str:
        return PROMPT_PREFIX.format(examples=self.config.examples) + f"Question: {question}\n"

    @staticmethod
    def _parse_action(text: str) -> tuple[str, str] | None:
        match = ACTION_RE.search(text)
        if not match:
            return None
        return match.group(1), match.group(2).strip()

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        self.env.reset_episode()
        t0 = time.perf_counter()
        prompt = self._base_prompt(query.question)
        reasoning_steps: list[str] = []
        raw_steps: list[str] = []
        answer = ""
        prompt_tokens = 0
        completion_tokens = 0
        parse_failures = 0

        for step_idx in range(1, self.config.max_steps + 1):
            step_prompt = prompt + f"Thought {step_idx}:"
            resp = self.llm.complete(
                step_prompt,
                system=self.config.system_prompt,
                max_tokens=self.config.max_tokens_per_step,
                temperature=self.config.temperature,
                stop=[f"\nObservation {step_idx}:"],
            )
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            raw = resp.text.strip()
            raw_steps.append(raw)

            action = self._parse_action(raw)
            if action is None:
                parse_failures += 1
                repair_prompt = (
                    step_prompt
                    + raw
                    + f"\nAction {step_idx}:"
                    + "\nReturn exactly one action using Search[...], Lookup[...], or Finish[...]."
                )
                repair = self.llm.complete(
                    repair_prompt,
                    system=self.config.system_prompt,
                    max_tokens=64,
                    temperature=0.0,
                    stop=["\n"],
                )
                prompt_tokens += repair.prompt_tokens
                completion_tokens += repair.completion_tokens
                raw = (raw + "\n" + repair.text.strip()).strip()
                raw_steps[-1] = raw
                action = self._parse_action(raw)

            if action is None:
                observation = "Invalid action. Use Search[...], Lookup[...], or Finish[...]."
                prompt += f"Thought {step_idx}: {raw}\nObservation {step_idx}: {observation}\n"
                continue

            tool, argument = action
            before_action = raw.split(action[0] + "[", 1)[0].strip()
            if before_action:
                reasoning_steps.append(before_action)
            observation, done, maybe_answer = self.env.step(tool, argument)
            prompt += f"Thought {step_idx}: {raw}\nObservation {step_idx}: {observation}\n"
            if done:
                answer = maybe_answer or ""
                break

        if not answer:
            final_prompt = (
                prompt
                + "\nBased on the observations above, provide only the final short answer."
            )
            final = self.llm.complete(
                final_prompt,
                system="You answer with only a short answer span.",
                max_tokens=64,
                temperature=0.0,
            )
            prompt_tokens += final.prompt_tokens
            completion_tokens += final.completion_tokens
            answer = final.text.strip()
            raw_steps.append("Final fallback: " + answer)

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=self.env.retrieved_docs(),
            reasoning_steps=reasoning_steps,
            tool_calls=[dict(call) for call in self.env.tool_calls],
            prompt=prompt,
            raw_completion="\n\n".join(raw_steps),
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "max_steps": self.config.max_steps,
                "parse_failures": parse_failures,
            },
        )
        return Answer(text=answer), trace
