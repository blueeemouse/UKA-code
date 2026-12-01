"""Infrastructure adapter for the unmodified official DRAG implementation."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
import types
from pathlib import Path

import torch
from openai import OpenAI
from transformers import AutoModel, AutoTokenizer

from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Trace


def load_official(repo):
    # Avoid model/__init__.py eagerly importing unrelated baseline implementations.
    package_name = "_ragbench_official_drag"
    package = types.ModuleType(package_name)
    package.__path__ = [str(Path(repo) / "model")]
    sys.modules[package_name] = package
    path = Path(repo) / "model/drag.py"
    spec = importlib.util.spec_from_file_location(package_name + ".drag", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DebateAugmentedRAG


class EndpointGenerator:
    def __init__(self, base_url, model):
        self.client = OpenAI(base_url=base_url, api_key="local", timeout=180, max_retries=0)
        self.model = model
        self.calls = []

    def generate(self, input_prompt):
        # Already formatted by the real FlashRAG PromptTemplate. Do not re-template.
        response = self.client.completions.create(
            model=self.model, prompt=input_prompt, temperature=0, max_tokens=256,
            seed=2024,
        )
        self.calls.append({"prompt": input_prompt, "output": response.choices[0].text,
                           "finish_reason": response.choices[0].finish_reason,
                           "usage": response.usage.model_dump()})
        return [response.choices[0].text]


class LocalE5Retriever:
    """E5 mean pooling + normalization + exact inner product over sample context.

    CPU float32 avoids allocating another GPU model. Query length 128 matches
    the official config; passage length 180 matches FlashRAG index-builder default.
    """
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
        self.calls = []

    @torch.inference_mode()
    def encode(self, texts, is_query):
        prefix = "query: " if is_query else "passage: "
        inputs = self.tokenizer([prefix + t for t in texts], padding=True,
                                truncation=True, max_length=128 if is_query else 180,
                                return_tensors="pt")
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"]
        pooled = hidden.masked_fill(~mask[..., None].bool(), 0.0).sum(1) / mask.sum(1)[:, None]
        return torch.nn.functional.normalize(pooled, dim=-1)

    def prepare(self, docs):
        self.docs = docs
        self.contents = [(d.title or d.doc_id) + "\n" + d.text for d in docs]
        if not self.contents:
            raise ValueError("HotpotQA sample contains no context documents")
        self.embeddings = self.encode(self.contents, False)
        self.calls = []

    def search(self, query):
        scores = (self.encode([query], True) @ self.embeddings.T)[0]
        indices = torch.argsort(scores, descending=True, stable=True)[:3].tolist()
        results = [{"id": self.docs[i].doc_id, "contents": self.contents[i],
                    "score": float(scores[i])} for i in indices]
        self.calls.append({"query": query, "results": results})
        return results


class OfficialDRAG(RAGMethod):
    name = "drag_official"
    requires_corpus_index = False

    def __init__(self, repo, base_url, model, embedding_model,
                 max_query_debate_rounds=3, max_answer_debate_rounds=3):
        import yaml
        from flashrag.prompt import PromptTemplate

        repo = Path(repo).resolve()
        config = yaml.safe_load((repo / "config/base_config.yaml").read_text())
        config.update(dataset_name="HotpotQA", device="cpu", metrics=[],
                      save_metric_score=False, save_intermediate_data=False,
                      generator_model_path=model, generator_model=model)
        self.generator = EndpointGenerator(base_url, model)
        self.retriever = LocalE5Retriever(embedding_model)
        self.pipeline = load_official(repo)(
            config, prompt_template=PromptTemplate(config),
            generator=self.generator, retriever=self.retriever,
            max_query_debate_rounds=max_query_debate_rounds,
            max_answer_debate_rounds=max_answer_debate_rounds,
        )
        self.provenance = {
            "repo": str(repo), "source_sha256": {
                name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                for name in ["model/drag.py", "model/utils.py", "config/base_config.yaml"]},
            "base_url": base_url, "model": model, "embedding_model": str(embedding_model),
            "retrieval_scope": "HotpotQA distractor question-local context",
            "retrieval_topk": 3, "query_rounds_max": max_query_debate_rounds,
            "answer_rounds": max_answer_debate_rounds,
            "max_tokens": 256, "generator_max_input_len": 4096,
            "retrieval_dtype": "float32", "retrieval_device": "cpu",
            "query_max_length": 128, "passage_max_length": 180,
        }

    def prepare_sample(self, sample):
        self.started = time.perf_counter()
        self.sample = sample
        self.retriever.prepare(sample.context_docs)
        self.generator.calls = []

    def answer(self, query):
        from flashrag.dataset.dataset import Item

        # Ground truth is deliberately not passed into the method.
        item = Item({"id": query.qid, "question": query.question})
        self.pipeline.run([item], do_eval=False)
        if not item.pred.strip():
            raise RuntimeError("DRAG produced an empty final answer")
        usage = {key: sum(c["usage"].get(key, 0) for c in self.generator.calls)
                 for key in ["prompt_tokens", "completion_tokens", "total_tokens"]}
        ids = {r["id"] for c in self.retriever.calls for r in c["results"]}
        return Answer(item.pred), Trace(
            retrieved_docs=[d for d in self.sample.context_docs if d.doc_id in ids],
            raw_completion=item.pred, token_usage=usage,
            latency_ms=(time.perf_counter() - self.started) * 1000,
            extra={"provenance": self.provenance, "official_output": item.output,
                   "generation_calls": self.generator.calls,
                   "retrieval_calls": self.retriever.calls},
        )
