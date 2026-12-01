"""IRCoT algorithm port from StonyBrookNLP/ircot, with local Qwen transport.

Author sources/commit/license live in vendor/ircot. BM25 backend and evidence
scope are explicit; the local BM25 implementation is not exact Elasticsearch.
Historical dense PR2 lives in ircot_legacy.py and is never relabelled as this run.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
if (ROOT/'.reference_deps').is_dir():
    sys.path.insert(0, str(ROOT/'.reference_deps'))
from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from .ircot_source_helpers import remove_reasoning_sentences, remove_wh_words, is_para_closely_matching, para_to_text

SOURCE = ROOT/'vendor/ircot'
ANSWER_PATTERN = re.compile(r'.* answer is:? (.*)\.?', re.IGNORECASE)

class LocalChatTokenizer:
    """Count the actual local model chat template without loading model weights."""
    def __init__(self, model_path):
        from tokenizers import Tokenizer
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        path = Path(model_path)
        self.tokenizer = Tokenizer.from_file(str(path/'tokenizer.json'))
        config = json.loads((path/'tokenizer_config.json').read_text())
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(config['chat_template'])
        self.special = {k:config.get(k,'') for k in ['bos_token','eos_token']}
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        text = self.template.render(messages=messages,add_generation_prompt=add_generation_prompt,tools=None,**self.special)
        return self.tokenizer.encode(text,add_special_tokens=False).ids if tokenize else text
    def encode(self, text):
        return self.tokenizer.encode(text,add_special_tokens=False).ids

@dataclass
class IRCoTConfig:
    method_name: str = 'ircot_reference'
    top_k: int = 6
    max_steps: int = 10
    max_context_docs: int = 15
    max_tokens_per_step: int = 300
    max_answer_tokens: int = 300
    temperature: float = 0.0
    prompt_dataset: str = 'hotpotqa'
    prompt_set: str = '1'
    distractor_count: int = 2
    reader: str = 'cot'
    model_context_tokens: int = 8000
    tokenizer_model: str = '/raid5/zhiyangli/model/Qwen2.5-7B-Instruct'
    excluded_qids: tuple[str, ...] = ()
    chunk_mode: str = 'paragraph'
    spacy_model: str = 'en_core_web_sm'

class IRCoTRAG(RAGMethod):
    name = 'ircot_reference'
    requires_corpus_index = False
    def __init__(self, retriever, llm, config=None, *, sentence_splitter=None, tokenizer=None):
        self.config = config or IRCoTConfig()
        c = self.config
        if c.chunk_mode != 'paragraph':
            raise ValueError('Reference IRCoT operates on paragraphs')
        if min(c.top_k,c.max_steps,c.max_context_docs) <= 0:
            raise ValueError('Retrieval/step budgets must be positive')
        if c.reader not in ('cot','direct'):
            raise ValueError('reader must be cot or direct')
        self.retriever, self.llm = retriever, llm
        if sentence_splitter is None:
            import spacy
            # Same parser-backed sentence segmentation as the author, no regex fallback.
            import importlib
            package = importlib.import_module(c.spacy_model)
            nlp = package.load()
            sentence_splitter = lambda text: [s.text for s in nlp(text).sents]
        self.sentence_splitter = sentence_splitter
        if tokenizer is None:
            tokenizer = LocalChatTokenizer(c.tokenizer_model)
        self.tokenizer = tokenizer
        self.cot_examples = self._examples('cot')
        self.qa_examples = self._examples(c.reader)
        self.prepare_latency_ms = 0.0

    def _examples(self, kind):
        c = self.config
        sets = json.loads((SOURCE/'prompt_sets.json').read_text())
        if c.prompt_dataset not in ('hotpotqa','2wikimultihopqa'):
            raise ValueError('Choose an explicitly supported author prompt dataset')
        ids = sets[c.prompt_dataset][c.prompt_set]
        path = SOURCE/'prompts'/c.prompt_dataset/f'gold_with_{c.distractor_count}_distractors_context_{kind}_qa_codex.txt'
        pieces = re.split(r'^# METADATA: (.+)\n',path.read_text(),flags=re.M)
        examples = {json.loads(pieces[i])['qid']:pieces[i+1].strip() for i in range(1,len(pieces),2)}
        selected = [(qid,examples[qid]) for qid in ids if qid not in c.excluded_qids]
        if not selected:
            raise ValueError('No non-evaluation author demonstrations remain')
        return selected

    def _prompt(self, examples, context, question, reasoning=''):
        test = context+'\n\n'+f'Q: {question}\nA: {reasoning}'
        chosen = list(examples)
        reserve = max(self.config.max_tokens_per_step,self.config.max_answer_tokens)
        while True:
            text = '\n\n\n'.join([e[1] for e in chosen]+[test]).strip()
            if getattr(self.llm,'prompt_mode','completion') == 'chat':
                tokens = len(self.tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True))
            else:
                tokens = len(self.tokenizer.encode(text))
            if tokens+reserve <= self.config.model_context_tokens:
                return text,[e[0] for e in chosen]
            if not chosen:
                raise ValueError('Evidence alone exceeds context budget; do not silently truncate the question')
            chosen.pop(0)  # Author generator removes first demonstrations to fit actual test context.

    def prepare_sample(self, sample: Sample):
        t = time.perf_counter()
        self.retriever.index_documents(sample.context_docs)
        self.prepare_latency_ms = (time.perf_counter()-t)*1000

    def _merge_docs(self, current, new_docs):
        merged = list(current)
        titles, paras = [d.title or d.doc_id for d in merged],[d.text for d in merged]
        for d in new_docs:
            if len(merged) >= self.config.max_context_docs:
                break
            if len(d.text.split(' ')) > 600:
                continue
            title = d.title or d.doc_id
            if is_para_closely_matching(titles,paras,title,d.text):
                continue
            merged.append(d);titles.append(title);paras.append(d.text)
        return merged

    def _format_context(self, docs):
        return '\n\n'.join(para_to_text(d.title or d.doc_id,d.text,350) for d in docs)

    def answer(self, query: Query):
        c = self.config
        t = time.perf_counter();docs=[];steps=[];rounds=[];calls=[]
        usage={'prompt_tokens':0,'completion_tokens':0};stop='max_steps'
        # Exclude a test qid even for callers that did not register the whole evaluation set.
        cot = [x for x in self.cot_examples if x[0]!=str(query.qid)]
        qa = [x for x in self.qa_examples if x[0]!=str(query.qid)]
        if not cot or not qa:
            raise ValueError('No leakage-free examples remain')
        for i in range(c.max_steps):
            valid = remove_reasoning_sentences(steps)
            retrieval_query = remove_wh_words(valid[-1] if valid else query.question)
            hits = self.retriever.search(retrieval_query,top_k=c.top_k) if retrieval_query.strip() else []
            before = {d.doc_id for d in docs}
            docs = self._merge_docs(docs,hits)
            rounds.append({'step':i+1,'query':retrieval_query,'doc_ids':[d.doc_id for d in hits],
                           'scores':[d.score for d in hits],'new_doc_ids':[d.doc_id for d in docs if d.doc_id not in before],
                           'context_doc_count':len(docs)})
            prompt, demo_ids = self._prompt(cot,self._format_context(docs),query.question,' '.join(steps))
            response = self.llm.complete(prompt,max_tokens=c.max_tokens_per_step,temperature=c.temperature,stop=['\n'])
            for key in usage:usage[key]+=getattr(response,key)
            sentences = self.sentence_splitter(response.text.strip())
            sentence = sentences[0].strip() if sentences else ''
            calls.append({'stage':'reason','prompt':prompt,'demonstration_qids':demo_ids,'raw':response.text})
            if not sentence:
                stop='empty_generation';break
            steps.append(sentence)
            if ANSWER_PATTERN.match(sentence):
                stop='answer_marker';break
        # Author IRCoT-QA reader starts from scratch; no retrieval CoT fed as evidence.
        final_prompt,demo_ids = self._prompt(qa,self._format_context(docs),query.question)
        response = self.llm.complete(final_prompt,max_tokens=c.max_answer_tokens,temperature=c.temperature,stop=['\n'])
        for key in usage:usage[key]+=getattr(response,key)
        raw=response.text.strip();match=ANSWER_PATTERN.match(raw)
        answer=match.group(1) if c.reader=='cot' and match else raw
        if c.reader=='cot' and answer.endswith('.'):answer=answer[:-1]
        calls.append({'stage':'reader','prompt':final_prompt,'demonstration_qids':demo_ids,'raw':raw})
        return Answer(answer),Trace(retrieved_docs=docs,reasoning_steps=steps,tool_calls=rounds,prompt=final_prompt,
            raw_completion=json.dumps(calls,ensure_ascii=False),token_usage=usage,latency_ms=(time.perf_counter()-t)*1000,
            extra={'config':asdict(c),'retriever':getattr(self.retriever,'name',type(self.retriever).__name__),
                   'stop_reason':stop,'prepare_latency_ms':self.prepare_latency_ms,'llm_calls':calls,
                   'upstream_commit':json.loads((SOURCE/'UPSTREAM.json').read_text())['commit']})
