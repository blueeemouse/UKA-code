"""Original InstructRAG ICL prompt formatting with HotpotQA/API adapters."""
from __future__ import annotations
import copy, hashlib, importlib.util, json, re, sys, time
from pathlib import Path
import bm25s
from openai import OpenAI
from transformers import AutoTokenizer
from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Trace


FINAL_ANSWER_INSTRUCTION = (
    "\n\nAfter your brief explanation, end with exactly one line in this format:\n"
    "Final answer: <short answer>\n"
    "The short answer must contain only the answer entity, date, number, or a concise phrase, "
    "without explanation or restating the question. For yes/no questions, use only yes or no. "
    "Do not write anything after this final line."
)


def extract_final_answer(output):
    match = re.search(r"(?:^|\s)(?:\*\*)?Final answer:(?:\*\*)?[ \t]*(\S.*)\Z", output.strip(), re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    # Some responses use an explicit short-answer label before their explanation.
    match = re.search(r"(?:^|\n)[ \t]*(?:The )?short answer is:[ \t]*(\S[^\r\n]*)", output, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def source_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    previous=sys.dont_write_bytecode
    sys.dont_write_bytecode=True
    try:spec.loader.exec_module(module)
    finally:sys.dont_write_bytecode=previous
    return module


class InstructRAGICL(RAGMethod):
    name='instructrag_icl'
    requires_corpus_index=False

    def __init__(self,repo,demos_path,base_url,model,answer_format="raw"):
        if answer_format not in {"raw", "final"}:raise ValueError(answer_format)
        self.answer_format=answer_format
        self.repo=Path(repo).resolve()
        src=self.repo/'src'
        # Load the author's prompt code and helpers without importing vLLM/training.
        source_module('log_utils',src/'log_utils.py')
        source_module('common_utils',src/'common_utils.py')
        self.data_utils=source_module('_instructrag_data_utils',src/'data_utils.py')
        self.native_metrics=source_module('_instructrag_metrics',src/'metrics.py')
        self.prompt_dict=json.loads((src/'rag.json').read_text())
        self.demos=json.loads(Path(demos_path).read_text())
        if not self.demos or any(not d.get('rationale') for d in self.demos):
            raise ValueError('Original rationale demonstrations are required')
        self.tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
        self.tokenizer.model_max_length=4096
        # Adapt chat delimiters; optional final-answer formatting leaves demonstrations intact.
        self.prompt_dict['user_prefix']='<|im_start|>user\n'
        self.prompt_dict['assistant_prefix']='<|im_end|>\n<|im_start|>assistant\n'
        if answer_format == 'final':
            self.prompt_dict['query_prompt'] += FINAL_ANSWER_INSTRUCTION
        self.client=OpenAI(base_url=base_url,api_key='local',timeout=180,max_retries=0)
        self.model=model
        self.provenance=dict(repo=str(self.repo),variant='InstructRAG-ICL',
            source_sha256={str(p.relative_to(self.repo)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [src/'data_utils.py',src/'rag.json',src/'inference.py',src/'metrics.py']},
            demos_path=str(Path(demos_path).resolve()),demos_sha256=hashlib.sha256(Path(demos_path).read_bytes()).hexdigest(),
            demos_source='author dataset/2WikiMultiHopQA/demos.json',demo_count=len(self.demos),
            base_url=base_url,model=model,n_docs=5,temperature=0,seed=42,
            max_model_len=4096,max_generation_tokens=4096,
            retrieval='question-local BM25S 0.2.0 defaults; original 2Wiki uses BM25',
            adaptations=['HotpotQA distractor contexts','cross-dataset original 2Wiki demos',
                         'Qwen model/chat delimiters instead of Llama3','vLLM completion endpoint'],
            prediction_format='raw rationale; no answer extraction')
        if answer_format == 'final':
            self.provenance.update(prediction_format='final answer line; full rationale in trace',
                answer_format_instruction=FINAL_ANSWER_INSTRUCTION,answer_parser='explicit final Final answer: field; optional markdown/inline marker; full suffix, no semantic rewriting')
            self.provenance['adaptations'].append('user-authorized final short-answer format')

    def prepare_sample(self,sample):
        self.started=time.perf_counter()
        self.sample=sample
        if sample.question.strip().lower() in {d['question'].strip().lower() for d in self.demos}:
            raise ValueError('Evaluation question overlaps with a demonstration')
        docs=sample.context_docs
        if len(docs)<2:raise ValueError('Original build_contexts expects at least two documents')
        texts=[(d.title or d.doc_id)+' '+d.text for d in docs]
        retriever=bm25s.BM25()
        retriever.index(bm25s.tokenize(texts,show_progress=False),show_progress=False)
        indices,scores=retriever.retrieve(bm25s.tokenize([sample.question],show_progress=False),
            k=min(5,len(docs)),show_progress=False)
        self.selected=[docs[int(i)] for i in indices[0]]
        self.example={'question':sample.question,'ctxs':[
            {'title':d.title or d.doc_id,'text':d.text,'score':float(score)}
            for d,score in zip(self.selected,scores[0])]}

    def format_reader_prompt(self):
        return self.data_utils.format_prompt_with_data_list(
            data_list=[copy.deepcopy(self.example)],dataset_name='2WikiMultiHopQA',
            prompt_dict=self.prompt_dict,tokenizer=self.tokenizer,n_docs=5,
            demos=self.demos,do_rationale_generation=False)[0]

    def answer(self,query):
        return self.generate_from_prompt(query, self.format_reader_prompt())

    def generate_from_prompt(self,query,prompt):
        prompt_tokens=len(self.tokenizer.encode(prompt,add_special_tokens=False))
        # Match the original 4096 total context budget; never silently drop demos.
        if prompt_tokens>=4096:raise ValueError(f'Original formatted prompt exceeds 4096-token context: {prompt_tokens}')
        response=self.client.completions.create(model=self.model,prompt=prompt,temperature=0,
            seed=42,max_tokens=min(4096,4096-prompt_tokens),
            extra_body={'stop_token_ids':[self.tokenizer.eos_token_id]})
        output=response.choices[0].text
        if not output.strip():raise RuntimeError('Empty InstructRAG rationale')
        self.last_native_record={'question':query.question,'answers':self.sample.answers,
            'qa_pairs':None,'rationale':output,'prompt':prompt,
            'ctxs':self.example['ctxs'][::-1] if self.example['ctxs'][0]['score']>self.example['ctxs'][1]['score'] else self.example['ctxs']}
        prediction=extract_final_answer(output) if self.answer_format == 'final' else output
        return Answer(prediction),Trace(retrieved_docs=self.selected,prompt=prompt,raw_completion=output,
            token_usage=response.usage.model_dump(),latency_ms=(time.perf_counter()-self.started)*1000,
            extra=dict(provenance=self.provenance,answer_format=self.answer_format,
                       answer_parse_ok=bool(prediction.strip()),final_answer=prediction if self.answer_format == 'final' else None,finish_reason=response.choices[0].finish_reason,
                       rendered_contexts=self.last_native_record['ctxs'],prompt_token_count=prompt_tokens,
                       native_answer_presence=self.native_metrics.exact_presence(self.sample.answers,output)))
