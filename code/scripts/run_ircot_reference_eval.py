"""IRCoT author-aligned algorithm on the existing local benchmark/model."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from scripts import run_graphrag_eval as base
from ragbench.methods.process.ircot import IRCoTRAG,IRCoTConfig,SOURCE
from ragbench.retrievers.bm25 import BM25Retriever,AuthorIRCoTRetriever
from ragbench.llm.local_completion import LocalCompletionClient


def main(default_dataset=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=default_dataset,required=default_dataset is None,
        choices=['hotpotqa','2wikimultihopqa','triviaqa','nq-rear','graphrag-bench-medical','graphrag-bench-novel'])
    p.add_argument('--n',type=int,default=1000);p.add_argument('--parquet')
    p.add_argument('--llm-base-url',default='http://127.0.0.1:8010/v1')
    p.add_argument('--llm-model',default=base.DEFAULTS['llm_model'])
    p.add_argument('--output-dir',default=base.DEFAULTS['output_dir']);p.add_argument('--run-id')
    p.add_argument('--top-k',type=int,default=6);p.add_argument('--max-steps',type=int,default=10)
    p.add_argument('--max-context-docs',type=int,default=15)
    p.add_argument('--max-tokens-per-step',type=int,default=300);p.add_argument('--max-answer-tokens',type=int,default=300)
    p.add_argument('--prompt-dataset',choices=['hotpotqa','2wikimultihopqa'])
    p.add_argument('--prompt-set',choices=['1','2','3'],default='1')
    p.add_argument('--distractor-count',type=int,choices=[1,2,3],default=2)
    p.add_argument('--reader',choices=['cot','direct'],default='cot')
    p.add_argument('--context-tokens',type=int,default=8000)
    p.add_argument('--retriever-url',help='Author /retrieve server. Omit for local BM25 candidate pool.')
    p.add_argument('--retrieval-corpus',help='Prebuilt author Elasticsearch corpus; required with retriever-url')
    p.add_argument('--no-traces',action='store_true')
    a=p.parse_args()
    if not a.prompt_dataset:
        if a.dataset not in ['hotpotqa','2wikimultihopqa']:
            p.error('This dataset has no author demonstrations. Explicitly choose --prompt-dataset for a disclosed transfer.')
        a.prompt_dataset=a.dataset
    if bool(a.retriever_url)!=bool(a.retrieval_corpus):p.error('retriever-url and retrieval-corpus must be specified together')
    for k,v in base.DEFAULTS.items():
        if not hasattr(a,k):setattr(a,k,v)
    a.split='dev';a.chunk_size=600;a.chunk_overlap=80
    a.nq_questions='/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear.json'
    a.nq_corpus='/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear_corpus.json'
    samples,source=base._load_samples(a)
    if not samples:raise ValueError('Empty sample set')
    cfg=IRCoTConfig(top_k=a.top_k,max_steps=a.max_steps,max_context_docs=a.max_context_docs,
        max_tokens_per_step=a.max_tokens_per_step,max_answer_tokens=a.max_answer_tokens,
        prompt_dataset=a.prompt_dataset,prompt_set=a.prompt_set,distractor_count=a.distractor_count,
        reader=a.reader,tokenizer_model=a.llm_model,model_context_tokens=a.context_tokens,
        excluded_qids=tuple(str(s.qid) for s in samples))
    retriever=AuthorIRCoTRetriever(a.retriever_url,a.retrieval_corpus) if a.retriever_url else BM25Retriever()
    method=IRCoTRAG(retriever,LocalCompletionClient(a.llm_model,a.llm_base_url,timeout=180),cfg)
    rid=a.run_id or f'ircot_reference__{a.dataset}__n{len(samples)}__{dt.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    out=Path(a.output_dir).resolve()
    for name in ['predictions','traces','metrics','metadata']:(out/name).mkdir(parents=True,exist_ok=True)
    pred=out/'predictions'/f'{rid}.jsonl';tracepath=out/'traces'/f'{rid}.jsonl';mp=out/'metadata'/f'{rid}.json'
    if any(x.exists() for x in [pred,tracepath,mp]):raise ValueError('Use a fresh run-id; historical predictions are immutable')
    files=[ROOT/'src/ragbench/llm/local_completion.py',ROOT/'src/ragbench/methods/process/ircot.py',ROOT/'src/ragbench/methods/process/ircot_source_helpers.py',ROOT/'src/ragbench/retrievers/bm25.py',*sorted((SOURCE/'prompts'/a.prompt_dataset).glob('*.txt'))]
    meta={'run_id':rid,'config':asdict(cfg),'retriever':retriever.name,'retrieval_corpus':a.retrieval_corpus,
        'corpus_scope':'author-prebuilt' if a.retriever_url else ('shared' if a.dataset=='nq-rear' or a.dataset.startswith('graphrag-bench') else 'question-local'),
        'source':source,'llm_model':a.llm_model,'llm_base_url':a.llm_base_url,
        'adaptations':['Qwen text-completion transport; original continuation semantics','local benchmark corpus' if not a.retriever_url else 'author server corpus',
                        'local BM25 English analyzer approximates Elasticsearch' if not a.retriever_url else 'author Elasticsearch backend',
                        'prompt transfer' if a.prompt_dataset!=a.dataset else 'author dataset demonstrations'],
        'source_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    mp.write_text(json.dumps(meta,indent=2));rows=[];t=time.perf_counter()
    with pred.open('x') as fp,tracepath.open('x') as ft:
        for s in samples:
            method.prepare_sample(s);answer,trace=method.answer(s.to_query());em,f1=base.best_score(answer.text,s.answers)
            row={'qid':s.qid,'question':s.question,'gold_answers':s.answers,'prediction':answer.text,'em':em,'f1':f1,
                'error':None,'latency_ms':trace.latency_ms,'token_usage':trace.token_usage,'type':s.metadata.get('type')}
            fp.write(json.dumps(row,ensure_ascii=False)+'\n');fp.flush();rows.append(row)
            if not a.no_traces:ft.write(json.dumps({'qid':s.qid,**asdict(trace)},ensure_ascii=False)+'\n');ft.flush()
            print(json.dumps({'done':len(rows),'n':len(samples),'prediction':answer.text,'steps':len(trace.reasoning_steps),
                'docs':len(trace.retrieved_docs),'new_docs_per_round':[len(x['new_doc_ids']) for x in trace.tool_calls]}),flush=True)
    m=base.aggregate([r['em'] for r in rows],[r['f1'] for r in rows]);m.update(run_id=rid,errors=0,wall_clock_s=time.perf_counter()-t,
        avg_latency_ms=sum(r['latency_ms'] for r in rows)/len(rows),manifest=str(mp),predictions=str(pred),
        prompt_tokens_total=sum(r['token_usage']['prompt_tokens'] for r in rows),completion_tokens_total=sum(r['token_usage']['completion_tokens'] for r in rows))
    (out/'metrics'/f'{rid}.json').write_text(json.dumps(m,indent=2));print(json.dumps(m),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
