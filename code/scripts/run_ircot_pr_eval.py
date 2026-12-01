"""Resumable evaluation of the unmodified merged IRCoT core via GPU embedding API."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from scripts import run_graphrag_eval as base
from ragbench.methods.process.ircot_legacy import IRCoTRAG, IRCoTConfig
from ragbench.retrievers.dense import DenseRetriever
from ragbench.llm.local_vllm import LocalVLLMClient


class APIEmbeddingRetriever(DenseRetriever):
    """Same numpy cosine retrieval; cache identical corpus encodings across questions."""
    def __init__(self,url):
        self.url=url;self.normalize=True;self.batch_size=32
        self._corpus=[];self._embeddings=None;self._signature=None
        self.session=requests.Session()
    def encode(self,texts):
        chunks=[]
        for start in range(0,len(texts),self.batch_size):
            response=self.session.post(self.url+'/embeddings',json={'input':texts[start:start+self.batch_size]},timeout=180)
            response.raise_for_status()
            data=sorted(response.json()['data'],key=lambda row:row['index'])
            vectors=np.asarray([row['embedding'] for row in data],dtype=np.float32)
            if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=.002):
                raise RuntimeError('Invalid embedding vectors')
            chunks.append(vectors)
        return np.concatenate(chunks) if chunks else np.zeros((0,384),dtype=np.float32)
    def index_documents(self,docs):
        signature=tuple((d.doc_id,d.text) for d in docs)
        if signature==self._signature:return
        vectors=self._clean_embeddings(self.encode([d.text for d in docs]))
        self._corpus=list(docs);self._embeddings=vectors;self._signature=signature


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=['nq-rear','hotpotqa','2wikimultihopqa','graphrag-bench-medical','graphrag-bench-novel'])
    p.add_argument('--n',type=int,default=1000);p.add_argument('--llm-base-url',required=True)
    p.add_argument('--embed-base-url',default='http://127.0.0.1:8013/v1')
    p.add_argument('--output-dir',default='/raid5/zhiyangli/LLM-KnowledgeArena-Results')
    p.add_argument('--run-id',required=True);p.add_argument('--expected-core-sha256',required=True)
    a=p.parse_args()
    core=ROOT/'src/ragbench/methods/process/ircot_legacy.py'
    digest=hashlib.sha256(core.read_bytes()).hexdigest()
    if digest!=a.expected_core_sha256:raise RuntimeError('IRCoT core changed since queued PR snapshot')
    for key,value in base.DEFAULTS.items():
        if not hasattr(a,key):setattr(a,key,value)
    a.parquet=None;a.split='dev';a.chunk_size=600;a.chunk_overlap=80
    samples,source=base._load_samples(a)
    out=Path(a.output_dir)
    for name in ['predictions','traces','metrics']:(out/name).mkdir(parents=True,exist_ok=True)
    pred=out/'predictions'/f'{a.run_id}.jsonl';tracepath=out/'traces'/f'{a.run_id}.jsonl'
    rows=[json.loads(l) for l in pred.read_text().splitlines() if l.strip()] if pred.exists() else []
    done={str(r['qid']) for r in rows}
    cfg=IRCoTConfig(top_k=10,max_steps=4,max_context_docs=25,max_tokens_per_step=96,
                    max_answer_tokens=512 if a.dataset.startswith('graphrag-bench') else 128)
    retriever=APIEmbeddingRetriever(a.embed_base_url)
    llm=LocalVLLMClient(model=a.llm_model,base_url=a.llm_base_url,timeout=180)
    method=IRCoTRAG(retriever,llm,cfg)
    shared=a.dataset=='nq-rear' or a.dataset.startswith('graphrag-bench')
    started=time.perf_counter();index_started=time.perf_counter()
    if shared:retriever.index_documents(samples[0].context_docs)
    index_time=time.perf_counter()-index_started
    print(f'PR=ab9cbc06 core_sha256={digest} dataset={source} n={len(samples)} resume={len(rows)} config={cfg}',flush=True)
    with pred.open('a') as fp,tracepath.open('a') as ft:
        for sample in samples:
            if str(sample.qid) in done:continue
            method.prepare_sample(sample)
            answer,trace=method.answer(sample.to_query())
            em,f1=base.best_score(answer.text,sample.answers)
            row={'qid':sample.qid,'question':sample.question,'gold_answers':sample.answers,'prediction':answer.text,
                 'em':em,'f1':f1,'type':sample.metadata.get('type'),'level':sample.metadata.get('level'),
                 'error':None,'latency_ms':trace.latency_ms,'token_usage':trace.token_usage,
                 'prepare_latency_ms':trace.extra.get('prepare_latency_ms')}
            ft.write(json.dumps({'qid':sample.qid,**asdict(trace)},ensure_ascii=False)+'\n');ft.flush()
            fp.write(json.dumps(row,ensure_ascii=False)+'\n');fp.flush();rows.append(row);done.add(str(sample.qid))
            print(f'PROGRESS {len(rows)}/{len(samples)} qid={sample.qid} f1={f1:.4f}',flush=True)
    assert len(rows)==len(samples) and len(done)==len(samples)
    m=base.aggregate([r['em'] for r in rows],[r['f1'] for r in rows])
    m.update(run_id=a.run_id,errors=0,avg_latency_ms=float(np.mean([r['latency_ms'] for r in rows])),
             prompt_tokens_total=sum(r['token_usage'].get('prompt_tokens',0) for r in rows),
             completion_tokens_total=sum(r['token_usage'].get('completion_tokens',0) for r in rows),
             wall_clock_s=time.perf_counter()-started,index_wall_clock_s=index_time,
             core_commit='ab9cbc06',core_sha256=digest,config=asdict(cfg),source=source,
             corpus_scope='shared' if shared else 'question-local',
             wall_clock_note='Current invocation including initial encoding; per-query latency excludes prepare.')
    if a.dataset.startswith('graphrag-bench'):m.update(base._long_form_metrics_from_predictions(pred))
    mp=out/'metrics'/f'{a.run_id}.json';tmp=mp.with_suffix('.json.tmp');tmp.write_text(json.dumps(m,indent=2));tmp.replace(mp)
    print('COMPLETE '+json.dumps(m),flush=True)


if __name__=='__main__':main()
