"""Official GraphRAG 3.1.0 Local API and default standard index algorithm.

Local model/embedding transport, storage and generation caps are adapted.
Final QA defaults to the benchmark short-answer prompt; --answer-style official
restores the unmodified upstream prompt for fidelity comparisons.
Historical indexes can be queried explicitly, but are never relabelled as newly
built reference indexes. No custom entity adapter or fallback answer.
"""
from __future__ import annotations
import argparse
import asyncio
import copy
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_graphrag_eval as base
from scripts.graphrag_local_query import serialize_context

SHORT_ANSWER_PROMPT = ROOT/'prompts/graphrag_short_answer.txt'


def reference_config(args, workspace):
    from graphrag.config.models.graph_rag_config import GraphRagConfig
    common={'type':'litellm','model_provider':'openai','auth_method':'api_key','api_key':'EMPTY',
            'retry':{'type':'exponential_backoff','max_retries':2}}
    cfg=GraphRagConfig(
        completion_models={'default_completion_model':{**common,'model':args.llm_model,'api_base':args.llm_base_url,
            'call_args':{'temperature':0,'max_tokens':args.index_max_tokens,'timeout':180}}},
        embedding_models={'default_embedding_model':{**common,'model':args.embed_model,'api_base':args.embed_base_url}},
        input_storage={'type':'file','base_dir':str(workspace/'input')},
        output_storage={'type':'file','base_dir':str(workspace/'output')},
        reporting={'type':'file','base_dir':str(workspace/'logs')},
        cache={'type':'json','storage':{'type':'file','base_dir':str(workspace/'cache')}},
        vector_store={'type':'lancedb','db_uri':str(workspace/'output/lancedb'),'vector_size':args.embed_dimensions})
    # Explicit dimension on every schema is required with non-OpenAI embeddings.
    for schema in cfg.vector_store.index_schema.values():schema.vector_size=args.embed_dimensions
    return cfg


def query_official(workspace,args,question,query_log_dir):
    from graphrag.api.query import local_search
    from graphrag.config.load_config import load_config
    from graphrag.config.models.local_search_config import LocalSearchConfig
    original=Path.cwd()
    try:
        cfg=load_config(root_dir=workspace)
        # Retrieval/context defaults stay official; only final QA wording is adapted.
        cfg.local_search=LocalSearchConfig()
        if getattr(args,'answer_style','short')=='short':
            cfg.local_search.prompt=str(SHORT_ANSWER_PROMPT)
        model=cfg.get_completion_model_config(cfg.local_search.completion_model_id)
        model.api_base=args.llm_base_url
        model.call_args={**(model.call_args or {}),'temperature':0,'max_tokens':args.llm_max_tokens,'timeout':180}
        cfg.get_embedding_model_config(cfg.local_search.embedding_model_id).api_base=args.embed_base_url
        cfg.reporting.base_dir=str(query_log_dir)
        tables={name:base.pd.read_parquet(workspace/'output'/f'{name}.parquet')
                for name in ['entities','communities','community_reports','text_units','relationships']}
        cp=workspace/'output/covariates.parquet'
        return asyncio.run(local_search(config=cfg,**tables,covariates=base.pd.read_parquet(cp) if cp.exists() else None,
            community_level=args.community_level,response_type=args.response_type,query=question))
    finally:os.chdir(original)


def validate_index(workspace):
    tables={name:base.pd.read_parquet(workspace/'output'/f'{name}.parquet')
            for name in ['entities','relationships','text_units','communities','community_reports']}
    if tables['entities'].empty or tables['text_units'].empty:
        raise ValueError(f"Empty graph/source index: {workspace}")
    missing=set(tables['communities']['community'])-set(tables['community_reports']['community'])
    # Partial LLM report generation is allowed by the user; keep coverage visible.
    return {**{name:len(table) for name,table in tables.items()},
            "missing_community_reports":len(missing),
            "community_report_coverage":len(set(tables["communities"]["community"])-missing)/max(1,len(tables["communities"]))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['hotpotqa','2wikimultihopqa','nq-rear','triviaqa','graphrag-bench-medical','graphrag-bench-novel'])
    p.add_argument('--n',type=int,default=1000);p.add_argument('--parquet')
    p.add_argument('--sample-offset',type=int,default=0,help='Skip this many dataset rows before selecting n samples; supports independent evaluation shards')
    p.add_argument('--llm-base-url',default='http://127.0.0.1:8010/v1');p.add_argument('--llm-model',default=base.DEFAULTS['llm_model'])
    p.add_argument('--embed-base-url',default='http://127.0.0.1:8013/v1');p.add_argument('--embed-model',default=base.DEFAULTS['embed_model'])
    p.add_argument('--embed-dimensions',type=int,default=384)
    p.add_argument('--index-max-tokens',type=int,default=4096);p.add_argument('--llm-max-tokens',type=int,default=1024)
    p.add_argument('--community-level',type=int,default=2)
    p.add_argument('--response-type',default='Single Short Answer',help='Official response_type parameter')
    p.add_argument('--answer-style',choices=['short','official'],default='short',help='Final QA prompt only; index and Local retrieval stay unchanged')
    p.add_argument('--workspace-dir',type=Path,default=ROOT/'workspaces/graphrag_local_reference')
    p.add_argument('--workspace-manifest',type=Path,help='Explicit query-only reuse; original index settings recorded as non-default provenance')
    p.add_argument('--output-dir',type=Path,default=Path(base.DEFAULTS['output_dir']));p.add_argument('--run-id')
    args=p.parse_args()
    if md.version('graphrag')!='3.1.0':raise RuntimeError('This profile is pinned to graphrag==3.1.0')
    for k,v in base.DEFAULTS.items():
        if not hasattr(args,k):setattr(args,k,v)
    args.split='dev';args.chunk_size=600;args.chunk_overlap=80;args.index_method='standard';args.index_timeout=None
    args.nq_questions='/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear.json';args.nq_corpus='/raid5/zhiyangli/benchmark/HippoRAG2/nq_rear_corpus.json'
    if args.sample_offset < 0 or (args.sample_offset and args.n <= 0):
        raise ValueError('Sharding requires a nonnegative offset and positive n')
    load_args=copy.copy(args)
    if args.sample_offset:load_args.n=args.n+args.sample_offset
    samples,source=base._load_samples(load_args)
    samples=samples[args.sample_offset:]
    if not samples:raise ValueError('Empty samples')
    rid=args.run_id or f'graphrag_local_reference__{args.dataset}__n{len(samples)}__{dt.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    out=args.output_dir.resolve()
    for d in ['predictions','traces','metrics','metadata','logs']:(out/d).mkdir(parents=True,exist_ok=True)
    pred=out/'predictions'/f'{rid}.jsonl';trace=out/'traces'/f'{rid}.jsonl';meta=out/'metadata'/f'{rid}.json'
    if any(x.exists() for x in [pred,trace,meta]):raise ValueError('Use a fresh run-id')
    mapping=json.loads(args.workspace_manifest.read_text()) if args.workspace_manifest else None
    if mapping and mapping['dataset']!=args.dataset:raise ValueError('Workspace manifest dataset mismatch')
    shared=args.dataset=='nq-rear' or args.dataset.startswith('graphrag-bench')
    record={'run_id':rid,'graphrag_version':md.version('graphrag'),'source':source,'query_api':'graphrag.api.query.local_search',
        'official_prompt':args.answer_style=='official','answer_style':args.answer_style,
        'answer_prompt_path':str(SHORT_ANSWER_PROMPT) if args.answer_style=='short' else None,
        'answer_prompt_sha256':hashlib.sha256(SHORT_ANSWER_PROMPT.read_bytes()).hexdigest() if args.answer_style=='short' else None,
        'entity_and_report_community_level':args.community_level,
        'index_mode':'explicit-existing-index' if mapping else 'official-default-standard-new-index',
        'workspace_manifest':str(args.workspace_manifest),'workspaces':{},'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    meta.write_text(json.dumps(record,indent=2));rows=[];start=time.perf_counter();index_s=0
    with pred.open('x') as fp,trace.open('x') as ft:
        for sample in samples:
            if mapping:ws=Path(mapping['workspaces'][str(sample.qid)]).resolve()
            else:
                safe='shared' if shared else hashlib.sha256(str(sample.qid).encode()).hexdigest()[:20]
                ws=(args.workspace_dir/args.dataset/safe).resolve()
                cfg=reference_config(args,ws)
                corpus_samples=[samples[0]] if shared else [sample]
                corpus=[(d.doc_id,d.title,d.text) for s in corpus_samples for d in s.context_docs]
                identity={'config':cfg.model_dump(mode='json',exclude_none=True),'corpus_sha256':hashlib.sha256(json.dumps(corpus,ensure_ascii=False).encode()).hexdigest(),'graphrag':'3.1.0'}
                marker=ws/'reference_complete.json'
                if marker.exists():
                    if json.loads(marker.read_text())!=identity:raise ValueError('Index identity changed; choose a new workspace-dir')
                else:
                    if ws.exists():raise ValueError(f'Incomplete or historical workspace: {ws}; choose a new directory')
                    ws.mkdir(parents=True);base._write_input(corpus_samples,ws/'input',args.dataset)
                    (ws/'settings.yaml').write_text(base.yaml.safe_dump(identity['config'],sort_keys=False))
                    t=time.perf_counter();base.run_index(ws,args);index_s+=time.perf_counter()-t
                    validate_index(ws)
                    marker.write_text(json.dumps(identity,indent=2))
            # No fabricated report/empty-table fallback: fail visibly for incomplete indexes.
            for name in ['entities','relationships','text_units','communities','community_reports']:
                if not (ws/'output'/f'{name}.parquet').exists():raise ValueError(f'Missing index table {name}: {ws}')
            record['workspaces'][str(sample.qid)]={'path':str(ws),'tables':validate_index(ws),'settings_sha256':hashlib.sha256((ws/'settings.yaml').read_bytes()).hexdigest()}
            meta.write_text(json.dumps(record,indent=2))
            t=time.perf_counter();answer,context=query_official(ws,args,sample.question,out/'logs'/rid);latency=(time.perf_counter()-t)*1000
            answer=str(answer).strip()
            if not answer:raise ValueError('Empty Local response')
            em,f1=base.best_score(answer,sample.answers)
            row={'qid':sample.qid,'question':sample.question,'gold_answers':sample.answers,'prediction':answer,'em':em,'f1':f1,'latency_ms':latency,'error':None}
            fp.write(json.dumps(row,ensure_ascii=False)+'\n');fp.flush();rows.append(row)
            ft.write(json.dumps({'qid':sample.qid,'workspace':str(ws),'context':serialize_context(context)},ensure_ascii=False)+'\n');ft.flush()
            print(json.dumps({'done':len(rows),'n':len(samples),'prediction':answer}),flush=True)
    m=base.aggregate([r['em'] for r in rows],[r['f1'] for r in rows]);m.update(run_id=rid,errors=0,wall_clock_s=time.perf_counter()-start,index_wall_clock_s=index_s,
        avg_latency_ms=sum(r['latency_ms'] for r in rows)/len(rows),manifest=str(meta),predictions=str(pred),prompt_tokens_total=None,completion_tokens_total=None)
    (out/'metrics'/f'{rid}.json').write_text(json.dumps(m,indent=2));print(json.dumps(m),flush=True)
if __name__=='__main__':main()
