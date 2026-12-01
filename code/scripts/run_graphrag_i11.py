"""Paired, query-only GraphRAG / I11 evaluation on existing main-table indexes.

Run with the graphrag environment; the additional dense-access index is built
by the configured embedding Python on CPU. Never calls GraphRAG indexing.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from pathlib import Path
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import pandas as pd
from scripts.graphrag_i11 import (read_retained_entities, record_groups, record_text,
    DenseRecordIndex, DirectRecordContext, calibrate_candidate_budgets)
from scripts.graphrag_local_query import serialize_context


def snapshot_hashes(workspace):
    # Include LanceDB as well as parquet artifacts and settings; all are read-only inputs.
    files = [workspace / 'settings.yaml', *sorted((workspace / 'output').rglob('*'))]
    return {str(p.relative_to(workspace)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.is_file()}


def load_engine(task, args):
    import graphrag.api.query as api
    from graphrag.config.load_config import load_config
    from graphrag.config.models.local_search_config import LocalSearchConfig
    workspace = Path(task['workspace']).resolve()
    cwd = Path.cwd()
    try:
        config = load_config(root_dir=workspace)
    finally:
        os.chdir(cwd)
    if task['config_policy'] == 'official-default-local':
        config.local_search = LocalSearchConfig()
    elif task['config_policy'] != 'original-workspace-local':
        raise ValueError('Unknown main-table configuration policy')
    cfg = config.get_completion_model_config(config.local_search.completion_model_id)
    cfg.api_base = args.llm_base_url
    cfg.call_args = {**(cfg.call_args or {}), 'temperature': 0, 'max_tokens': task['max_tokens']}
    tables = {name: pd.read_parquet(workspace / 'output' / f'{name}.parquet') for name in
              ['entities', 'communities', 'community_reports', 'relationships', 'text_units']}
    entities = read_retained_entities(tables['entities'], tables['communities'], 2)
    covariates = workspace / 'output/covariates.parquet'
    engine = api.get_local_search_engine(
        config=config,
        reports=api.read_indexer_reports(tables['community_reports'], tables['communities'], 2),
        text_units=api.read_indexer_text_units(tables['text_units']),
        entities=entities, relationships=api.read_indexer_relationships(tables['relationships']),
        covariates={'claims': api.read_indexer_covariates(pd.read_parquet(covariates)) if covariates.exists() else []},
        description_embedding_store=api.get_embedding_store(config.vector_store, api.entity_description_embedding),
        response_type=task['response_type'], system_prompt=Path(task['prompt_path']).read_text(),
    )
    return engine


def prepare_index(builder, questions, workspace, args):
    groups = record_groups(builder)
    payload = {kind: [{'id': str(r.id), 'text': record_text(kind, r)} for r in rows]
               for kind, rows in groups.items()}
    payload['queries'] = [{'id': str(i), 'text': q} for i, q in enumerate(questions)]
    content = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256((args.embed_model + '\n' + content).encode()).hexdigest()
    cache = args.output_dir / 'direct_indexes' / digest
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / 'records.json'; target = cache / 'vectors.npz'
    hit = target.exists() and target.with_suffix('.meta.json').exists()
    if not hit:
        source.write_text(content)
        subprocess.run([args.embed_python, str(ROOT / 'scripts/encode_i11_records.py'),
                        '--input', str(source), '--output', str(target), '--model', args.embed_model],
                       check=True, cwd=ROOT, timeout=1800)
    meta = json.loads(target.with_suffix('.meta.json').read_text())
    if meta['input_sha256'] != hashlib.sha256(content.encode()).hexdigest():
        raise ValueError('Index cache input mismatch')
    with np.load(target, allow_pickle=False) as file:
        vectors = {k: file[k].copy() for k in groups}
        query_vectors = file['queries'].copy()
    meta.update(cache_hit=hit, path=str(target), workspace=str(workspace))
    return DenseRecordIndex(groups, vectors), query_vectors, meta


def infer(messages, task, args):
    payload = {'model': args.llm_model, 'messages': messages, 'temperature': 0,
               'max_tokens': task['max_tokens'], 'stream': False}
    request = urllib.request.Request(args.llm_base_url.rstrip('/') + '/chat/completions',
        json.dumps(payload).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        data = json.load(response)
    return data, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, default=ROOT/'runs/graphrag_retained_full_20260921/tasks.json')
    parser.add_argument('--datasets', nargs='+', default=['hotpotqa', '2wikimultihopqa'])
    parser.add_argument('--n', type=int, default=3, help='Questions per workload; smoke by default')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--llm-base-url', default='http://127.0.0.1:7010/v1')
    parser.add_argument('--llm-model', default='/raid5/zhiyangli/model/Qwen2.5-7B-Instruct')
    parser.add_argument('--embed-model', default='/raid5/zhiyangli/model/all-MiniLM-L6-v2')
    parser.add_argument('--embed-python', default=str(ROOT/'.venv-arm/bin/python'))
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--context-only', action='store_true')
    args = parser.parse_args(); args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir/'predictions.jsonl').exists():
        raise ValueError('Output already contains predictions; use a fresh output directory')
    tasks = json.loads(args.tasks.read_text())
    tasks = [t for ds in args.datasets for t in sorted([x for x in tasks if x['dataset']==ds], key=lambda x:x['index'])[:args.n]]
    if len(tasks) != args.n * len(args.datasets):
        raise ValueError('Missing requested tasks')
    from graphrag.query.context_builder.entity_extraction import map_query_to_entities
    from ragbench.metrics.em_f1 import best_score
    manifest = {'mode':'smoke' if args.n<=10 else 'evaluation', 'tasks':str(args.tasks.resolve()),
                'model':args.llm_model, 'endpoint':args.llm_base_url, 'n':len(tasks),
                'candidate_policy':'offline graph-count matched direct dense; no adjacency in direct selection',
                'embedding_device':'cpu', 'graph_rebuilt':False, 'completed':False}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    before = {}; after = {}; indexes = []; predictions = []; traces = []
    started = time.perf_counter()
    for workspace_str in dict.fromkeys(t['workspace'] for t in tasks):
        selected = [t for t in tasks if t['workspace']==workspace_str]
        workspace = Path(workspace_str)
        before[workspace_str] = snapshot_hashes(workspace)
        engine = load_engine(selected[0], args)
        builder = engine.context_builder
        questions = [t['row']['question'] for t in selected]
        index, qvectors, meta = prepare_index(builder, questions, workspace, args)
        indexes.append(meta)
        for task, question, qvector in zip(selected, questions, qvectors):
            builder.text_embedder = SimpleNamespace(embedding=lambda input, q=qvector: SimpleNamespace(first_embedding=q.tolist()))
            params = dict(engine.context_builder_params)
            start = time.perf_counter()
            seeds = map_query_to_entities(query=question, text_embedding_vectorstore=builder.entity_text_embeddings,
                text_embedder=builder.text_embedder, all_entities_dict=builder.entities,
                embedding_vectorstore_key=builder.embedding_vectorstore_key,
                k=params.get('top_k_mapped_entities',10), oversample_scaler=2)
            budgets = calibrate_candidate_budgets(builder, seeds,
                top_k_relationships=params.get('top_k_relationships',10),
                relationship_ranking_attribute=params.get('relationship_ranking_attribute','rank'),
                min_community_rank=params.get('min_community_rank',0))
            calibration_ms = (time.perf_counter()-start)*1000
            # Construct direct view before the official builder adds relationship attributes.
            direct = DirectRecordContext.from_original(builder,index,budgets,question,qvector)
            contexts = {}
            for variant, context_builder in [('graphrag',builder),('i11',direct)]:
                start = time.perf_counter()
                context = context_builder.build_context(query=question,conversation_history=None,**params)
                context_ms = (time.perf_counter()-start)*1000
                contexts[variant] = serialize_context(context.context_records)
                context_tokens = len(builder.tokenizer.encode(context.context_chunks))
                # Verify total as well as the upstream per-section packing budgets.
                if context_tokens > params.get('max_context_tokens',8000):
                    raise ValueError(f'{variant} exceeded total context budget: {context_tokens}')
                trace = {'qid':task['row']['qid'], 'dataset':task['dataset'], 'variant':variant,
                         'workspace':workspace_str, 'seed_ids':budgets.seed_ids, 'budgets':asdict(budgets),
                         'context_builder_params':params, 'context_tokens':context_tokens,
                         'context':contexts[variant], 'context_text':context.context_chunks,
                         'context_latency_ms':context_ms, 'offline_budget_calibration_ms':calibration_ms,
                         'audit':deepcopy(direct.audit) if variant=='i11' else None}
                messages = [{'role':'system','content':engine.system_prompt.format(context_data=context.context_chunks,response_type=engine.response_type)},
                            {'role':'user','content':question}]
                trace['messages'] = messages
                if not args.context_only:
                    try:
                        data, latency = infer(messages,task,args)
                        answer = data['choices'][0]['message']['content'].strip()
                        em,f1 = best_score(answer,task['row']['gold_answers'])
                        pred = {k:trace[k] for k in ['qid','dataset','variant']}
                        pred.update(question=question,gold_answers=task['row']['gold_answers'],prediction=answer,
                                    em=em,f1=f1,usage=data.get('usage',{}),generation_latency_ms=latency,
                                    context_latency_ms=context_ms,context_tokens=context_tokens,
                                    finish_reason=data['choices'][0]['finish_reason'],error=None)
                    except Exception as exc:
                        pred = {k:trace[k] for k in ['qid','dataset','variant']}
                        pred.update(prediction='',error=repr(exc),em=0.,f1=0.)
                    predictions.append(pred)
                    with (args.output_dir/'predictions.jsonl').open('a') as f:f.write(json.dumps(pred,ensure_ascii=False)+'\n')
                traces.append(trace)
                with (args.output_dir/'traces.jsonl').open('a') as f:f.write(json.dumps(trace,ensure_ascii=False)+'\n')
            print(task['dataset'],task['index'],{k:{n:len(v) for n,v in c.items()} for k,c in contexts.items()},flush=True)
        after[workspace_str] = snapshot_hashes(workspace)
        if before[workspace_str]!=after[workspace_str]:raise AssertionError('Source index changed')
    stats = []
    for ds in args.datasets:
        for variant in ['graphrag','i11']:
            rows = [r for r in predictions if r['dataset']==ds and r['variant']==variant]
            if not rows:continue
            stats.append({'dataset':ds,'variant':variant,'n':len(rows),'errors':sum(bool(r['error']) for r in rows),
                'em':100*sum(r['em'] for r in rows)/len(rows),'f1':100*sum(r['f1'] for r in rows)/len(rows),
                'prompt_tokens':sum(r.get('usage',{}).get('prompt_tokens',0) for r in rows),
                'completion_tokens':sum(r.get('usage',{}).get('completion_tokens',0) for r in rows),
                'avg_generation_latency_ms':sum(r.get('generation_latency_ms',0) for r in rows)/len(rows)})
    (args.output_dir/'metrics.json').write_text(json.dumps(stats,indent=2))
    (args.output_dir/'index_provenance.json').write_text(json.dumps({'before':before,'after':after,'direct_indexes':indexes},indent=2))
    manifest.update(completed=not any(r['error'] for r in predictions), indexes_unchanged=before==after,
                    wall_s=time.perf_counter()-started, results=stats,
                    source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                                   ['scripts/graphrag_i11.py','scripts/run_graphrag_i11.py','scripts/encode_i11_records.py']})
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(stats,indent=2),flush=True)
    if not manifest['completed']:return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
