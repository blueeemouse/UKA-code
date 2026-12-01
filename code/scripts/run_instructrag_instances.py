"""Paired smoke/evaluation runner; every worker owns its mutable method instances."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from runs.agentic_suite_20260918.data import load, COUNTS
from ragbench.methods.agentic.instructrag_controlled import PublishedICL, ControlledInstructRAG
from ragbench.metrics.em_f1 import best_score

MODES = {'baseline':None, 'i05':'planned', 'i06':'feedback', 'i07':'adaptive'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', choices=list(COUNTS), default=['hotpotqa'])
    p.add_argument('--instances', nargs='+', choices=list(MODES), default=list(MODES))
    p.add_argument('--n', type=int, default=3)
    p.add_argument('--ports', nargs='+', type=int, default=[7010,7011,7012])
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model', default='/raid5/zhiyangli/model/Qwen2.5-7B-Instruct')
    p.add_argument('--repo', default='/raid5/zhiyangli/CompareMethod/InstructRAG')
    p.add_argument('--demos', default=str(ROOT/'runs/instructrag_smoke_20260918/author_data/demos.json'))
    a = p.parse_args()
    if a.n < 1: p.error('--n must be positive')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(1)
    samples = {ds:load(ds)[:a.n] for ds in a.datasets}
    manifest = {ds:[dict(qid=s.qid, question=s.question, corpus_hash=s.metadata['corpus_hash']) for s in ss] for ds,ss in samples.items()}
    hashes = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__),ROOT/'src/ragbench/methods/agentic/instructrag.py',ROOT/'src/ragbench/methods/agentic/instructrag_controlled.py',ROOT/'runs/agentic_suite_20260918/data.py']}
    (a.output_dir/'manifest.json').write_text(json.dumps(dict(config=vars(a), samples=manifest, code_hashes=hashes), default=str, ensure_ascii=False, indent=2))
    # Initialize sequentially: upstream dynamic imports write module globals.
    workers = []
    for port in a.ports:
        methods = {}
        for long in {ds.startswith('graphrag-bench') or ds=='msrs-story' for ds in samples}:
            for instance in a.instances:
                kwargs = dict(repo=a.repo, demos_path=a.demos, base_url=f'http://127.0.0.1:{port}/v1', model=a.model, long=long)
                methods[instance,long] = (PublishedICL(**kwargs) if instance=='baseline' else ControlledInstructRAG(**kwargs, mode=MODES[instance]))
        workers.append((port,methods))
    jobs = [(ds,s,instance) for ds,ss in samples.items() for s in ss for instance in a.instances]
    started = time.perf_counter()
    def work(lane):
        port,methods = workers[lane]
        records = []
        with (a.output_dir/f'worker_{port}.jsonl').open('x') as f:
            for ds,s,instance in jobs[lane::len(workers)]:
                method = methods[instance,ds.startswith('graphrag-bench') or ds=='msrs-story']
                start = time.perf_counter()
                error,trace,pred = None,None,''
                try:
                    method.prepare_sample(s)
                    answer,tr = method.answer(s.to_query())
                    pred,trace = answer.text,dataclasses.asdict(tr)
                    assert pred.strip()
                    assert all(d.doc_id in {x.doc_id for x in s.context_docs} for d in tr.retrieved_docs)
                except Exception as exc:
                    error = repr(exc)
                    trace = dict(extra=dict(events=method.events))
                em,f1 = best_score(pred,s.answers)
                row = dict(dataset=ds, instance=instance, qid=s.qid, question=s.question,
                           answers=s.answers, prediction=pred, em=em, f1=f1, error=error,
                           port=port, latency_ms=(time.perf_counter()-start)*1000, trace=trace)
                f.write(json.dumps(row, ensure_ascii=False, default=str)+'\n'); f.flush()
                records.append(row)
                print(ds,instance,s.qid,'error='+str(error),flush=True)
        return records
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        rows = [r for group in pool.map(work,range(len(workers))) for r in group]
    summary = []
    for ds in samples:
        for instance in a.instances:
            group = [r for r in rows if r['dataset']==ds and r['instance']==instance]
            events = [e for r in group for e in r['trace'].get('extra',{}).get('events',[])]
            summary.append(dict(dataset=ds, instance=instance, n=len(group), errors=sum(r['error'] is not None for r in group),
                em=100*sum(r['em'] for r in group)/len(group), f1=100*sum(r['f1'] for r in group)/len(group),
                avg_latency_ms=sum(r['latency_ms'] for r in group)/len(group),
                prompt_tokens=sum((e.get('usage') or {}).get('prompt_tokens',0) for e in events),
                completion_tokens=sum((e.get('usage') or {}).get('completion_tokens',0) for e in events),
                controller_calls=sum(e['stage']=='controller' for e in events),
                searches=sum(e['stage']=='retrieval' for e in events),
                unknown_usage_calls=sum(e['stage'] in {'controller','reader'} and e.get('usage') is None for e in events)))
    result = dict(wall_seconds=time.perf_counter()-started, summary=summary)
    (a.output_dir/'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if any(r['error'] for r in rows): raise SystemExit(1)

if __name__ == '__main__': main()
