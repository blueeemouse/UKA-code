"""Official Local retests: NQ-REAR shared corpus, HotpotQA/2Wiki question-local."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import fcntl
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')
PYTHON = '/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python'
WORKSPACE = ROOT/'workspaces/graphrag_local_retests_20260910'


def arguments(dataset, port, n=1000, smoke=False):
    scope = 'shared' if dataset == 'nq-rear' else 'question-local'
    rid = f'graphrag_official_local__{dataset}__qwen25-7b-instruct__n{n}__standard_{scope}__{port}__20260910_retest'
    if smoke: rid += '_smoke'
    args = ['--dataset',dataset,'--n',str(n),'--modes','local',
            '--llm-base-url',f'http://127.0.0.1:{port}/v1',
            '--embed-base-url','http://127.0.0.1:8013/v1',
            '--workspace-dir',str(WORKSPACE/('smoke' if smoke else 'full')),
            '--output-dir',str(RESULTS),'--run-prefix',rid,
            '--llm-max-tokens','128','--index-max-tokens','2048',
            '--community-report-max-tokens','2048','--llm-timeout','180',
            '--response-type','Only the final short answer: entity, date, number, or yes/no. No explanation or citations.']
    return args, rid


def validate(rid, n):
    rows=[json.loads(l) for l in (RESULTS/'predictions'/f'{rid}.jsonl').read_text().splitlines() if l.strip()]
    assert len(rows)==n and len({r['qid'] for r in rows})==n
    assert not any(r.get('error') for r in rows)
    return json.loads((RESULTS/'metrics'/f'{rid}.json').read_text())


def summary(dataset, rid, metric):
    heading=f'## GraphRAG official Local retest — {dataset} — 20260910'
    text=f'''\n{heading}

Qwen2.5-7B-Instruct; official Local, standard index including community reports; MiniLM embeddings on physical GPU 7 (port 8013). No Global queries. Short final-answer response style, generation budget 128, extraction/report budget 2048, chunk 600/overlap 80, community level 2.
Evidence: {'full NQ-REAR shared corpus (9633 passages), 1000 questions' if dataset=='nq-rear' else 'first 1000 questions with per-question candidate documents; independent graph per question'}. Query token usage is not exposed by the official CLI. Index-generation errors, if any, remain in workspace logs and require separate audit.

| Dataset | N | EM | F1 | Avg query latency ms | Wall seconds | Predictions JSONL | Metrics JSON |
|---|---:|---:|---:|---:|---:|---|---|
| {dataset} | {int(metric['n'])} | {metric['em']:.2%} | {metric['f1']:.2%} | {metric['avg_latency_ms']:.1f} | {metric['wall_clock_s']:.1f} | `predictions/{rid}.jsonl` | `metrics/{rid}.json` |
'''
    with (RESULTS/'SUMMARY.md').open('a+') as out:
        fcntl.flock(out,fcntl.LOCK_EX);out.seek(0)
        if heading not in out.read():out.write(text)
    print(f'COMPLETE {dataset} {rid}',flush=True)


def run(dataset,port,n=1000,smoke=False):
    args,rid=arguments(dataset,port,n,smoke)
    log=ROOT/'logs'/f'{rid}.log'
    cmd=[PYTHON,'-u','-m','scripts.run_graphrag_official_eval',*args]
    with log.open('a') as out:
        out.write('COMMAND '+json.dumps(cmd)+'\n');out.flush()
        code=subprocess.call(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        out.write(f'\nEXIT_STATUS={code}\n')
    if code:raise RuntimeError(f'{dataset} failed: {log}')
    metric=validate(rid,n)
    if not smoke:summary(dataset,rid,metric)


def nq_smoke():
    # A bounded infrastructure test, explicitly separate from full corpus evaluation.
    from scripts import run_graphrag_official_eval as m
    args,rid=arguments('nq-rear',8010,1,True)
    sys.argv=['smoke',*args];a=m.parse_args();samples,_=m.base._load_samples(a)
    samples[0].context_docs=samples[0].context_docs[:8]
    ids={'local':rid};paths=m._result_paths(a,ids)
    m._run_shared(a,samples,ids,paths)
    validate(rid,1)
    print('NQ_SMOKE_OK: first 8 corpus passages; not a benchmark result',flush=True)


def question_local_queue():
    novel=RESULTS/'metrics/graphrag_official_local__graphrag-bench-novel__qwen25-7b-instruct__n1000__standard_shared__8011__20260910.json'
    print('Waiting for Novel Local completion before using port 8011.',flush=True)
    while not novel.exists():time.sleep(30)
    run('hotpotqa',8011)
    run('2wikimultihopqa',8011)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--nq-smoke',action='store_true');opts=parser.parse_args()
    if opts.nq_smoke:
        nq_smoke()
    else:
        # Exercise each new dataset before expensive full runs. Isolate smoke run IDs.
        with (ROOT/'logs/graphrag_nq_rear_smoke_20260910.log').open('a') as out:
            subprocess.run([PYTHON,'-u',__file__,'--nq-smoke'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        run('hotpotqa',8010,1,True)
        run('2wikimultihopqa',8010,1,True)
        print('ALL_SMOKES_OK; starting full Local retests.',flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(run,'nq-rear',8010),pool.submit(question_local_queue)]
            for job in jobs:job.result()
