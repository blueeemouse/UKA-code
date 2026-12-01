"""Resume official GraphRAG-Bench Local only; preserve historical Global outputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')
PYTHON = '/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python'
TAG = '20260910'


def prefix(subset, port):
    return f'graphrag_official_{{mode}}__graphrag-bench-{subset}__qwen25-7b-instruct__n1000__standard_shared__{port}__{TAG}'


def run(subset, port):
    rid = prefix(subset, port).format(mode='local')
    metric = RESULTS/'metrics'/f'{rid}.json'
    pred = RESULTS/'predictions'/f'{rid}.jsonl'
    if metric.exists() and pred.exists():
        rows = [json.loads(line) for line in pred.read_text().splitlines() if line.strip()]
        if len(rows) == 1000 and len({row['qid'] for row in rows}) == 1000 and not any(row.get('error') for row in rows):
            print(f'{subset} Local already complete; retaining existing metrics.', flush=True)
            return subset, port, 0
    cmd = [PYTHON, '-u', '-m', 'scripts.run_graphrag_official_eval',
           '--dataset', f'graphrag-bench-{subset}', '--n', '1000', '--modes', 'local',
           '--llm-base-url', f'http://127.0.0.1:{port}/v1',
           '--embed-base-url', 'http://127.0.0.1:8013/v1',
           '--workspace-dir', str(ROOT/'workspaces'/f'graphrag_bench_official_{TAG}'),
           '--output-dir', str(RESULTS), '--run-prefix', prefix(subset,port),
           '--llm-max-tokens', '512', '--index-max-tokens', '2048',
           '--community-report-max-tokens', '2048', '--llm-timeout', '180',
           '--response-type', 'A concise grounded answer; use one compact paragraph for reasoning, summarization, or generation questions.']
    log = ROOT/'logs'/f'graphrag_bench_{subset}_official_{TAG}.log'
    with log.open('a') as out:
        out.write('COMMAND: '+json.dumps(cmd)+'\n'); out.flush()
        code = subprocess.call(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        out.write(f'\nEXIT_STATUS={code}\n')
    return subset, port, code


def summarize(runs):
    lines = [f'## GraphRAG-Bench official Local (resumed) — {TAG}', '',
             'Qwen2.5-7B-Instruct; Medical: 8010, Novel: 8011. Embedding: all-MiniLM-L6-v2 on physical GPU 7, port 8013 (PyTorch 2.12.0+cu130).',
             'First 1000 questions per subset, full deduplicated shared corpus; standard LLM entity/relation extraction and community reports. Local reuses the existing subset index; Global is paused and excluded from this resumed run. Chunk size 600, overlap 80; community level 2. Index/global completion budget 2048; Local budget 512; concise paragraph response style. Official CLI prompts retained.',
             'EM/F1 and long-form ROUGE-L/token metrics are repository metrics, not the complete official benchmark judge suite. Token usage is unavailable from the CLI return value; it is not zero. Index time is separate; query wall time describes the recorded invocation; resumed query latency includes saved rows.', '',
             '| Subset | Mode | N | EM | F1 | ROUGE-L | Token Precision | Token Recall | Avg Latency ms | Index seconds | Predictions JSONL | Metrics JSON |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for subset,port,code in runs:
        if code: raise RuntimeError(f'{subset} exited {code}; no complete summary published')
        for mode in ['local']:
            rid=prefix(subset,port).format(mode=mode)
            mp=RESULTS/'metrics'/f'{rid}.json'; pp=RESULTS/'predictions'/f'{rid}.jsonl'
            m=json.loads(mp.read_text()); rows=[json.loads(x) for x in pp.read_text().splitlines() if x]
            assert len(rows)==1000 and len({r['qid'] for r in rows})==1000
            assert not any(r.get('error') for r in rows)
            f=m['long_form']
            lines.append(f"| {subset} | {mode} | 1000 | {m['em']:.2%} | {m['f1']:.2%} | {f['rouge_l']:.2%} | {f['token_precision']:.2%} | {f['token_recall']:.2%} | {m['avg_latency_ms']:.1f} | {m['index_wall_clock_s']:.1f} | `{pp}` | `{mp}` |")
    text='\n'.join(lines)+'\n'
    (ROOT/'logs'/f'graphrag_bench_official_{TAG}_summary.md').write_text(text)
    summary=RESULTS/'SUMMARY.md'
    if lines[0] not in summary.read_text():
        with summary.open('a') as out: out.write('\n'+text)
    print(text,flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,s,p) for s,p in [('medical',8010),('novel',8011)]]
        runs=[j.result() for j in jobs]
    summarize(runs)
