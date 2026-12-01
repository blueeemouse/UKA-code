"""Run the 27B/7B-native Mem0-G benchmark queue sequentially."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')
SOURCE = PROJECT / 'results/mem0_g_7b_native'
ARTIFACTS = RESULTS / 'artifacts/mem0_g_27b_reuse_7b_native_20261130'
GRAPHS = RESULTS / 'graph_states'
LOCAL_GRAPHS = Path('/raid5/lhz/neo4j/mem0g')
JOBS = [
    ('locomo', 'scripts/run_mem0_g_locomo.py', None, None, LOCAL_GRAPHS / 'locomo/qwen25-7b-8012/graph_state.json', True, 1540),
    ('mab_lme', 'scripts/run_mem0_g_longmemeval.py', None, None, LOCAL_GRAPHS / 'mab_lme/qwen25-7b-parallel-8007-8012/graph_state_reuse_partial_all.json', True, 300),
    ('hotpotqa', 'scripts/run_document_qa_memory.py', 'sample', 1000, GRAPHS / 'mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json', False, 1000),
    ('twowiki', 'scripts/run_document_qa_memory.py', 'sample', 1000, GRAPHS / 'mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3.json', False, 1000),
    ('nq_rear', 'scripts/run_document_qa_memory.py', 'shared', 1000, LOCAL_GRAPHS / 'nq-rear/qwen25-7b-8007/graph_state.json', True, 1000),
    ('msrs_story', 'scripts/run_document_qa_memory.py', 'shared', 260, LOCAL_GRAPHS / 'msrs-story/qwen25-7b-8007/graph_state.json', False, 260),
    ('medical', 'scripts/run_document_qa_memory.py', 'subset', 1000, GRAPHS / 'mem0_g_docqa_neo4j__graphrag_bench_medical__qwen25-7b__n1000__8011__isolated_20260918.json', False, 1000),
    ('novel', 'scripts/run_document_qa_memory.py', 'subset', 1000, GRAPHS / 'mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b__n1000__8011__isolated_20260919.json', False, 1000),
]

def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=False)
    (ARTIFACTS / 'configs').mkdir()
    (ARTIFACTS / 'mappings').mkdir()
    (ARTIFACTS / 'logs').mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'}
    for name, runner, scope, n_samples, graph, partial, expected in JOBS:
        run_id = f'mem0_g__{name}__qwen35-27b__reuse-7b-native__8013__20261130'
        metric = RESULTS / 'metrics' / f'{run_id}.json'
        prediction = RESULTS / 'predictions' / f'{run_id}.jsonl'
        if metric.exists() or prediction.exists():
            raise RuntimeError(f'Refusing to overwrite {run_id}')
        map_dest = ARTIFACTS / 'mappings' / f'{name}.json'
        shutil.copy2(SOURCE / f'{name}_mapping.json', map_dest)
        config = yaml.safe_load((SOURCE / f'{name}.yaml').read_text())
        config['method']['overrides']['vector_state_dir'] = str(map_dest)
        config_path = ARTIFACTS / 'configs' / f'{name}.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        cmd = [str(PROJECT / '.venv-mem0_g/bin/python'), '-u', str(PROJECT / runner), '--config', str(config_path), '--output-dir', str(RESULTS), '--run-id', run_id, '--llm-base-url', 'http://127.0.0.1:8013/v1', '--memory-llm-base-url', 'http://127.0.0.1:8013/v1', '--load-graph-state', str(graph)]
        if scope:
            cmd += ['--scope', scope, '--n-samples', str(n_samples), '--disable-thinking']
        if partial:
            cmd += ['--allow-partial-graph-state']
        started = time.time()
        print(f'START {run_id}', flush=True)
        with (ARTIFACTS / 'logs' / f'{name}.log').open('w') as log:
            process = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode or not metric.exists() or not prediction.exists():
            raise RuntimeError(f'{run_id} failed, exit={process.returncode}; see {name}.log')
        data = json.loads(metric.read_text())
        rows = [json.loads(line) for line in prediction.read_text().splitlines() if line.strip()]
        errors = sum(bool(row.get('error')) for row in rows)
        if len(rows) != expected or errors or data.get('prepare_errors', 0) or data.get('n_errors', 0):
            raise RuntimeError(f'{run_id} incomplete: rows={len(rows)}/{expected}, errors={errors}, metrics={data}')
        record = {'run_id': run_id, 'wall_seconds_including_process_startup': time.time() - started, 'predictions': len(rows), 'metrics_path': str(metric), 'graph_state': str(graph), 'mapping': str(map_dest)}
        with (ARTIFACTS / 'completed.jsonl').open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f'DONE {run_id} wall_seconds={record["wall_seconds_including_process_startup"]:.1f}', flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
