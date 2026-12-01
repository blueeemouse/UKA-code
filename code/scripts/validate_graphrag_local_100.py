"""Query-only GraphRAG validation against the exact same historical IRCoT qids."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_graphrag_eval as base
from scripts.graphrag_local_query import serialize_context

RESULTS = Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    scores = [base.best_score(row['prediction'], row['gold_answers']) for row in rows]
    return {**base.aggregate([s[0] for s in scores], [s[1] for s in scores]),
            'avg_latency_ms': sum(row['latency_ms'] for row in rows) / len(rows),
            'errors': sum(bool(row.get('error')) for row in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=['hotpotqa', '2wikimultihopqa', 'nq-rear'])
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--workspace-manifest', type=Path)
    args = p.parse_args()
    assert 0 < args.n <= 100
    output = args.output_dir.resolve()
    for name in ['predictions', 'metrics', 'traces', 'metadata']:
        (output / name).mkdir(parents=True, exist_ok=True)
    state = json.loads((ROOT / 'runs/overnight_20260910/state.json').read_text())
    tasks = {t['method']: t for t in state['tasks'] if t['dataset'] == args.dataset}
    old_path = RESULTS / 'predictions' / (tasks['GraphRAG Local']['rid'] + '.jsonl')
    ircot_path = RESULTS / 'predictions' / (tasks['IRCoT']['rid'] + '.jsonl')
    selected = read_rows(old_path)[:args.n]
    assert len(selected) == args.n
    qids = [r['qid'] for r in selected]
    assert len(set(qids)) == args.n
    ircot_all = read_rows(ircot_path)
    assert len({r['qid'] for r in ircot_all}) == len(ircot_all)
    ircot_map = {r['qid']: r for r in ircot_all}
    matched = [ircot_map[qid] for qid in qids]
    for old, other in zip(selected, matched):
        assert old['question'] == other['question']
        assert old['gold_answers'] == other['gold_answers']
        assert not old.get('error') and not other.get('error')
    traces = {r['qid']: r for r in read_rows(RESULTS / 'traces' / (tasks['GraphRAG Local']['rid'] + '.jsonl'))}
    old_metric = json.loads((RESULTS / 'metrics' / (tasks['GraphRAG Local']['rid'] + '.json')).read_text())
    workspaces = {r['qid']: Path(traces[r['qid']].get('workspace') or old_metric['workspace']) for r in selected}
    before = None
    rebuild = None
    if args.workspace_manifest:
        import yaml
        rebuild = json.loads(args.workspace_manifest.read_text())
        assert rebuild['dataset'] == args.dataset and rebuild['community_rebuilt']
        assert rebuild['qids'][:args.n] == qids
        source_meta = Path(rebuild['source_manifest'])
        before_meta = json.loads(source_meta.read_text())
        assert before_meta['include_unclustered_entities'] and before_meta['community_level'] == 2
        assert before_meta['query_code_sha256'] == sha(ROOT / 'scripts/graphrag_local_query.py')
        assert before_meta['prompt_sha256'] == sha(ROOT / 'prompts/graphrag_short_answer.txt')
        before_path = source_meta.parent.parent / 'predictions' / (before_meta['run_id'] + '.jsonl')
        before = read_rows(before_path)[:args.n]
        for old, row in zip(selected, before):
            assert all(old[k] == row[k] for k in ['qid', 'question', 'gold_answers'])
        assert len(before) == args.n
        new_workspaces = {qid: Path(rebuild['workspaces'][qid]) for qid in qids}
        for qid, new in new_workspaces.items():
            old = workspaces[qid]
            marker = json.loads((new / 'index_complete.json').read_text())
            assert marker['missing_reports'] == 0 and marker['source_tables_unchanged']
            for table in ['entities', 'relationships', 'text_units']:
                assert sha(old / 'output' / f'{table}.parquet') == sha(new / 'output' / f'{table}.parquet')
            old_cfg, new_cfg = [yaml.safe_load((w / 'settings.yaml').read_text()) for w in [old, new]]
            assert old_cfg.get('local_search') == new_cfg.get('local_search')
            for key in ['model', 'call_args']:
                assert old_cfg['completion_models'][old_cfg['local_search']['completion_model_id']].get(key) == new_cfg['completion_models'][new_cfg['local_search']['completion_model_id']].get(key)
        workspaces = new_workspaces
    # Require complete cached indexes; this driver cannot start indexing.
    for ws in set(workspaces.values()):
        assert (ws / 'index_complete.json').exists(), ws
        for name in ['entities', 'relationships', 'communities', 'community_reports', 'text_units']:
            assert (ws / 'output' / f'{name}.parquet').exists(), (ws, name)
    rid = f'graphrag_local_retained_short__{args.dataset}__qwen25-7b-instruct__n{args.n}__{args.port}__20260912'
    if rebuild:
        rid = rid.replace('local_retained', 'local_rebuilt_retained')
    prompt = ROOT / 'prompts/graphrag_short_answer.txt'
    manifest = {'run_id': rid, 'qids': qids, 'selection': 'first n rows of original GraphRAG run; IRCoT matched by qid and exact question/gold',
                'source_predictions': str(old_path), 'source_sha256': sha(old_path),
                'ircot_predictions': str(ircot_path), 'ircot_sha256': sha(ircot_path),
                'prompt': str(prompt), 'prompt_sha256': sha(prompt),
                'query_code_sha256': sha(ROOT / 'scripts/graphrag_local_query.py'),
                'include_unclustered_entities': True, 'community_level': 2,
                'index_rebuilt': False, 'missing_community_reports_rebuilt': False,
                'llm_base_url': f'http://127.0.0.1:{args.port}/v1', 'embed_base_url': 'http://127.0.0.1:8013/v1',
                'workspaces': {k: str(v) for k, v in workspaces.items()}}
    if rebuild:
        manifest.update(index_rebuilt=True, missing_community_reports_rebuilt=True,
                        workspace_manifest=str(args.workspace_manifest.resolve()),
                        before_predictions=str(before_path), before_sha256=sha(before_path))
    meta = output / 'metadata' / f'{rid}.json'
    if meta.exists():
        raise RuntimeError('Use a fresh output directory; existing validation is preserved.')
    meta.write_text(json.dumps(manifest, indent=2))
    for label, rows in [('original', selected), ('ircot_matched', matched)]:
        (output / 'predictions' / f'{rid}__{label}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    if before is not None:
        (output / 'predictions' / f'{rid}__before_community.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in before))
    call_args = SimpleNamespace(query_method='local', include_unclustered_entities=True,
        local_search_prompt=str(prompt), llm_base_url=manifest['llm_base_url'],
        embed_base_url=manifest['embed_base_url'], community_level=2, response_type='Single Short Answer')
    rows = []
    start = time.perf_counter()
    with (output / 'predictions' / f'{rid}.jsonl').open('x') as pred, (output / 'traces' / f'{rid}.jsonl').open('x') as trace:
        for old in selected:
            ws = workspaces[old['qid']]
            prediction, context, latency = base._query(ws, call_args, SimpleNamespace(question=old['question']), None, base.UsageCounter())
            if not prediction.strip():
                raise RuntimeError(f"Empty answer: {old['qid']}")
            em, f1 = base.best_score(prediction, old['gold_answers'])
            row = {**old, 'prediction': prediction, 'em': em, 'f1': f1, 'latency_ms': latency, 'error': None}
            rows.append(row)
            pred.write(json.dumps(row, ensure_ascii=False) + '\n'); pred.flush()
            trace.write(json.dumps({'qid': old['qid'], 'workspace': str(ws), 'context': serialize_context(context)}, ensure_ascii=False) + '\n'); trace.flush()
            if len(rows) == 1 or len(rows) % 10 == 0:
                print(json.dumps({'dataset': args.dataset, 'done': len(rows), 'n': args.n, **summarize(rows)}), flush=True)
    result = {'run_id': rid, 'dataset': args.dataset, 'n': args.n,
              'fixed': summarize(rows), 'original': summarize(selected), 'ircot': summarize(matched),
              'wall_clock_s': time.perf_counter() - start, 'prompt_tokens_total': None, 'completion_tokens_total': None,
              'latency_note': 'GraphRAG includes query setup/table loading; excludes original indexing. IRCoT latency reused from historical matched rows; not controlled speed comparison.',
              'manifest': str(meta), 'predictions': str(output / 'predictions' / f'{rid}.jsonl')}
    if before is not None:
        result['before_community'] = summarize(before)
    (output / 'metrics' / f'{rid}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
