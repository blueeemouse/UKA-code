#!/usr/bin/env python3
"""Evaluate the updated 27B Mem0-G inputs with the Table 2 GPT judge."""
import json
from pathlib import Path
from run_llm_judge_suite import _load_manifest, _run_method

manifest = Path('results/llm_judge_inputs_mem0g_27b_reuse7b_20261130/manifest.json')
output = Path('results/llm_judge/mem0g_27b_reuse7b_gpt6_sol_20261130/full')
blocks = _load_manifest(manifest)
assert len(blocks) == 8 and all(len(b['methods']) == 1 and b['methods'][0]['name'] == 'Mem0-G' for b in blocks)
results = []
for block in blocks:
    method = block['methods'][0]
    print(f"Starting {block['benchmark']}: {method['predictions']}", flush=True)
    result = _run_method(block, method, output_dir=output,
        base_url='https://sudocode.us/v1', model='gpt-6-sol', workers=20,
        timeout=180, retries=2, max_tokens=512, limit=None, include_errors=False,
        cli_mab_source=None, cli_judge_protocol='unified_llm_score', resume=True)
    results.append(result)
    print(json.dumps({k: result[k] for k in ('benchmark','method','n_input','n_scored','n_errors','n_reused','score_percent')}, ensure_ascii=False), flush=True)
    attempted = result['n_llm_judged'] + result['n_reused']
    if result['n_errors'] >= 20 and result['n_errors'] / max(1, attempted) >= .10:
        raise SystemExit('Widespread judge errors detected; stopping for inspection.')
(output / 'suite_summary.json').write_text(json.dumps({'manifest':str(manifest),'model':'gpt-6-sol','methods':results},ensure_ascii=False,indent=2)+'\n')
print('All benchmark runs finished; inspect each summary for isolated errors.', flush=True)
