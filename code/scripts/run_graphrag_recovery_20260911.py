"""Original snapshot runner with bounded recovery for malformed community reports."""
import datetime as dt
import json
from pathlib import Path
import sys
import time
import subprocess
import os

ROOT = Path('/raid5/zhiyangli/LLM-KnowledgeArena')
sys.path.insert(0, str(ROOT / 'runs/overnight_20260910/code'))
from scripts import run_graphrag_official_eval as runner

original_index = runner.base.run_index

def constrain_report(workspace):
    prompt = workspace / 'prompts/community_report_graph.txt'
    suffix = '\n\nAdditional output limits: Use at most 3 findings. Keep each explanation under 60 words. Each data citation may contain at most 3 IDs copied from the supplied tables. Never continue a numeric sequence or enumerate IDs. Close every JSON string, array and object.\n'
    text = prompt.read_text()
    if suffix not in text:
        prompt.write_text(text + suffix)
    with (ROOT/'runs/overnight_20260910/index_recovery_20260911.jsonl').open('a') as out:
        out.write(json.dumps({'time':dt.datetime.now(dt.timezone.utc).isoformat(), 'workspace':str(workspace), 'recovery':'bounded_community_prompt', 'max_findings':3, 'explanation_words':60, 'citation_ids':3})+'\n')


def recovering_index(workspace, args):
    settings_path = workspace / 'settings.yaml'
    settings = runner.base.yaml.safe_load(settings_path.read_text())
    for model in settings['completion_models'].values():
        model['retry'] = {'type':'exponential_backoff', 'max_retries':2}
    settings_path.write_text(runner.base.yaml.safe_dump(settings, sort_keys=False))
    bounded = workspace / 'bounded_report_schema_20260911.json'
    if '5ab4e3065542990594ba9cb4' in str(workspace):
        bounded.write_text(json.dumps({'reason':'repeated malformed community report', 'findings':3, 'explanation_chars':500}))
    previous_log = workspace / 'logs/indexing-engine.log'
    if previous_log.exists() and 'JSONSchemaValidationError' in previous_log.read_text(errors='replace'):
        constrain_report(workspace)
    for attempt in range(4):
        try:
            if bounded.exists():
                env = dict(os.environ)
                env['NLTK_DATA'] = '/raid5/zhiyangli/nltk_data:/raid5/zhiyangli/LLM-KnowledgeArena/workspaces/nltk_data'
                return subprocess.run([sys.executable, str(ROOT/'scripts/graphrag_bounded_reports_cli_20260911.py'), 'index', '--root', str(workspace), '--method', args.index_method], check=True, env=env, timeout=args.index_timeout)
            return original_index(workspace, args)
        except Exception:
            if attempt == 3:
                raise
            if attempt == 2:
                constrain_report(workspace)
                bounded.write_text(json.dumps({'reason':'repeated index failure', 'findings':3, 'explanation_chars':500}))
            settings_path = workspace / 'settings.yaml'
            settings = runner.base.yaml.safe_load(settings_path.read_text())
            model = settings['completion_models']['community_report_completion_model']
            model['call_args']['max_tokens'] = 4096
            model['call_args']['extra_body'] = {'repetition_penalty': min(1.15, 1.1 + attempt * 0.05)}
            settings_path.write_text(runner.base.yaml.safe_dump(settings, sort_keys=False))
            entry = {'time':dt.datetime.now(dt.timezone.utc).isoformat(), 'workspace':str(workspace), 'recovery_attempt':attempt+1, 'community_max_tokens':4096, 'community_repetition_penalty':min(1.15, 1.1+attempt*0.05)}
            with (ROOT / 'runs/overnight_20260910/index_recovery_20260911.jsonl').open('a') as out:
                out.write(json.dumps(entry)+'\n')
            print('INDEX_RECOVERY '+json.dumps(entry), flush=True)

runner.base.run_index = recovering_index
if __name__ == '__main__':
    raise SystemExit(runner.main())
