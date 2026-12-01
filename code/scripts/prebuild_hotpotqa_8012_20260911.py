"""Prebuild future HotpotQA indexes separately, publish without overwriting any workspace."""
import copy
import ctypes
import errno
import json
import os
from pathlib import Path
import sys
import time

from scripts import run_graphrag_recovery_20260911 as recovery
r = recovery.runner
ROOT = recovery.ROOT


def publish(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux renameat2 RENAME_NOREPLACE: cannot overwrite a main-worker workspace.
    result = libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1)
    if result:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            return False
        raise OSError(code, os.strerror(code))
    return True


def main():
    state = json.loads((ROOT/'runs/overnight_20260910/state.json').read_text())
    task = next(t for t in state['tasks'] if t['dataset']=='hotpotqa' and t['method']=='GraphRAG Local')
    cmd = task['cmd']
    sys.argv = ['prebuild'] + cmd[cmd.index('--dataset'):]
    args = r.parse_args()
    args.llm_base_url = 'http://127.0.0.1:8012/v1'
    samples, _ = r.base._load_samples(args)
    target_root = Path(args.workspace_dir)/'hotpotqa'/'question-local'
    stage_root = ROOT/'workspaces/graphrag_prebuild_8012_20260911'
    prediction = Path(args.output_dir)/'predictions'/(task['rid']+'.jsonl')
    for sample in reversed(samples[600:]):
        done = {str(json.loads(line)['qid']) for line in prediction.read_text().splitlines() if line.strip()}
        qid = str(sample.qid)
        target = target_root/r._safe_id(qid)/'hotpotqa'/'n1'
        if qid in done or target.exists():
            continue
        item = copy.copy(args)
        item.workspace_dir = str(stage_root/r._safe_id(qid))
        workspace = Path(item.workspace_dir)/'hotpotqa'/'n1'
        started = time.perf_counter()
        try:
            if not (workspace/'index_complete.json').exists():
                workspace = r.base.prepare_workspace(item, [sample])
                r._configure_index_model(workspace, item)
                r.base.run_index(workspace, item)
                for name in ('entities','community_reports','text_units'):
                    if r.base.pd.read_parquet(workspace/'output'/f'{name}.parquet').empty:
                        raise RuntimeError(f'Empty {name}')
                (workspace/'index_complete.json').write_text(json.dumps({'index_wall_clock_s':time.perf_counter()-started,'prebuilt_port':8012}))
            settings_path = workspace/'settings.yaml'
            settings = r.base.yaml.safe_load(settings_path.read_text())
            for model in settings['completion_models'].values():
                model['api_base'] = 'http://127.0.0.1:8011/v1'
            settings_path.write_text(r.base.yaml.safe_dump(settings, sort_keys=False))
            print(json.dumps({'qid':qid,'published':publish(workspace,target),'seconds':time.perf_counter()-started}), flush=True)
        except Exception as exc:
            print(json.dumps({'qid':qid,'error':repr(exc)}), flush=True)
    print('PREBUILD_COMPLETE', flush=True)

if __name__=='__main__':
    main()
