import json
import os
import signal
import sys
from scripts import overnight_graph_ircot_20260910 as s

if '--hot-only' in sys.argv:
    for task in json.loads(s.STATE.read_text())['tasks']:
        if task['method']=='GraphRAG Local' and task['dataset']=='hotpotqa':
            s.stop_tree(task)
    raise SystemExit(0)
for pid, p in s.process_table().items():
    if 'scripts.resume_graph_ircot_20260911' in p['argv']:
        os.kill(pid, signal.SIGTERM)
if '--supervisor-only' in sys.argv:
    raise SystemExit(0)
for pid, p in s.process_table().items():
    if 'scripts.prebuild_hotpotqa_8012_20260911' in p['argv']:
        s.stop_tree({'pid':pid,'pid_start':p['start']})
state = json.loads(s.STATE.read_text())
for task in state['tasks']:
    if task['status'] == 'running':
        s.stop_tree(task)
print('Stopped owned recovery supervisor and workers; preserved predictions and caches', flush=True)
