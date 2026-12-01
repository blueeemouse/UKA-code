"""Single-owner two-port scheduler, resume watchdog, and atomic living results report."""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path('/raid5/zhiyangli/LLM-KnowledgeArena')
RUN=ROOT/'runs/overnight_20260910'
RESULTS=Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')
REPORT=RESULTS/'GraphRAG_Local_IRCoT_PR2_20260910.md'
STATE=RUN/'state.json'
SNAPSHOT=RUN/'code'
PYTHON='/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python'
EMBED_PYTHON='/raid5/zhiyangli/anaconda3/envs/raptor/bin/python'
PORTS=[8010,8011]
MAX_ATTEMPTS=3
INTERVAL=60
STALL_SECONDS=3600
children={}


def now():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def atomic(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(value);temp.replace(path)
def events(state,message):
    entry=f'{now()} {message}';state.setdefault('events',[]).append(entry);print(entry,flush=True)
    state['events']=state['events'][-100:]
def proc(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text();parts=text[text.rfind(')')+2:].split()
        argv=Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')
        return {'state':parts[0],'ppid':int(parts[1]),'start':parts[19],'argv':argv}
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None
def alive(task):
    p=proc(task.get('pid',0))
    return bool(p and p['state']!='Z' and str(p['start'])==str(task.get('pid_start')))
def process_table():
    return {int(p.name):item for p in Path('/proc').iterdir() if p.name.isdigit() and (item:=proc(int(p.name)))}
def external_port_busy(port,ignore=None):
    for pid,p in process_table().items():
        if pid==ignore:continue
        argv=p['argv']
        for index,arg in enumerate(argv[:-1]):
            if arg=='--llm-base-url' and re.search(rf':{port}(?:/|$)',argv[index+1]) and p['state']!='Z':return pid
    return None

def stop_tree(task):
    if not alive(task):return
    table=process_table();targets={task['pid']}
    while True:
        extra={pid for pid,p in table.items() if p['ppid'] in targets}
        if extra<=targets:break
        targets|=extra
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        for pid in sorted(targets,reverse=True):
            p=proc(pid)
            if p and pid in table and p['start']==table[pid]['start']:
                try:os.kill(pid,sig)
                except ProcessLookupError:pass
        if sig==signal.SIGTERM:time.sleep(2)


def rows(path):
    if not path.exists():return [],0
    result=[];bad=0
    for line in path.read_text().splitlines():
        if not line.strip():continue
        try:result.append(json.loads(line))
        except json.JSONDecodeError:bad+=1
    return result,bad

def paths(task,smoke=False):
    rid=task['rid']+('_smoke' if smoke else '')
    return RESULTS/'predictions'/f'{rid}.jsonl',RESULTS/'metrics'/f'{rid}.json'

def complete(task,smoke=False):
    pp,mp=paths(task,smoke)
    if not mp.exists():return False
    try:
        rr,bad=rows(pp);m=json.loads(mp.read_text());expected=1 if smoke else 1000
        return (not bad and len(rr)==expected and len({x['qid'] for x in rr})==expected
                and not any(x.get('error') for x in rr) and int(m.get('n',0))==expected and not m.get('errors'))
    except (OSError,ValueError,KeyError):return False


def command(task,phase):
    if task['method']=='IRCoT':
        cmd=[PYTHON,'-u','-m','scripts.run_ircot_pr_eval','--dataset',task['dataset'],
             '--n','1' if phase=='smoke' else '1000','--llm-base-url',f"http://127.0.0.1:{task['port']}/v1",
             '--run-id',task['rid']+('_smoke' if phase=='smoke' else ''),'--expected-core-sha256',task['core_sha256']]
    else:cmd=task['cmd']
    return cmd


def repair_partial(task,phase,state):
    pp,_=paths(task,phase=='smoke')
    if not pp.exists():return
    data=pp.read_bytes();lines=data.splitlines(keepends=True);offset=0
    for index,line in enumerate(lines):
        if line.strip():
            try:json.loads(line)
            except (ValueError,UnicodeDecodeError):
                if index!=len(lines)-1:raise RuntimeError(f'Corrupt non-final prediction line: {pp}')
                backup=pp.with_suffix(pp.suffix+f'.partial-{int(time.time())}');backup.write_bytes(data)
                pp.write_bytes(data[:offset]);events(state,f"Saved interrupted final line to {backup.name}");return
        offset+=len(line)
    if data and not data.endswith(b"\n"):
        with pp.open("ab") as out:out.write(b"\n")


def launch(task,state):
    phase='smoke' if task['method']=='IRCoT' and not task.get('smoke_ok') else 'full'
    repair_partial(task,phase,state)
    task['attempts']=task.get('attempts',0)+1;task['phase']=phase
    log=Path(task['log'])
    env=dict(os.environ);env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    cmd=command(task,phase)
    with log.open('a') as out:
        out.write(f'\nSUPERVISOR {now()} attempt={task["attempts"]} phase={phase} command={json.dumps(cmd)}\n');out.flush()
        process=subprocess.Popen(cmd,cwd=SNAPSHOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    children[task['id']]=process;p=proc(process.pid)
    task.update(status='running',pid=process.pid,pid_start=p['start'],last_progress=time.time(),started_at=now(),last_activity=0)
    events(state,f"START {task['id']} phase={phase} port={task['port']} pid={process.pid}")


def monitor_running(task,state):
    if task['id'] in children:children[task['id']].poll()
    if alive(task):
        candidates=[Path(task['log'])]
        pp,_=paths(task,task.get('phase')=='smoke');candidates.append(pp)
        candidates.extend(Path(p) for p in task.get('activity_logs',[]))
        activity=max([p.stat().st_mtime for p in candidates if p.exists()]+[0])
        if activity>task.get('last_activity',0):task.update(last_activity=activity,last_progress=time.time())
        if time.time()-task.get('last_progress',time.time())>STALL_SECONDS:
            events(state,f"STALL {task['id']}: no file progress for 60 min; stopping owned process tree")
            stop_tree(task)
        else:return
    phase=task.get('phase','full')
    if complete(task,phase=='smoke'):
        if phase=='smoke':
            task.update(smoke_ok=True,status='queued',attempts=0);events(state,f"SMOKE_OK {task['id']}")
        else:
            task.update(status='complete',completed_at=now());events(state,f"COMPLETE {task['id']}")
        return
    try:tail=Path(task['log']).read_text(errors='replace')[-1200:]
    except OSError:tail='No log available'
    task['last_error']=tail
    if task.get('attempts',0)<MAX_ATTEMPTS:
        task.update(status='queued',retry_after=time.time()+120);events(state,f"RETRY_PENDING {task['id']}: exit without complete valid metrics")
    else:
        task.update(status='failed',failed_at=now());events(state,f"FAILED {task['id']} after {MAX_ATTEMPTS} attempts; preserved partial files")


def embedding_ready(state):
    import requests
    try:
        response=requests.get('http://127.0.0.1:8013/v1/models',timeout=5);response.raise_for_status();return True
    except requests.RequestException:pass
    if time.time()-state.get('embed_restart',0)<120:return False
    for p in process_table().values():
        if 'scripts/serve_openai_embeddings.py' in p['argv'] and '8013' in p['argv'] and p['state']!='Z':return False
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='7'
    with (RUN/'embedding.log').open('a') as out:
        process=subprocess.Popen([EMBED_PYTHON,'-u',str(ROOT/'scripts/serve_openai_embeddings.py'),'--device','cuda:0','--port','8013'],env=env,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    state['embed_restart']=time.time();events(state,f'EMBED_RESTART pid={process.pid}, physical GPU 7');return False


def render(state):
    lines=['# GraphRAG Local 与 IRCoT PR #2 统一评测', '',f'最后检查：{now()}（UTC）；每 60 秒自动检查。',
           '', '## 实验设置', '',
           '- 模型：Qwen2.5-7B-Instruct，8010 / 8011；每个模型端口同一时间最多一个评测任务。',
           '- Embedding：all-MiniLM-L6-v2，物理 GPU 7，API 8013。',
           '- 每组 1000 题。NQ 使用 NQ-REAR 完整 9633 篇共享语料；GraphRAG-Bench Medical/Novel 使用完整共享语料；HotpotQA distractor / 2Wiki dev 使用各题候选文档。',
           '- GraphRAG：官方 Local，standard 实体关系抽取与社区报告；不再调用 Global。原有 Medical/Novel 结果与续跑均保留。',
           '- IRCoT：合并提交 ab9cbc06（PR #2 / abadff16），核心算法与原始 prompt 不改；top_k=10，max_steps=4，max_context_docs=25，CoT 96 tokens；短答案 128、GraphRAG-Bench 512 tokens；共享语料 embedding 复用。',
           '- 代码快照：`'+str(SNAPSHOT)+'`；任务清单与状态：`'+str(STATE)+'`。',
           '- 按 2026-09-11 新指示：IRCoT 立即在物理 GPU 6 / 8011 串行执行五组评测，不再等待 GraphRAG；8010 保留给 GraphRAG。失败最多尝试 3 次，保留部分结果。',
           '- EM/F1 与长答案 ROUGE-L 为仓库指标，未运行官方完整 judge 套件。GraphRAG token 计数缺失表示 N/A，不是 0。',
           '- 延迟口径：GraphRAG query 延迟不含建图；IRCoT answer 延迟不含 prepare，索引/准备成本单独记录。恢复后的 wall time 仅表示最近运行段，不能当作累计总成本。',
           '', '## 当前进度', '', '| 方法 | 数据集 | 状态 | 有效预测 | 端口 | 最近文件更新 UTC | 日志 |', '|---|---|---|---:|---:|---|---|']
    for task in state['tasks']:
        pp,mp=paths(task);rr,bad=rows(pp);stamp=dt.datetime.fromtimestamp(pp.stat().st_mtime,dt.timezone.utc).isoformat(timespec='seconds') if pp.exists() else '—'
        status={'queued':'排队','running':'运行中','complete':'完成','failed':'失败'}.get(task['status'],task['status'])
        if task.get('phase')=='smoke' and task['status']=='running':status+='（单题验证）'
        lines.append(f"| {task['method']} | {task['dataset']} | {status} | {len(rr)}/1000"+(f' + {bad} 行不完整' if bad else '')+f" | {task.get('port','—')} | {stamp} | `{task['log']}` |")
    lines+=['', '## 已完成结果', '', '| 方法 | 数据集 | EM | F1 | ROUGE-L | Token P / R | 平均延迟 ms | Prompt / Completion tokens | 预测 JSONL | Metrics JSON |', '|---|---|---:|---:|---:|---|---:|---|---|---|']
    for task in state['tasks']:
        if task['status']!='complete' or not complete(task):continue
        pp,mp=paths(task);m=json.loads(mp.read_text());lf=m.get('long_form',{})
        rouge=f"{lf['rouge_l']:.2%}" if lf else '—'
        pr=f"{lf['token_precision']:.2%} / {lf['token_recall']:.2%}" if lf else '—'
        tokens=' / '.join(str(m.get(k)) if m.get(k) is not None else 'N/A' for k in ['prompt_tokens_total','completion_tokens_total'])
        lines.append(f"| {task['method']} | {task['dataset']} | {m['em']:.2%} | {m['f1']:.2%} | {rouge} | {pr} | {m['avg_latency_ms']:.1f} | {tokens} | [JSONL]({pp}) | [JSON]({mp}) |")
    lines+=['','## 索引质量与异常','',
            '- Medical 既有图索引记录 3 个最终失败请求；Novel 既有图索引记录 26 个最终失败请求。流程完成不代表社区报告完全无缺失；这项限制随结果保留。']
    for task in state['tasks']:
        if task.get('last_error'):lines+=['',f"### {task['id']} 最近异常",'```',task['last_error'].replace('```','')[ -1200:],'```']
        for path in task.get('activity_logs',[]):
            p=Path(path)
            if p.exists() and 'indexing-engine' in path:
                tail=p.read_text(errors='replace')[-5000:]
                progress=[line for line in tail.splitlines() if 'progress:' in line or 'Workflow' in line]
                if progress:lines.append(f"- {task['id']}：`{progress[-1][:220]}`")
    lines+=['','## 监控事件','',*['- '+e for e in state.get('events',[])[-18:]],'']
    atomic(REPORT,'\n'.join(lines))


def initialize():
    state=json.loads((RUN/'plan.json').read_text());state['created_at']=now();state['events']=[]
    # Park obsolete parents so their tmux panes cannot hang up adopted workers.
    for pid,expected in state.pop('old_drivers',[]):
        p=proc(pid)
        if p and any(expected==arg for arg in p['argv']):
            os.kill(pid,signal.SIGSTOP)
            state.setdefault('parked_drivers',[]).append({'pid':pid,'pid_start':p['start']})
            events(state,f'Parked replaced scheduler PID {pid}; retained worker children')
    for task in state['tasks']:
        if complete(task):task['status']='complete';continue
        if task.get('pid'):
            p=proc(task['pid'])
            if p and task['dataset'] in p['argv'] and 'scripts.run_graphrag_official_eval' in p['argv']:
                task.update(pid_start=p['start'],status='running',phase='full',attempts=1,last_progress=time.time())
                events(state,f"ADOPT {task['id']} pid={task['pid']} port={task['port']}")
            else:task['status']='queued'
    return state


def main():
    lock=(RUN/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(STATE.read_text()) if STATE.exists() else initialize()
    events(state,'Supervisor running; port exclusivity and 60-second reporting enabled')
    while True:
        try:
            for task in state['tasks']:
                if task['status']=='running':monitor_running(task,state)
            ready=embedding_ready(state)
            graph_pending=any(t['method']=='GraphRAG Local' and t['status'] not in ['complete','failed'] for t in state['tasks'])
            if not graph_pending:
                for driver in state.get('parked_drivers',[]):
                    if alive(driver):
                        os.kill(driver['pid'],signal.SIGTERM)
                        os.kill(driver['pid'],signal.SIGCONT)
                state['parked_drivers']=[]
            for port in PORTS:
                if any(t['status']=='running' and t.get('port')==port for t in state['tasks']):continue
                if not ready or external_port_busy(port):continue
                candidates=[t for t in state['tasks'] if t['status']=='queued' and time.time()>=t.get('retry_after',0)
                            and ((t['method']=='GraphRAG Local' and t.get('port')==port)
                                 or (t['method']=='IRCoT' and port==8011))]
                if not candidates:continue
                task=candidates[0]
                # Existing graph run IDs/configs retain their original ports for resumability.
                if task['method']=='GraphRAG Local':
                    candidates=[t for t in candidates if t.get('port')==port]
                    if not candidates:continue
                    task=candidates[0]
                else:
                    task['port']=port
                    if '__PORT__' in task['rid']:task['rid']=task['rid'].replace('__PORT__',f'__{port}__')
                launch(task,state)
            state['last_check']=now();atomic(STATE,json.dumps(state,indent=2));render(state)
            if all(t['status'] in ['complete','failed'] for t in state['tasks']):
                events(state,'All tasks terminal; see complete results and any failures.');atomic(STATE,json.dumps(state,indent=2));render(state);break
        except Exception:
            events(state,'SUPERVISOR_ERROR '+traceback.format_exc()[-1600:]);atomic(STATE,json.dumps(state,indent=2));render(state)
        time.sleep(INTERVAL)


if __name__=='__main__':main()
