"""Resume the three interrupted GraphRAG jobs using the existing prediction files."""
import json
import shutil
import sys
from pathlib import Path
import yaml
from scripts import overnight_graph_ircot_20260910 as supervisor


def main():
    supervisor.PORTS = [8010, 8011, 8012]
    state = json.loads(supervisor.STATE.read_text())
    if '--adopt-workers' not in sys.argv and any(supervisor.alive(t) for t in state['tasks']):
        raise RuntimeError('Existing evaluation process still alive')
    backup = supervisor.RUN / 'restart_20260911_backup'
    backup.mkdir(exist_ok=True)
    for path in [supervisor.STATE, supervisor.REPORT]:
        target = backup / path.name
        if not target.exists():
            shutil.copy2(path, target)
    for task in state['tasks']:
        if '--adopt-workers' in sys.argv and supervisor.alive(task):
            continue
        if supervisor.complete(task):
            task['status'] = 'complete'
            continue
        if task['method'] != 'GraphRAG Local':
            raise RuntimeError('Unexpected incomplete IRCoT task')
        port = {'2wikimultihopqa':8010, 'hotpotqa':8011, 'graphrag-bench-novel':8012}[task['dataset']]
        task['port'] = port
        cmd = task['cmd']
        if '-m' in cmd:
            i = cmd.index('-m')
            cmd[i:i+2] = [str(supervisor.ROOT / 'scripts/run_graphrag_recovery_20260911.py')]
        cmd[cmd.index('--llm-base-url')+1] = f'http://127.0.0.1:{port}/v1'
        workspace = Path(cmd[cmd.index('--workspace-dir')+1]) / task['dataset']
        # Official CLI reads endpoints from persistent settings, not query args.
        for settings_path in workspace.rglob('settings.yaml'):
            settings = yaml.safe_load(settings_path.read_text())
            for model in settings['completion_models'].values():
                model['api_base'] = f'http://127.0.0.1:{port}/v1'
            for model in settings['embedding_models'].values():
                model['api_base'] = 'http://127.0.0.1:8013/v1'
            settings_path.write_text(yaml.safe_dump(settings, sort_keys=False))
        task.update(status='queued', attempts=0, retry_after=0, phase='full')
        for key in ['pid', 'pid_start', 'failed_at']:
            task.pop(key, None)
        supervisor.events(state, f"REBOOT_RESUME {task['id']} port={port}; original predictions/index/cache retained")
    state['parked_drivers'] = []
    supervisor.atomic(supervisor.STATE, json.dumps(state, indent=2))
    original_render = supervisor.render
    def render(current):
        original_render(current)
        content = supervisor.REPORT.read_text().replace('Qwen2.5-7B-Instruct，8010 / 8011；', 'Qwen2.5-7B-Instruct，8010 / 8011 / 8012；')
        content = content.replace('- 按 2026-09-11 新指示：IRCoT 立即在物理 GPU 6 / 8011 串行执行五组评测，不再等待 GraphRAG；8010 保留给 GraphRAG。失败最多尝试 3 次，保留部分结果。', '- 2026-09-11 关机恢复：IRCoT 五组均已完成；GraphRAG 2Wiki / HotpotQA / Novel 分别使用 8010 / 8011 / 8012 断点续跑。保留原 run ID（其中端口为历史标记）、预测、索引和缓存；每组失败最多重试 3 次。')
        content = content.replace('## 索引质量与异常', '## 索引质量与异常\n\n- 8012 在 Novel 完成后预建 HotpotQA 第 601–1000 题的索引；使用隔离目录与禁止覆盖的原子发布，主任务仍写入原预测文件。预建日志：`/raid5/zhiyangli/LLM-KnowledgeArena/logs/graph_prebuild_8012_20260911.log`。\n- 2026-09-11 恢复策略：建图失败时保留缓存重试，仅社区报告生成上限升至 4096 tokens，并使用 repetition_penalty=1.10（再次失败为 1.15）；最终 QA 参数不变。实际触发记录：`/raid5/zhiyangli/LLM-KnowledgeArena/runs/overnight_20260910/index_recovery_20260911.jsonl`。重复 JSON 截断时，仅社区报告 prompt 增加最多 3 条 findings、每条解释 60 词、引用最多 3 个 ID 的限制。仍失败时使用有长度限制的社区报告 JSON schema（最多 3 条 findings，解释最多 500 字符），仅用于失败题建图。该恢复设置与原始建图设置有差异。')
        supervisor.atomic(supervisor.REPORT, content)
    supervisor.render = render
    supervisor.main()

if __name__ == '__main__':
    main()
