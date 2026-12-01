# DRAG / ARM / InstructRAG-ICL 多基准批次

批次目录：`runs/agentic_suite_20260918/`。原始上游源码不改；基础设施适配与原实现差异均保存在 trace 的 provenance。

|数据集|题数|检索边界|
|---|---:|---|
|NQ-REAR|1000|完整 9633 passages 共享库|
|HotpotQA distractor|1000|每题独立 context|
|GraphRAG-Bench Medical|1000|共享 687 chunks|
|GraphRAG-Bench Novel|1000|共享 3264 chunks|
|2WikiMultihopQA dev|1000|每题独立 context|
|MSRS-Story test|260|共享 2795 chunks|
|LOCOMO|1540|10 个 conversation 各自独立，排除 C5|
|MAB-LME|300|5 个 context 各自独立，不是官方 LME full|

3 方法 × 8 子集，合计 21300 个问答。`manifest.json` 固定 qid、题目、gold、语料 hash；`ordered_alignment.json` 验证所有题目与 gold 的历史顺序完全一致。MAB 原 qid 在不同 context 重复，评测键增加 sample_id 前缀防碰撞。对话文档包括原 speaker、session timestamp 和 LOCOMO 图片 caption；不使用 event/session summary、gold evidence 或回答构造检索库。MSRS/GraphRAG 文档切块沿用 1800 chars、overlap 200。

## 执行

- 六个端口 7010–7015 均核验为 Qwen2.5-7B-Instruct、32768 服务上下文。API 调度 24 个独立 worker；每方法的本地输入/输出预算仍按其配置执行。
- DRAG 原生 E5-base-v2，查询/回答辩论各 1 轮，top3，query/passages 长度 128/180，FP32 mean-pool+normalize。7010 上已完成的 HotpotQA 1000 题直接复用；旧 q3/a3 结果不混入。
- InstructRAG-ICL 原版 2Wiki 的 2 个示例、BM25S top5；短答使用授权的 Final answer 字段，长答允许最终段落。修正原 formatter 把 batch size 当 prefix token 数的预算 bug，保留实际 prefix 和原来的右侧截断方向。最终字段允许 inline/Markdown 或明确的 `The short answer is:` 行；无标签非空响应保留完整输出评分，不猜测答案。机械解析修正记录于 trace，不修改原始 shard、不额外生成或参考 gold。
- MSRS DRAG 使用与已有基准一致的额外摘要读出，max_tokens=1024，额外调用计入成本。InstructRAG 的长答在同一次调用内输出。
- GPU7 新服务 7027 加载原方法的 E5 和 Snowflake，按模型/文本/前缀做内容 hash 缓存，不替换成 MiniLM，不额外给原方法加入 reranker。
- ARM 原生五阶段、beam5、扩展1/2/3、MIP k10、投票阈值 -0.11。共享库仍完整提供给原方法，Snowflake 候选文件按原接口保留 top min(50,N)。保留源数据句子字段；无句子字段的 corpus chunk/turn 作为单个证据单元（适配限制）。
- ARM 在 GPU6 使用原生 Transformers；GPU7 曾验证/试跑原生 ARM，但因实际显存争用导致 OOM 已撤下，成功样本保留，失败及未完成题重排，GPU7 留给 embedding。普通 completion API 无法替代其约束回调和全词表分数。两个隔离进程通过 CUDA IPC 共享一份只读权重，GPU forward 锁避免同时分配巨大 logits；各自 cwd、随机状态、上游全局状态独立。原完整 lm_head 投影后精确复制最后位置 logits，减少 CPU 搬运和 softmax；beam 规则未改。直接 last-token projection 检测出最大 0.0625 的 BF16 舍入差，未启用该优化。
- 原 GPU6 HotpotQA 在下一完整 checkpoint 后交接，保留 123 个已完成样本，其余进入队列；旧预测/trace 完整保留，RNG 在新进程重置，因此不是 bitwise 随机状态续跑。详见 `arm_handoff.json`。

## 结果与监控

API 队列 `queue.sqlite` 与 ARM 队列 `arm_queue.sqlite` 分开；每题立即写入 `shards/`，每组合完成后核对无漏题、无重复、问题/gold/hash 一致并重算评分，再归档到结果目录 predictions/metrics/traces，更新 `SUMMARY.md` 的独立批次章节。失败样本不从分母排除；未完成组合不报告最终成绩。

标准 QA 采用项目 EM/F1；长答增加与历史相同的 ROUGE-L、LCS precision/recall、长度及按题型指标。Memory 另用历史 AnswerSimplifier 原 prompt、temperature0.1、max_tokens150 补算 simplified EM/NLTK token-set F1，与 raw QA 指标分开。简化不提供 gold，逐题输出与 token 成本单独存档。没有新增 LLM judge 或语义模型分数。

```bash
.venv-arm/bin/python runs/agentic_suite_20260918/progress.py
```

运行入口：`manage.py`（API smoke/调度），`start_arm.py`（ARM smoke/调度），`handoff_arm6.py`（原进程 checkpoint 交接），`memory_eval.py`（Memory 独立评分），`publish.py`（验收归档）。日志在 `logs/`、`manager.log`、`arm7_full.log`、`arm6_full.log`。`RESULTS.md` 是上次发布快照。

用户已授权 API 推理完成后将空闲 7010–7014 的 GPU 转给 ARM，已执行：GPU0/1/2/3/5/6 共六份原生模型、每卡两个隔离 worker，合计 12 路；7015 保留回答/评测服务，GPU7 专供 embedding。旧端口由 CPU relay 转发至 7015，兼容已启动任务。`arm_farm.py` 负责调度与自动发布，`farm_status.json` 记录进度。补跑期间不展示该组合的旧成绩，完成后根据 shard 签名重新计分。
