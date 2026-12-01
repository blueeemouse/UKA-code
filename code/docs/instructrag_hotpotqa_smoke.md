# InstructRAG-ICL HotpotQA smoke

2026-09-18：1 题流程通过，非完整基准结果；回答错误，原生 Accuracy、原始输出 EM/F1 均为 0。未启动 1000 题。

## 方法与适配边界

- 上游：`/raid5/zhiyangli/CompareMethod/InstructRAG`，commit `8147bbc6a4794b15145183cb8b26761b74efed76`；上游源文件未修改。
- 选择无需训练的 **InstructRAG-ICL**，不是 FT 版。直接调用原 `data_utils.py` 的提示词构造及 `metrics.py` 的评分函数，保留 `rag.json` 自然语言指令、示例问答 rationale、top-5 文档与原文档排序逻辑。
- 原仓库不提供 HotpotQA 配置；使用作者数据包 `dataset/2WikiMultiHopQA/demos.json` 的 2 个 rationale 示例做跨数据集迁移，未用 HotpotQA 测试答案制作示例，未重新生成 Qwen 自蒸馏示例。这不是原论文同模型、同数据集的严格复现。
- HotpotQA distractor validation 的每题候选文档以 BM25S 0.2.0 默认参数检索 top-5，替代作者预计算检索文件；语料范围及检索实现属于适配项。
- Llama3 替换为 7010 上的 Qwen2.5-7B-Instruct，仅将两处 chat 分隔符替换为 Qwen 格式。通过 completions API 发送原构造 prompt；temperature=0、seed=42，总上下文预算 4096，生成上限为剩余上下文且不超过 4096。使用 Qwen EOS 停止。
- 保留原版解释型输出，没有短答案提取或额外 QA 步骤。原生 Accuracy 检查标准答案是否出现在规范化 rationale 中；基准 EM/F1 对完整 rationale 评分，两者不可混作同一指标，也不能把长解释 EM/F1 直接当成短答案方法的公平比较。

## 执行与产物

运行环境复用 `.venv-arm`，不改依赖；tokenizer/BM25 在 CPU，生成使用现有 7010 服务。依赖快照：`runs/instructrag_smoke_20260918/environment.txt`。本任务不影响 GPU6 上 ARM。

```bash
.venv-arm/bin/python -u -m scripts.run_instructrag_hotpotqa \
  --n 1 \
  --run-id instructrag_icl__hotpotqa__n1__2wiki_demos_bm25top5__7010__20260918
```

默认数据：`/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet`，沿用基准 loader 的首题顺序。再次运行须使用新 run-id，避免覆盖结果。

作者示例通过 `runs/instructrag_smoke_20260918/fetch_demos.py` 从 README 所链接数据包按 HTTP Range 提取，保存在 `runs/instructrag_smoke_20260918/author_data/demos.json`；同目录记录 archive listing。trace 记录 demo 与源文件 SHA256、完整 prompt、输出、检索分数、接口用量和停止原因。

结果根目录：`/raid5/zhiyangli/LLM-KnowledgeArena-Results`；以下均使用上述 run-id：

- `predictions/<run-id>.jsonl`：原始预测。
- `metrics/<run-id>.json`：基准指标和原生 Accuracy。
- `traces/<run-id>.jsonl`：完整轨迹及配置溯源。
- `instructrag_native/<run-id>/result.json`、`metrics.json`：原作者格式输出与评分。
- 本地日志：`runs/instructrag_smoke_20260918/smoke.log`。

## 结果与检查

| 项目 | 结果 |
|---|---:|
| 完成 / 错误 | 1 / 0 |
| 原生答案出现 Accuracy | 0% |
| 原始 rationale EM / F1 | 0% / 0% |
| 单题延迟 | 2017.61 ms |
| 运行耗时（不含初始化） | 2.019 s |
| 输入 / 输出 token | 1373 / 131 |
| finish_reason | stop |

题目 ID `5a8b57f25542995d1e6f1371`：Scott Derrickson 和 Ed Wood 是否同国籍，标准答案 `yes`。模型先说不是同国籍，解释两人均为美国人，最后又以 `no` 回答；存在否定方向和结论矛盾。检索未选中 Scott Derrickson 本人词条，选中了 Doctor Strange 电影条目；模型据美国电影推断导演国籍，证据也不充分。单题不足以归因到 prompt 或判断总体效果，故保持方法不变，原样保存失败案例。

检查通过：新文件语法编译、真实 API smoke、预测非空且无异常、源文件 SHA256 一致、两个示例各出现一次、5 个文档进入原格式化流程、Qwen chat 分隔符生效且没有残留 Llama3 分隔符、未超过 4096 上下文、上游 git 工作区干净。


## 2026-09-18：用户授权统一最终答案格式

新增 `--answer-format final`；默认 `raw` 保留此前运行方式。仅在原 query_prompt 后追加通用格式说明，要求简要解释后以 `Final answer: <short answer>` 结束，短答案仅包含实体、日期、数字或简短短语，是非题输出 yes/no。不改作者示例、检索、模型或采样参数。完整 prompt 与 rationale 保留在 trace；确定性解析最后一行用于 EM/F1，不使用 gold 做答案提取。未符合格式时预测为空、记录解析失败，运行检查会报错，不能静默丢弃样本。

复测命令：

```bash
.venv-arm/bin/python -u -m scripts.run_instructrag_hotpotqa --n 10 --answer-format final --run-id instructrag_icl__hotpotqa__n10__finalanswer_v1__7010__20260918
```

10/10 正常完成并成功解析：短答案 EM 70%，F1 75.7143%，原生全文答案出现率 80%；总耗时 6.962 秒，平均 695.53 ms，输入/输出 token 16357/632。第 2、8 题仍错误，第 5 题 Greenwich Village 与标准 Greenwich Village, New York City 部分匹配。模型在第 3、6 题仅输出最终答案，其余保留解释；新增格式要求实际影响了回答内容与长度。

与上一轮相同 10 题逐项校验：ID、检索文档与分数一致；新 prompt 删除新增格式说明即与旧 prompt 完全相同。此前原始 rationale EM/F1 为 0%/3.3103%，不能把差值视作纯推理提升，因为生成和评分口径同时改变。尚未开始 1000 题。新指标、预测、轨迹与原生结果按新 run-id 保存在同一结果根目录，旧结果不覆盖。
