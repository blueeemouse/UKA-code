# I11：GraphRAG No-Graph-Expansion

## 目的与改动

复用主表修复后的 GraphRAG Local，检验图已经构建后，利用邻接/归属关系选取证据是否比直接检索同类记录更有帮助。不是与 Naive RAG 比较，也不是移除构图或删除关系文本。

实现入口：

- `scripts/graphrag_i11.py`：直接检索上下文适配器、无社区实体读取、配对名额校准。
- `scripts/run_graphrag_i11.py`：读取历史任务的 workspace、prompt 和配置，对原 GraphRAG/I11 做 query-only 配对推理。
- `scripts/encode_i11_records.py`：用本地 MiniLM 在 CPU 编码新增直接访问索引。
- `tests/test_graphrag_i11.py`：独立于在线模型的逻辑测试。

## 哪些部分保留

同一份知识图谱、实体向量库、源文本、关系描述、按 level=2 读取的社区报告；无社区实体保留；实体种子检索；各类 token 预算；原版 local context 的逐种子加入及超限回退逻辑；表格上下文格式、回答 prompt、模型、temperature 和输出上限。

读取实体采用 `(level <= 2) OR level IS NULL`，而不是把 level 设为 None，以免同时放开高层社区归属。六道 smoke 的基线 messages 已与主表历史 trace 完全对齐。

## 哪些候选入口被替换

|原入口|I11|
|---|---|
|按内部/外部关系以及相邻实体的连接数选取关系|直接对关系端点名称与原关系描述编码、按问题相似度选取|
|按种子实体的社区归属匹配报告|直接检索当前 level 允许访问的报告文本|
|按种子实体的 text_unit_ids 找来源，并按关系数排序|直接检索 workspace 内现有原文片段|
|按实体 subject 匹配 claims（若有）|直接检索现有 claim 文本|

实体种子不变。直接检索只在对应 workspace 的记录中进行，不引入其他问题或其他会话的语料。原始记录正文不改写，关系字段可以显示在上下文中，但不能用于再次发现邻居。当前实现没有后续来源扩展。

底层官方渲染代码通过独立函数命名空间复用；仅替换关系候选 selector 和 claims selector/renderer，不修改已安装包或模块全局变量。社区和 Sources 继续调用官方渲染函数。

## 相同候选名额如何实现

原 Local 的 `top_k_relationships` 不是最终关系数：内部关系优先保留，再追加最多 `top_k_relationships * 种子数` 条外部关系。为了避免因少给候选导致偏差，配对准备步骤使用原选择规则计算每个种子前缀的候选数量，并计算原社区/来源候选数。

I11 只接收这些数量和共同的实体种子，不接收图选出的关系、来源或社区 ID。每个记录类型用直接余弦检索填入相同名额。社区 rank 门槛也保留。后续 token packing 决定实际放入多少条，长度不同可能导致实际条数不同。

这是**名额匹配的配对消融**，并非完全独立于图的部署方案：名额校准本身读取原图，需要单独记录成本。`offline_budget_calibration_ms` 不包含在在线 context latency 中，不应据此宣称整个 I11 工作流没有图访问开销。后续正式批跑可预先固化这些校准结果。

## 新增向量访问索引

使用 `/raid5/zhiyangli/model/all-MiniLM-L6-v2`，CPU，归一化向量及余弦排序。同分按记录 ID 稳定排序。MiniLM 最大输入为 256 个模型 token，长文本编码采用模型自身的截断策略；提供给 reader 的原记录内容保持不变。

新增索引存放在本次输出目录 `direct_indexes/`，不会写入原图目录。索引输入包含记录 ID 和原文本；按输入及模型路径生成缓存键，元数据保存输入 SHA256、模型路径、编码时间、记录数、维度对应数组以及文件大小。原图/配置前后做哈希检查。

## 运行

```bash
/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python -m unittest tests.test_graphrag_i11 -v

/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python scripts/run_graphrag_i11.py \
  --datasets hotpotqa 2wikimultihopqa --n 3 \
  --llm-base-url http://127.0.0.1:7010/v1 \
  --output-dir runs/i11_smoke_20260923/another_fresh_run
```

默认任务来源为 `runs/graphrag_retained_full_20260921/tasks.json`，沿用其逐题索引与主表配置。`--n` 为每个 workload 的题数。输出已有 predictions 时拒绝覆盖。`--context-only` 可只验证上下文。此入口当前按顺序运行配对 smoke，并非多卡并发调度器。

## 已完成 smoke

结果：[REPORT.md](../runs/i11_smoke_20260923/paired_final/REPORT.md)。HotpotQA 3 题、2Wiki 3 题，原方法/I11 共 12 次生成，0 错误；9 项单元测试通过。原图哈希不变，基线输入与主表历史 trace 完全一致。

|数据集|原 GraphRAG EM/F1 %|I11 EM/F1 %|
|---|---:|---:|
|HotpotQA（3 题）|66.67 / 66.67|33.33 / 33.33|
|2Wiki（3 题）|66.67 / 66.67|66.67 / 66.67|

这是实现与执行验证，不作为正式质量或效率结论。本次无 claims；claims 路径仅有合成单元测试覆盖。共享大语料和记忆 benchmark 尚未进行此 I11 smoke。生成使用 temperature=0，基线与 I11 分别发起新请求；服务可能存在前缀缓存，少量生成耗时不支持加速结论。

记录隔离：直接索引持有独立记录副本，避免原方法关系选择器临时写入的 `links` 属性影响 I11 上下文；该临时拓扑属性不作为 I11 的选择依据或新增字段。
