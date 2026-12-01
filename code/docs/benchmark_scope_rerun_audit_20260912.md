# 7B 实验重跑范围审计（2026-09-12）

本次只检查代码、数据和结果文件，没有启动推理、改算法或重建索引。保留 Qwen2.5-7B-Instruct、原 MiniLM embedding；GraphRAG 只考虑 Local。NQ 暂按现有 NQ-REAR 解释；GraphRAG-Bench 分别统计 Medical 和 Novel。

## 如果新实验采用每个数据集内部的固定共享语料库

|方法|NQ-REAR|HotpotQA|GraphRAG-Bench Medical|GraphRAG-Bench Novel|2Wiki|MSRS-Story|
|---|---|---|---|---|---|---|
|Naive RAG|新跑|重跑|可复用|可复用，修复样本标识|重跑|新跑|
|Rerank RAG|新跑|重跑|可复用|可复用，修复样本标识|重跑|新跑|
|SubQuery RAG|新跑|重跑|恢复导出答案后复用|恢复导出答案并修复标识|重跑|新跑|
|Adaptive-RAG|新跑|重跑|恢复导出答案后复用|恢复导出答案并修复标识|重跑|新跑|
|RAPTOR|新跑|重跑|重跑|重跑|重跑|新跑|
|GraphRAG Local|重跑|重跑|重跑|重跑|重跑|新跑|
|ReAct|新跑|重跑|可复用|可复用，修复样本标识|重跑|新跑|
|IRCoT|重跑|重跑|重跑|重跑|重跑|新跑|
|RAT|新跑|重跑|可复用|可复用，修复样本标识|重跑|新跑|

共 54 个方法×数据子集组合，其中 12 组旧答案可有条件复用，42 组需要执行。MSRS 使用 test260 时，这 42 组为 33 组×1000 题和 9 组×260 题。此计数不是已启动任务，也不包括索引构建开销。

复用条件：沿用相同题目、语料内容与分块、模型、算法及回答提示词。旧 GraphRAG-Bench 为文件前 1000 条；如果重新随机抽样，必须按新样本清单逐题匹配并补跑缺失题。如果更改回答要求，旧答案不能代表新提示词的成绩。仅改指标可以离线重算。可复用判断针对语料范围和现存答案，不代表本次已对六个基线完成原论文一致性审计。

## 证据与原因

- HotpotQA 的 loader 提供每题自带候选段落；2Wiki 同样使用每题 context。`scripts/run_graphrag_bench.py::_uses_shared_corpus` 对 2Wiki 返回 false，即便上游另有去重 corpus_docs，实际方法仍按题建索引。切成共享语料会改变候选集合，必须重新检索和生成，不能只重新计算 F1。
- NQ-REAR 当前有 1000 题、9633 条共享语料。旧 Naive/Rerank 的 nq-html、nq-kb 与此不是同一实验协议；在结果目录中未找到其他七个指定方法的 NQ-REAR 完整结果。已有 GraphRAG Local、IRCoT PR2 的 1000 题属于旧实现。
- GraphRAG-Bench 当前 Medical 2062 题、Novel 2010 题，旧实验各取前 1000。loader 把对应子集的完整分块语料共享给所有问题。导出 JSON 中 context 只显示前 20 条，是 `_export_graphrag_json` 的展示截断，不是实际检索池只有 20 条。
- GraphRAG-Bench 六个基线×两个子集均找到 1000 个非空答案。Medical 有 1000 个唯一 ID，Novel 有 999 个唯一 ID、1000 个不同问题。按 `(原始 ID, 问题文本)` 多重集合核验，12 组均与当前前 1000 条完全匹配，参考答案无不匹配。SubQuery/Adaptive 四组的标准 prediction JSONL 缺失，但分类型导出 JSON 保留完整答案，可离线恢复；导出格式不保留完整运行错误字段，因此不据此断言调用过程中从未发生错误。
- Novel 第 330、872 条（从 1 开始）共用 `Novel-55f0c0e2`，分别询问 Aunt Katy Demitt 和 Samuel Pepys，是两个不同问题。新样本清单应分配唯一实验 ID，并保留原始 ID；不能按原始 ID 去重或做 resume。现存六组答案都包含这两个问题，不需为标识修复重新生成。
- RAPTOR、GraphRAG Local、IRCoT 最近完成的参考实现对齐只做了 HotpotQA 100 题验证；旧 reference_tree、official_local、ircot_pr2 名称不能证明使用当前算法。旧 RAPTOR 的建树/召回参数、GraphRAG 索引流程、IRCoT 检索推理路径均有变化，需按当前版本重新完成 1000 题。细节见 `docs/method_reference_recheck_20260912.md`；IRCoT 的初始化示例预裁剪仍有已知差异，应在正式批跑前冻结处理方案。
- MSRS-Story 本地 train/dev/test 分别为 250/125/260 题，all 为 635，chapter 文本文件 1138 个。不能获得 1000 道不同 test 题，即便混合所有划分也不足 1000。九个指定方法未找到已有结果；现有 MemoryOS test260 不属于此次方法清单。建议保持 test260，避免复制题目或混入训练集。

## 如果 HotpotQA、2Wiki 保留每题候选设置

两者各六个旧基线不因语料范围而强制重跑。2Wiki 六组均核验为 1000 行、1000 个唯一 ID、非空答案、无记录的 error。HotpotQA Naive/Rerank/ReAct/RAT 存在完整 1000 行结果；ReAct 另有一份 742 行中断结果，不能混用。HotpotQA SubQuery/Adaptive 的候选完整 run 缺预测 JSONL，仅见指标与轨迹，需先验证是否可以恢复最终预测，不能直接宣称可复用。三个新对齐方法仍需正式 1000 题实验。

## 正式执行前必须固定的协议

1. 确定 NQ 是否采用 NQ-REAR；NQ HTML、NQ-REAR、其他 NQ 检索集合不能混称一列结果。
2. 确定 HotpotQA、2Wiki 保留每题候选还是切换共享集合。共享意味着同一 benchmark 内各题各方法查同一固定库，不是把多个 benchmark 混成一个库。若采用候选段落并集，应明确标注为缩小的共享集合，不能称为官方全 Wikipedia 设置；不应只拼 gold/supporting 文档。抽取 1000 个问题与选择语料库应分别记录。
3. 固定问题清单、唯一实验 ID、语料清单/hash、分块及索引版本，随后决定哪些旧答案可逐题复用。共享 RAPTOR/GraphRAG 需按新库建树/图；保持 embedding 模型不代表旧的每题索引可以直接当共享索引。
4. 当前 RAPTOR 入口尚未支持 NQ/MSRS；GraphRAG Local、IRCoT 参考入口尚未支持 MSRS，需要接入现有 loader。MSRS 的长章节还需合理分段，不能直接落入 IRCoT 的过长段落过滤。
5. MSRS 是多参考摘要任务，GraphRAG-Bench 也含长答案；不能把仅名称/日期/yes-no的短答提示词无条件应用到所有数据集。应在同一数据集内统一九种方法的回答要求，并使用任务适合的指标。若统一回答要求改变旧 prompt，相应旧生成结果也需重跑。

机器可读文件：`runs/benchmark_scope_audit_20260912/inventory.json`，包含本次检查的结果绝对路径、行数、唯一 ID 数、空答案数以及 GraphRAG-Bench 逐问题匹配结果。源码依据：`src/ragbench/data/loaders/{hotpotqa,two_wiki_multihop,nq_rear,graphrag_bench,msrs}.py`，以及 `scripts/run_graphrag_bench.py`、三个参考实现入口。
