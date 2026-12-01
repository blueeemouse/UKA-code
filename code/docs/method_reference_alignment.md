# GraphRAG Local、RAPTOR、IRCoT 算法对齐

2026-09-12。遵照本次要求，继续使用现有 Qwen2.5-7B-Instruct 和 MiniLM embedding。对齐算法，不切换 embedding、不试图复现论文模型规模与原始语料实验。

## 当前入口

|方法|入口|对齐基准|
|---|---|---|
|GraphRAG Local|`python -m scripts.run_graphrag_local_reference`|安装的 Microsoft `graphrag==3.1.0`，官方标准索引与 `graphrag.api.query.local_search`|
|RAPTOR|`python -m scripts.run_raptor_eval`|`vendor/raptor` 中固定的作者源码 `7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`|
|IRCoT|`python -m scripts.run_ircot_reference_eval`|作者源码 `3c1820f698eea5eeddb4fba3c56b64c961e063e4` 的逐句检索控制流程与原始示例|

`run_ircot_hotpotqa.py`、`run_ircot_triviaqa.py` 已指向新入口。通用 GraphRAG-Bench/FRAMES runner 中的 IRCoT 分支也改用 BM25、完成式续写和参考参数，需明确指定转移使用的作者示例集。历史 `run_ircot_pr_eval.py` 明确读取 `ircot_legacy.py`，保留原PR快照行为及hash，用于解释旧成绩；Rerank-IRCoT仍用其原有提示词，不混入本次IRCoT修改。

`run_graphrag_official_eval.py` 是保留的历史可配置runner，其默认模式已改为仅Local；新对齐实验请使用上表专门入口，避免继承历史索引压缩设置。旧query-fix/community比较脚本继续保留其历史含义。

## 算法变更

### GraphRAG Local

- 新建索引从官方 `GraphRagConfig` 默认值出发，执行 `standard` 工作流。使用内置抽取/摘要/社区报告提示词，不复制历史受限提示词。
- 恢复官方默认chunk1200/overlap100、社区报告输入预算8000/输出目标2000、默认Leiden/LCC设置。保留原MiniLM并显式设置全部向量schema维度384。
- 直接调用官方Local API，实体与报告使用同一个`community_level=2`；不再把实体adapter单独传`None`。
- 官方 `LocalSearchConfig` 控制实体/关系/文本/报告召回与上下文分配。经用户授权，最终QA默认`--answer-style short`，使用`prompts/graphrag_short_answer.txt`仅输出答案，不附解释、引用或标题；这是明确披露的评测适配。`--answer-style official`恢复内置Local提示词。该选项仅作用于查询，不改变索引身份或检索参数。
- 独立新索引目录、完整配置/语料hash、成功标记。缺社区报告则拒绝标记完成；不同配置不能默默复用旧索引。
- `--workspace-manifest`是显式查询已有索引的选项，其历史settings hash会记录，且标为`explicit-existing-index`，不冒充新默认索引。

### RAPTOR

- 从Git对象复制并固定未修改作者包；运行前校验源码hash。与外部CompareMethod里dimension=2的修改版隔离。
- 恢复UMAP降维dimension=10、GMM软聚类、递归摘要建树及作者停止建层条件。默认leaf chunk100 tokens、摘要100 tokens、最多5层；保留MiniLM。
- 按论文collapsed-tree策略，对全部层节点排序，选取至2000-token预算。`--top-k 0`表示无额外5节点截断；正值或`--leaf-only`会显式标为ablation。
- 摘要使用作者原提示词；QA使用作者GPT3 QA提示词文本，经现有Qwen聊天接口生成。模型传输/生成模型替换保留为已披露适配。
- 新缓存`.raptor_reference_cache`包括dimension、摘要模型/提示词、源码hash、依赖版本、分块/层数/随机种子等构建身份；加载前校验metadata与pickle内容hash。老缓存不会被误用。
- `--summary-model`与回答`--llm-model`独立，默认仍Qwen7B。仅改回答模型或检索预算不改变树身份；改摘要模型/建树参数会产生新树。不同摘要模型服务可用`--summary-base-url`指定。

### IRCoT

- 从dense恢复为标题+正文两字段BM25；默认每步6段、最多10句、累积最多15段。
- 使用作者公布的HotpotQA/2Wiki few-shot文本、官方prompt set 1/2/3的15个示例集合。动态按实际模型token预算移除示例；主入口排除本次评测qid，避免示例答案泄漏。
- 复核补充：当前未逐步复刻作者的两阶段示例压缩。作者`read_prompt`先根据估算长度从示例尾部预裁剪，生成前再按实际输入从头部裁剪；本地仅执行后一步，并使用Qwen tokenizer计数。示例文本/集合/顺序来自作者，但最终保留的示例子集不保证相同。严格源码复现仍需补齐此项；现有100题成绩对应当前单阶段实现。
- 恢复作者的推理句过滤、WH词过滤、近重复段落判定及350词证据格式化。这些纯函数从作者源码逐字提取并有AST一致性测试；段落超过600词按作者逻辑跳过。
- 用spaCy英文模型截取第一句；答案标记或空生成退出，最多10步。达到15段后不再append，修复25→26越界。
- Qwen使用`/completions`保留作者原本的续写语义；不是把每轮续写提示词当成聊天指令重新生成。下一轮用最近有效推理句检索。
- 最终QA读者按作者IRCoT-QA配置，从累积证据重新生成CoT/Direct答案，不把检索阶段推理直接作为读者证据。答案抽取支持有/无冒号的原始标记。
- 原论文没有NQ/Medical/Novel/TriviaQA的这些作者示例。对它们必须显式传`--prompt-dataset hotpotqa`或`2wikimultihopqa`，记录为示例迁移，不标成原论文原数据集配置。

本地BM25实现保留正IDF、k1=1.2、b=.75、英文停用词/Porter及标题正文分字段评分；它的分词、field norm与shard统计不保证逐位等于Elasticsearch。若需要精确作者检索服务，可指定`--retriever-url`和`--retrieval-corpus`，直接调用作者`/retrieve`协议。默认仍使用原benchmark候选语料，避免悄悄改变任务为开放语料检索。作者算法超参数K最终应按独立dev集选择，这里采用发布Hotpot配置的6，不用本批验证题调参。

## 运行方法

在仓库根目录执行。GraphRAG和IRCoT使用`graphrag`环境；RAPTOR使用`raptor`环境。所有运行必须使用新run-id。

```bash
# IRCoT英文切句和近重复比较依赖；不会下载/替换embedding
/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python -m pip install --target .reference_deps -r requirements-ircot-reference.txt

/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python -m scripts.run_ircot_reference_eval --dataset hotpotqa --n 100 --llm-base-url http://127.0.0.1:8010/v1 --run-id ircot_reference_hotpotqa_100

/raid5/zhiyangli/anaconda3/envs/raptor/bin/python -m scripts.run_raptor_eval --dataset hotpotqa --n 100 --device cpu --llm-base-url http://127.0.0.1:8011/v1 --run-id raptor_reference_hotpotqa_100

/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python -m scripts.run_graphrag_local_reference --dataset hotpotqa --n 100 --llm-base-url http://127.0.0.1:8012/v1 --embed-base-url http://127.0.0.1:8013/v1 --run-id graphrag_local_reference_hotpotqa_100
```

初次对齐只做了小规模功能验收。随后已按要求运行HotpotQA同题100题，Qwen与MiniLM保持不变：RAPTOR为51.00% EM / 63.30%项目F1，IRCoT为47.00% / 63.16%，GraphRAG Local为0.00% / 8.99%。GraphRAG有98题回答、2题社区报告缺失，经同配置重试后仍失败，按0分计入100题分母；长回答和引用也影响裸EM/F1，分数不等于语义正确率。完整前后对照、原始预测、严格官方评分口径与失败记录见[100题报告](/raid5/zhiyangli/LLM-KnowledgeArena-Results/Reference_Aligned_Compare100_20260912/REPORT.md)。

RAPTOR使用新参考树缓存；GraphRAG严格默认索引使用独立工作区，之前补建的201个副本保留。GraphRAG入口支持`--sample-offset`按原始题序分片；本次4个独立进程并行，分片合并前核对qid、问题、答案与代码hash。仅HotpotQA完成本轮100题，尚未扩展至2Wiki或NQ。

用户随后授权调整最终回答格式。短答版在同题100题上为43.00% EM / 52.06%项目F1；98个完整索引hash与98题返回上下文均与原版完全一致，只有QA提示词变化。此前2题索引失败仍按0分计入，未重建索引。平均成功回答2词、无Data引用，新增查询错误0；报告见[短答100题对照](/raid5/zhiyangli/LLM-KnowledgeArena-Results/GraphRAG_Reference_Short100_20260912/REPORT.md)。上方首次原版提示词的0.00% / 8.99%是保留的历史结果；重现该配置需显式指定`--answer-style official`。

## 验证与结果含义

- 单元/行为测试：IRCoT 11项，RAPTOR 5项，GraphRAG Local 4项。测试检查真实跨轮证据扩展、上限、退出、示例排除、原函数一致性、跨层>5节点检索、缓存失效、官方参数/API、不完整报告拒绝及短答仅修改查询提示词。
- 真实本机Qwen验收：IRCoT HotpotQA/2Wiki各1题；RAPTOR建树查询1题，再以新run-id复用相同树；GraphRAG先从官方默认流程建图查询1题，再验证默认索引复用。
- 逐次记录：`runs/method_alignment_20260912/final_smoke/verification.json`；测试入口在`tests/unit/test_*reference*.py`；自动smoke脚本`scripts/verify_method_alignment.py`使用固定新输出目录，重复使用前需换目录/run-id。
- 验收不等于准确率提升。保留作者提示词后可能输出解释、引用或完整句，裸EM/F1可能低于先前自定义短答适配；原始输出完整保留，未按测试答案裁剪或调优。旧100/1000题成绩不自动成为本版本成绩。

参考：[Microsoft Local](https://microsoft.github.io/graphrag/query/local_search/)、[RAPTOR作者代码](https://github.com/parthsarthi03/raptor)、[RAPTOR论文](https://arxiv.org/html/2401.18059v1)、[IRCoT作者代码](https://github.com/StonyBrookNLP/ircot)、[IRCoT论文](https://arxiv.org/html/2212.10509v1)。固定版本、文件hash及许可证见`vendor/*/UPSTREAM.json`与相应LICENSE。
