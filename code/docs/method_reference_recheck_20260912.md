# 当前方法实现复核（2026-09-12）

范围为最近100题使用的三个入口：`scripts/run_graphrag_local_reference.py`、`scripts/run_raptor_eval.py`、`scripts/run_ircot_reference_eval.py`。本次只审核、运行行为测试并补充说明，没有修改算法或重跑QA。Qwen及MiniLM为用户要求保留的适配，GraphRAG短答为用户明确授权的例外。

|方法|结论|仍需披露的差异|
|---|---|---|
|GraphRAG Local|核心索引与Local检索直接调用Microsoft graphrag 3.1.0官方实现，基本对齐|最终短答prompt、本地模型/向量维度/调用参数、基准语料封装，以及缺报告时拒绝查询的额外完整性保护；不等于最早论文的完整实验设置|
|RAPTOR|核心建树与检索使用固定的未修改作者包，对齐程度高|MiniLM/Qwen替换、QA经聊天接口传输、固定随机种子和缓存封装、按题目候选语料建树；未复现论文原模型与数据实验|
|IRCoT|逐句推理与检索交替的主算法、结束条件和独立QA读者基本对齐|本地BM25近似Elasticsearch、候选语料范围、Qwen与tokenizer，以及未复刻的初始化示例预裁剪；不是完整作者程序的直接运行|

## GraphRAG Local

`reference_config`从官方GraphRagConfig出发；standard抽取、默认分块1200/100、Leiden/LCC、社区报告流程保留。`query_official`直接调用`graphrag.api.query.local_search`，实体/关系/报告/文本的召回及上下文分配由官方LocalSearchConfig处理，community_level=2。

默认`--answer-style short`仅替换最终QA提示词；`--answer-style official`恢复内置提示词。两种配置使用相同索引身份。最新同题实验已验证98题的索引hash及返回上下文完全一致。缺报告的2题属于运行完整性失败，不应误称当前100个索引全部可用。

此处对齐对象是官方Local源码；不声称复现原论文以社区全局摘要为重点的全部实验。[官方Local说明](https://microsoft.github.io/graphrag/query/local_search/)。

## RAPTOR

参考包为作者commit `7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`，UPSTREAM.json登记的14个文件全部通过SHA256校验。构建与检索直接使用该包：UMAP维度10、GMM软聚类与递归摘要、chunk/summary各100 tokens、最多5层、官方停止建层条件。

默认`top_k=0`在真正调用`answer_question`时被替换为所有节点数量，collapsed-tree跨层排序并填充2000-token预算。因此初始化配置中的`tr_top_k=5`不会把默认最终检索限制成5个节点。100题轨迹中89题使用摘要节点，99题检索超过5节点。

摘要及QA文字来自作者模型封装，Qwen/MiniLM是替换模型；QA使用Qwen聊天接口而非作者GPT3 completion接口。这是生成器适配，不能宣称逐token相同。[固定作者版本](https://github.com/parthsarthi03/raptor/tree/7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767)。

## IRCoT

参考commit `3c1820f698eea5eeddb4fba3c56b64c961e063e4`，登记的38个文件全部通过SHA256校验。移植保留：问题/最近有效推理句作为查询、BM25每轮6段、近重复与过长段落过滤、350词上下文格式、spaCy取第一句、最多10句/15段、答案标记或空生成退出，以及基于累积段落重新执行独立CoT读者。纯辅助函数通过与作者AST一致性测试。

仍有以下差异，尤其不能将提示词流程说成完全一致：

1. 本地BM25使用英文分词、停用词、Porter和标题/正文分字段打分，非作者Elasticsearch服务。分词、field norm、shard统计与排名不保证相同。当前HotpotQA使用题目自带10段候选，不是论文整库检索任务。
2. `vendor/ircot/commaqa/inference/prompt_reader.py::read_prompt`在初始化时估算测试长度，默认从示例末尾预裁剪；作者生成器随后调用`fit_prompt_into_given_limit`再次从头部裁剪。当前`IRCoTRAG._examples`没有第一阶段，`_prompt`只按实际输入从头部裁剪，并用Qwen tokenizer而非GPT2。最终示例组合可能不同，尚未量化该差异对成绩的影响。
3. 本地主动排除评测qid、证据单独超预算时抛错而非裁剪问题；答案标记匹配额外忽略大小写。这些是安全性/兼容性适配。

最近100题有84题首轮后新增证据，示例与评测qid无交集。这证明当前流程确实执行了交替检索，但不足以证明与作者程序完全等价。[固定作者版本](https://github.com/StonyBrookNLP/ircot/tree/3c1820f698eea5eeddb4fba3c56b64c961e063e4)。

## 验证与使用边界

- 当前重跑20项行为测试通过：IRCoT 11、RAPTOR 5、GraphRAG Local 4。RAPTOR因沙箱Numba缓存限制转至宿主环境运行后通过；没有运行新的模型评测。
- 固定源文件校验无不匹配。该校验验证已保存的参考文件未改动；不意味着本地适配器等同于所有作者代码。
- 旧GraphRAG可配置runner、`run_ircot_pr_eval.py`/`ircot_legacy.py`、Rerank-IRCoT及旧缓存仍有各自历史含义，不能把上述结论套到仓库内所有同名方法入口。
- 若要求更严格的源码一致性，IRCoT的两阶段示例压缩是仍需处理的明确项目；改变它后，应使用新run-id重新验证，现有100题成绩保持历史记录。
