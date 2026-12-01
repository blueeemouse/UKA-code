# 一、本周工作概况

1. **围绕 LLM-KnowledgeArena 项目重新梳理 RAG / Memory / Agentic Search 的统一分类学设计。** 本周重点不是继续做单纯的“RAG 方法排行榜”，而是根据老板反馈，将已有实验重新组织为一个统一的 retrieval-augmented system design space。当前已将 Classic RAG、Advanced RAG、Agentic RAG 和 Memory RAG 放到统一框架下，从 knowledge substrate、retrieval policy、controller、state / memory、granularity 和 cost profile 等维度解释不同方法的差异，并整理成英文 LaTeX 草稿。
2. **补充整理部分已有实验结果，作为分类学设计的实证支撑。** 本周从已有 7B / 14B / 70B 实验中抽取了一部分关键结果，重点分析不同设计区域在不同任务类型上的表现差异：单跳事实问答更依赖检索精度，多跳问答更依赖迭代检索和图结构上下文，长答案任务更适合层次化或图结构知识组织，conversation memory benchmark 中 temporal / cross-session 类问题则更能体现 memory 方法的优势。
3. **推进 Medical_project 项目，初步比较 LightRAG、LLM-wiki 和 chunk RAG 的效果。** 本周继续围绕医疗数据分析项目做技术路线验证，在患者级 Markdown 知识库基础上，对 LightRAG、LLM-wiki 和普通 chunk RAG 的问答与报告生成效果进行了初步测试，重点观察三类方法在证据组织、实体关联、报告可读性和引用准确性上的差异。

# 二、本周工作内容

## 1. LLM-KnowledgeArena 统一分类学与设计空间整理

本周最主要的工作是重新梳理 LLM-KnowledgeArena 项目的研究定位。之前的实验结果主要以方法排行榜形式组织，例如 Naive RAG、Rerank RAG、GraphRAG、ReAct、IRCoT、RAT、Mem0、MemoryBank 等方法分别在不同 benchmark 上做横向比较。但老板希望项目不只是比较谁分数更高，而是把 RAG、Memory 和 Agentic Search 放进一个统一的系统设计空间中，分析不同设计选择在不同任务条件下的适用性。

因此，本周将方法重新映射到以下几个设计维度：

| 设计维度 | 关注问题 | 典型取值 |
|---|---|---|
| Knowledge Substrate | 外部知识以什么形式存在 | flat chunks、reranked chunks、summary tree、entity graph、episodic memory、archival memory |
| Retrieval Policy | 系统如何选择有用信息 | one-shot retrieval、rerank、decomposition、adaptive routing、iterative retrieval、agentic search、memory recall |
| Controller | 谁决定下一步计算过程 | fixed pipeline、LLM planner、LLM agent、memory manager |
| State / Memory | 回答过程中是否保存状态 | stateless context、sub-queries、observations、reasoning trace、draft、persistent memory |
| Granularity | 写入和检索的最小单元是什么 | chunk、sentence、turn、session、event、fact、summary、graph node |
| Cost Profile | 主要成本来自哪里 | reranker、LLM planning、多步生成、indexing、memory ingestion、memory extraction |

在这个框架下，当前方法不再只是按名称排列，而是被解释为统一设计空间中的不同代表点：

| Design Region | Representative Methods | Core Design Choice | Expected Strength | Common Limitation |
|---|---|---|---|---|
| Classic RAG | Naive RAG | flat corpus + one-shot retrieval | 单跳事实问答高效稳定 | 对多跳链接、语境缺失和长答案覆盖不足 |
| Advanced RAG | Rerank, SubQuery, Adaptive, RAPTOR, GraphRAG | 改进检索策略或知识组织 | 提升证据精度、覆盖率或结构化上下文 | 依赖任务结构，可能增加 rerank / index 成本 |
| Agentic RAG | ReAct, IRCoT, RAT | LLM 控制多步搜索和工作记忆 | 适合多步推理、约束复杂问题 | latency 和 token 成本高，容易发生错误传播 |
| Memory RAG | Mem0, Zep, A-MEM, Letta, MemoryBank, MemoryOS, MemoChat | 构造持久化记忆并召回 | 适合 temporal、cross-session、用户事实记忆 | ingestion / extraction 成本高，受 memory 粒度影响明显 |

同时，本周已经将这部分内容整理成英文 LaTeX 草稿，放在：

- `/raid5/zhiyangli/LLM-KnowledgeArena/sections/design_space_taxonomy.tex`

该文件目前包含完整的 taxonomy 说明和表格，不依赖额外 `tables/*.tex` 文件，后续可以直接迁移到论文的 Introduction、Methodology 或 Discussion 部分。

## 2. Meta-Llama-3-70B-Instruct 代表性 benchmark 结果整理与重新分析

为了让分类学设计不是停留在概念层面，本周还从之前已经完成的 Meta-Llama-3-70B-Instruct 全量实验中抽取了一部分代表性结果，重新按“任务需求对应系统设计选择”的角度进行整理。结果主要来自：

- `/raid5/zhiyangli/LLM-KnowledgeArena-Results/SUMMARY.md`
- `/raid5/zhiyangli/LLM-KnowledgeArena-Results/MEMORY_SUMMARY.md`
- `/raid5/zhiyangli/LLM-KnowledgeArena/main_result.tex`

本次选取的 70B 实验设置如下：

- **LLM model**: `/raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct`
- **LLM endpoint**: `http://127.0.0.1:8010/v1`
- **Embedding model**: `/raid5/zhiyangli/model/all-MiniLM-L6-v2`
- **覆盖方法**: Naive RAG、Rerank RAG、SubQuery RAG、Adaptive-RAG、RAPTOR、GraphRAG Hybrid、ReAct、IRCoT、RAT

### 2.1 代表性结果摘录

下面选取几个最能支撑分类学观点的 benchmark 结果，重点观察不同任务对系统设计的偏好：

| Benchmark | Method | EM | F1 / ROUGE-L | Avg Latency | Token | 观察角度 |
|---|---|---:|---:|---:|---:|---|
| HotpotQA | Rerank RAG | 62.80 | 76.98 F1 | 2,681ms | 764,687 | 70B 上证据重排带来的收益非常明显 |
| HotpotQA | IRCoT | 59.90 | 73.00 F1 | 4,316ms | 5,280,404 | 多步检索也有效，但 token 成本明显更高 |
| TriviaQA | Rerank RAG | 69.60 | 76.78 F1 | 417ms | 320,690 | 单跳事实问答中 rerank 是较好的准确率/成本折中 |
| 2WikiMultihopQA | IRCoT | 60.10 | 69.37 F1 | 4,134ms | 4,027,592 | 多跳任务中 reasoning-guided iterative retrieval 最强 |
| 2WikiMultihopQA | GraphRAG Hybrid | 50.80 | 58.83 F1 | 600ms | 1,492,703 | 图结构上下文有收益，同时成本低于 IRCoT |
| GraphRAG-Bench Medical | RAPTOR | 1.90 | 37.98 ROUGE-L | 1,727ms | 2,891,117 | 长答案任务更需要层次化上下文组织 |
| FRAMES localwiki | IRCoT | 30.81 | 40.27 F1 | 4,653ms | 802,914 | 复杂约束问答更适合迭代检索 |

这些结果可以支撑论文中的一个核心观点：RAG、Memory 和 Agentic Search 不应该被理解为互相替代的三类方法，而是统一 retrieval-augmented design space 中的不同区域。系统选择应根据任务需求决定：简单事实问答用轻量检索，多跳问题用迭代检索或图结构，长答案任务用层次化或图结构 memory，conversation temporal 问题则需要持久化记忆。

### 2.2 从结果反推系统设计选择

从上述结果可以看出，方法复杂度本身并不等价于效果提升。HotpotQA 和 TriviaQA 上，Rerank RAG 在 70B 下表现非常强，说明当基础模型能力足够强时，先把证据排序做准，往往比增加复杂的 agentic controller 更稳定。尤其 TriviaQA 更接近单跳事实问答，Rerank RAG 只需要 417ms 平均延迟和约 32 万 prompt tokens，就达到 69.60 EM / 76.78 F1；相比之下，多步 agentic 方法虽然更复杂，但不一定带来更高收益。

2WikiMultihopQA 呈现出另一种趋势。该任务更强调跨段落、多实体、多跳证据链接，因此 IRCoT 的 accumulated reasoning memory 和 iterative retrieval 明显更有价值，达到 60.10 EM / 69.37 F1。不过 IRCoT 的成本也较高，平均延迟达到 4,134ms，prompt tokens 超过 400 万。GraphRAG Hybrid 虽然分数低于 IRCoT，但平均延迟只有 600ms，说明图结构上下文可以作为一种更低成本的多跳证据组织方式。

GraphRAG-Bench Medical 则说明长答案任务不适合只看 EM/F1。RAPTOR 在该任务上的 EM 只有 1.90，但 ROUGE-L 达到 37.98，说明它更擅长覆盖长答案中的关键信息。这个结果也支持分类学中的一个判断：当任务目标从“抽取一个短答案”转向“生成覆盖充分的解释性答案”时，hierarchical memory / summary tree 这类 knowledge substrate 会比普通 flat chunk retrieval 更合适。

FRAMES localwiki 上 IRCoT 表现最好，说明复杂约束类问题需要更强的多步检索和中间状态维护。但从成本看，IRCoT 和 RAT 这类 agentic / iterative 方法不适合作为所有任务的默认方案，更适合作为复杂问题的专门路线。

### 2.3 Memory benchmark 中的关键发现

本周也重新阅读和整理了 memory benchmark 的结果。最重要的发现是：Memory 方法在 temporal 和 cross-session 问题上体现出范式级优势，而不是单个方法偶然更强。

以 LOCOMO temporal 类问题为例，已有分析显示：

- 7B 下 RAG 方法在 temporal 类问题上整体较弱，RAG mean F1 约为 0.078；
- Memory 方法 mean F1 约为 0.242，约为 RAG 的 3 倍；
- 主要原因不是模型不会推理，而是 RAG 检索到的 turn 往往缺少 timestamp，导致模型无法把 `yesterday`、`last year`、`next month` 等相对时间换算成绝对日期；
- Memory 方法如果在 memory unit 中显式保存时间戳和事件语境，就能让单条 memory 更自足，更适合 temporal QA。

这个现象对论文叙事很重要，因为它说明 memory 的价值不只是“多存一些东西”，而是改变了知识单元的构造方式：从孤立 passage 变成带有时间、说话人、事件上下文的可检索记忆。

## 3. Medical_project：LightRAG、LLM-wiki 和 chunk RAG 初步对比

本周第三项工作是继续推进 Medical_project。该项目目标是基于患者多源医疗记录，生成面向患者或医生的综合分析报告，包括病情摘要、检查检验重点、治疗经过、风险提示、饮食和生活建议、复诊问题清单等。

前期已经完成了患者级 Markdown 数据整理：从医疗 Excel 的多 sheet 信息中抽取患者基本信息、门诊病案、住院病案、检查报告、检验报告、医嘱、手术记录、病理报告、病程记录等内容，并按患者主索引号整合为独立 Markdown 文件。本周主要在此基础上测试不同检索增强路线。

### 3.1 三种技术路线

| 方法 | 核心思路 | 初步观察 |
|---|---|---|
| Chunk RAG | 将患者 Markdown 按文本块切分后进行向量检索 | 实现最简单，适合直接查找某个检验项、诊断或医嘱，但跨 sheet 汇总能力有限 |
| LightRAG | 在 chunk 基础上构建实体和关系，用图增强检索 | 更适合发现诊断、检查、用药和病程之间的关联，但图构建质量受医疗实体抽取影响 |
| LLM-wiki | 将患者记录整理成更结构化的 wiki-style knowledge space | 报告生成可读性更好，适合按疾病、检查、治疗、风险等主题组织知识，但需要设计稳定的页面 schema |

### 3.2 初步测试结论

从初步效果看，普通 chunk RAG 在局部事实检索上比较稳定，例如查询某个检查结果、某条医嘱或某次诊断时，通常可以较快定位到原始记录。但当问题需要跨多个 sheet 汇总，例如“患者当前主要风险是什么”“检查结果和诊断之间是否一致”“住院期间治疗过程如何变化”时，chunk RAG 容易只召回局部片段，报告结构不够完整。

LightRAG 的优势在于能够把医疗实体和关系显式组织起来，例如疾病、症状、检查、检验指标、药物、手术和时间节点之间的关系。它对于多源记录整合更有潜力，尤其适合发现“诊断-检查-治疗”之间的关联。但当前也存在两个问题：第一，医疗文本中实体抽取和关系抽取需要更稳定的 schema；第二，如果图结构中出现错误边或泛化实体，最终回答可能被无关关系带偏。

LLM-wiki 的思路更适合报告生成。相比直接检索原始 chunk，LLM-wiki 可以先把患者资料整理成更清晰的主题页面，例如“基础信息”“主要诊断”“检查检验异常”“治疗经过”“用药情况”“风险提示”“饮食建议”“复诊问题”等，再基于这些页面进行检索和生成。这样生成的报告结构更自然，也更容易对齐医生或患者的阅读需求。当前需要继续探索的是 wiki 页面 schema 如何设计，以及如何保留原始证据引用，避免结构化整理过程中丢失关键细节。

# 三、下周工作计划

1. **继续推进分类学论文草稿。** 下周会继续完善 RAG / Memory / Agentic Search 的统一设计空间表述，并把已有主结果表转化为按任务类型和设计选择展开的分析。
2. **继续整理关键实验现象。** 重点补充几个能够支撑分类学观点的代表性结果和 case，例如 temporal 问题中的 memory 优势、多跳任务中的 IRCoT / GraphRAG 表现，以及不同方法的成本差异。
3. **继续推进 Medical_project。** 下周会继续比较 chunk RAG、LightRAG 和 LLM-wiki 在患者报告生成任务上的效果，并尝试整理 1-2 个较完整的 demo 报告。

# 四、当前问题与风险

1. **分类学还需要进一步收敛。** 当前设计空间已经能覆盖主要方法，但需要避免维度过多导致叙事发散。后续应围绕“knowledge substrate + controller + state/memory”三条主线压缩表达。
2. **不同 benchmark 的指标口径不完全一致。** QA benchmark 主要用 EM/F1，GraphRAG-Bench 更适合 ROUGE-L / token recall，Memory benchmark 使用 simplified EM/F1。写论文时需要明确说明，不能把所有指标直接当成同一种能力。
3. **Medical_project 当前仍处于小样本验证阶段。** LightRAG 和 LLM-wiki 的初步效果主要来自少量患者样本观察，后续需要固定问题集和人工评价标准，才能形成更可信的比较。
