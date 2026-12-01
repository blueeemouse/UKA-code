# 三卡评测挂载计划

状态：仅规划，尚未启动模型、实验或后台调度器。依据 `benchmark_scope_rerun_audit_20260912.md`，复用 GraphRAG-Bench 六个基线×两个子集的 12 组答案，其余暂排 42 组。MSRS 用 test260；其余每个子集 1000 题。模型固定 Qwen2.5-7B-Instruct，embedding 保持原模型，GraphRAG 仅 Local。

## 三条队列

|逻辑卡|初始工作|任务数|本队列完成后的工作|
|---|---|---:|---|
|A：普通方法|Naive、Rerank、SubQuery、Adaptive、ReAct、IRCoT、RAT|30|领取尚未开始的 GraphRAG 数据集|
|B：RAPTOR|每个数据子集完整建树及问答|6|领取尚未开始的 GraphRAG 数据集|
|C：GraphRAG|每个数据子集完整建图、社区报告及 Local 问答|6|持续消费 GraphRAG 队列|

A 的 30 组 = NQ/HotpotQA/2Wiki/MSRS 各 7 组 + Medical/Novel 各 1 组 IRCoT。B、C 各覆盖 NQ、Medical、Novel、MSRS、HotpotQA、2Wiki。

逻辑卡尚未绑定物理 GPU 编号或端口。启动前核对用户可用的三张卡及现有进程，将卡号、服务 PID、模型名、endpoint 写入运行 manifest；不能根据一次利用率为零就回收其他任务的服务。每卡一个独立 7B 服务，前两张切换为 GraphRAG 时复用该卡服务，仅切换客户端 Python 环境与任务。MiniLM 尽量走共享 CPU embedding 服务/缓存，避免占用第四张卡；CPU 吞吐不足时再在这三张卡内安排。

## 优先级与具体顺序

第一阶段优先现有 loader 已定义共享语料的四个子集：NQ-REAR、GraphRAG-Bench Medical、GraphRAG-Bench Novel、MSRS-Story。这里“共享”指一个数据子集内所有问题与方法查同一固定语料集合，不混合不同 benchmark。

- A：优先 NQ 的 Naive → Rerank → SubQuery → Adaptive → ReAct → IRCoT → RAT；之后 Medical/Novel 的 IRCoT，再跑 MSRS 七种方法。某任务入口尚未就绪时，先领取其他已就绪的共享任务，不占着 GPU 等代码。IRCoT/RAT 虽归普通队列，仍是多轮推理，不能视作单次短答的耗时。
- B：先 Novel → Medical（已有共享入口），随后 NQ → MSRS（补接入口后）。每个数据集只建一棵共享树，1000/260 个问题复用该树；不要每题重建。
- C：先 NQ-REAR，尽早启动已知耗时较长的图索引。其余共享 GraphRAG 任务放入公共队列，暂定 Novel → MSRS → Medical；前两张卡完成各自队列后也从这里领取。MSRS 排名为语料规模推断，并非已有实测；可在首次构建吞吐记录后调整未开始任务顺序。

第二阶段是 HotpotQA、2Wiki。用户尚未明确是否切换共享库，不能默默把旧 question-local 设置当共享实验。若切换共享库，先固定共享 corpus manifest 再纳入三条队列；若保留 distractor，重新按审计清单核减 A 中可复用的旧基线任务，B/C 仍执行新对齐实现。优先级采用“先领取已就绪的第一阶段任务，再领取第二阶段任务”，不会暂停已经开始的工作。

若 A/B 本队列已就绪任务跑完，而剩余项等待协议或入口接入，可暂时领取一个完整 GraphRAG 任务；等待项变为就绪后，在该 GraphRAG 任务完成的边界返回本队列。默认不抢占进行中的索引。

## GraphRAG 接力机制

1. 调度单位默认是“一个数据子集：索引构建 → 完整性校验 → Local 问答 → 结果校验”。A/B/C 使用同一份任务状态账本，领取时加锁，状态为 pending/running/complete/failed/blocked，并记录 owner、PID、心跳及输出路径。
2. 只有 pending 且依赖满足的任务可以领取。同一个 workspace 同时只允许一个建图进程；不同数据集使用独立目录。正在运行的图任务不因另一张卡空闲而被重启或复制。
3. 索引必须包含可用的实体、关系、文本单元、社区及完整社区报告，通过校验后才能标记 index-ready。Local-only 仍保留官方 Local 所需的社区报告，不跳过报告换取速度。
4. 若所有未开始的数据集都已被领取，只剩一个图任务：建图阶段不能简单分成三份各建一个图，否则改变共享图/社区。空闲卡可以等待或做结果检查；不能宣称此时仍有三倍加速。
5. 最后一个任务若已建图完成、问答尚多，可以在实现只读分片查询后分配三卡，统一读取冻结索引，按唯一实验 ID 分问题，日志和预测各写独立路径，最终合并校验。当前 runner 尚不能直接当作自动安全分片调度器，必须先补齐与验证再启用。
6. GraphRAG 当前索引身份包含配置里的服务地址；换卡查询应通过已有显式 workspace manifest 机制或经验证的只读查询入口覆盖 endpoint。不能简单改变 `--llm-base-url` 后重新进入建图路径，否则可能触发索引身份不一致。

## 启动前准备

- 固定每个数据集的题目清单、语料 manifest/hash、分块方案、prompt 与算法版本。Novel 两个不同问题的原始 ID 冲突要用唯一实验 ID 解决，并保留原 ID；续跑与合并均按唯一实验 ID。
- 恢复可复用的 GraphRAG-Bench SubQuery/Adaptive 导出答案，离线核对题目、参考答案及指标。若最终更改回答提示词或抽样，重新计算需要执行的任务数，不能继续固定声称 42 组。
- A 队列补接 NQ-REAR、MSRS 到相应共享评测入口；B 补接 NQ、MSRS；C 补接 MSRS。HotpotQA/2Wiki 若切共享，需要三个队列全部修改 corpus 绑定。共享 dense/BM25 索引应一次构建、多题复用，避免循环中反复全库建索引。
- MSRS 长章节先固定合理切分，避免 IRCoT 过长段落过滤；摘要任务的最终输出与指标按数据集统一，不套用仅人名/日期的短答要求。GraphRAG-Bench 的回答要求若改变，也会影响旧答案复用。
- IRCoT 示例预裁剪的已知源码差异在正式批跑前处理或明确冻结，不在中途变更算法。保持 RAPTOR 参考建树及跨层检索，不使用 leaf-only/旧缓存代替。
- 新增或修改入口先做静态检查、1～3 题 smoke；实际启动时记录建索引吞吐及查询吞吐，用于更新 ETA。Smoke 不写成正式 1000 题成绩。

## 挂载与续跑落地方式（待实现）

使用一个批次目录保存冻结的 plan/manifest、三个 worker 的日志与 job 状态。三个长期 worker 挂入 tmux，由 worker 调用各方法对应环境的 Python。GraphRAG 公共队列在所有 worker 间加锁；无需人手盯着第一张卡结束再手动开下一项。

每次尝试使用独立 run-id，完整保存 predictions、traces、metrics 和索引/代码/prompt 出处。失败按任务隔离，先记录后继续其他可运行任务，不无限重试卡住队列；重试次数有上限。进程退出码为零不等于完成，还需验证预期样本清单、无漏题/重题、无空答案及完整索引。失败题仍计入目标总数，不靠删除失败题提高成绩；补跑后重新汇总。

运行阶段先输出到本仓库批次目录，完成验证后再归档到 Results 并更新 SUMMARY。对外目录写入按实际环境权限处理。基本评分随任务结束执行，额外的大规模 LLM-as-Judge 单列后处理任务，不挤占建图阶段的三卡资源。

本计划不保证 42 组现在都可直接运行：数据协议和入口准备是明确前置工作。此前 2～3 天只是有限共享库场景下的粗略计算预算，未包含这些适配；在 shared corpus 尚未冻结前不作精确完成时间承诺。
