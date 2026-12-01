# StepSearch 方法记录

## 当前实现范围

本项目接入公开的 `Zill1/StepSearch-7B-Instruct` checkpoint，只复现
inference-time 的 reasoning/search loop，不重新训练 StePPO，也不把它改造成
普通的一次检索式 RAG。

官方实现的 rollout 配置使用 `max_turns=5`、`max_response_length=800`、
`max_obs_length=800` 和 `topk=3`。本项目初始 evaluation 配置沿用这些预算，
但将 temperature 固定为 0 以符合统一 benchmark 的确定性设置。训练时使用的
temperature=1 不作为当前主评测设置。

`max_context_tokens=32768` 是本地 Qwen 服务的 total context window；每次请求的
实际 prompt budget 会扣除当前 generation 的预算：普通 benchmark 为
`32768-800=31968`，MSRS-Story 为 `32768-2048=30720`。官方的
`max_prompt_length=4096` 是训练/rollout 的 rolling-state 参数，不作为本项目
standalone inference 的硬上限。官方的 `max_start_length=2048` 主要用于最终
trajectory 打包时保留 initial prompt 的左侧片段，并不是首轮推理的独立上限；因此
本 adapter 不用它截断实际请求。前 5 次调用是
允许搜索的 interactive rollout。如果第 5 次仍未产生答案，则先在最后一次
observation 后注入官方 final warning，再进行第 6 次独立的 `forced_final`
generation；该调用不会再访问 retriever。若模型提前生成 `<answer>`，则不会额外
执行这个 final generation。

## 训练 provenance

StepSearch 官方仓库说明其训练基于 MuSiQue-derived fine-grained search data，
使用 E5 检索 MuSiQue documents，并通过 information gain、redundancy penalty
等 step-wise reward 训练 reasoning + search policy。官方训练 rollout 使用
`<plan>`、`<search>`、`<information>`、`<observation>`、`<answer>` 这组协议。

参考：

- [StepSearch repository](https://github.com/Zillwang/StepSearch)
- [official generation loop](https://github.com/Zillwang/StepSearch/blob/43215ba/search_r1/llm_agent/generation.py)
- [official QA prompt construction](https://github.com/Zillwang/StepSearch/blob/43215ba/scripts/data_process/musi_search.py)
- [official training script](https://github.com/Zillwang/StepSearch/blob/43215ba/train.sh)
- [StepSearch-7B-Instruct checkpoint](https://huggingface.co/Zill1/StepSearch-7B-Instruct)

The source snapshot used for the protocol and prompt audit is commit `43215ba`.

训练数据规模不在每条实验 trace 中重复记录。若后续需要写论文或方法总表，
应在这里区分 source QA、derived training rows 和 released dataset rows，避免
把 MuSiQue source size、sub-question keyword 数量和最终 rollout rows 混为同一
个 training size。

## Evaluation migration

第一阶段将官方 E5/retrieval-server 替换为本项目现有的：

```text
sentence-transformers/all-MiniLM-L6-v2
+ benchmark-specific local corpus
+ in-process DenseRetriever
```

StepSearch 的 search/answer tags 保持不变；QA prompt 逐字沿用官方训练 prompt，
memory benchmark 使用单独的 conversation-memory prompt，不直接把 Wikipedia
描述注入 memory 场景。MSRS-Story 使用单独的 long-form QA prompt，去掉官方
“without detailed illustrations”的短答案倾向，但仍保持相同的 plan/search/
observation/answer 协议。MSRS-Story 仅将模型 generation budget 提高到 2048；
retrieval observation budget 仍保持官方对齐的 800。

## Trace

每一次 search step 都记录在 `trace.extra.trajectory` 和
`trace.extra.retrieval_records` 中，包括：

- raw model output、plan、observation 和解析动作；
- 官方 post-processing 后的 protocol output，以及 generation phase
  (`interactive`/`forced_final`) 和当轮是否允许 search；
- search query；
- retrieved documents、scores 和完整 observation；
- 达到 interactive 上限时注入的 final warning；
- observation 是否被 token 截断；
- 新文档与重复文档；
- search retrieval latency；
- 每轮 generation prompt/completion tokens 和 latency。

`max_generation_tokens` 是每次模型 completion 的上限，覆盖 interactive
generation 和 forced-final generation；`max_observation_tokens` 则是检索结果
observation 的独立上限，两者不能混为一谈。

`new_doc_ids` 与 `duplicate_doc_ids` 是评测分析用的 retrieval novelty proxy，
不是重新计算的官方 StePPO reward。

`retrieved_tokens` 使用 StepSearch checkpoint tokenizer 对实际注入的 serialized
observation 计数，不是空白分词近似；完整原始 documents 仍保存在 retrieval record
中。官方 `max_start_length=2048` 仅作为训练 rollout provenance 记录，不属于本地
standalone inference runtime 配置。

## 配置与运行

方法配置：`configs/methods/stepsearch.yaml`

模型服务配置：`configs/models/stepsearch-qwen25-7b-instruct-vllm.yaml`

Document-QA smoke：

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/stepsearch_docqa_hotpotqa.yaml \
  --n-samples 5 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id stepsearch__docqa__hotpotqa__smoke5
```

MSRS-Story 使用独立的 long-form prompt：

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/stepsearch_docqa_msrs_story.yaml \
  --n-samples 2 \
  --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id stepsearch__docqa__msrs_story__smoke2
```

Memory smoke：

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/run_stepsearch_memory.py \
  --config configs/experiments/stepsearch_locomo.yaml \
  --n-samples 2 \
  --max-questions 5 \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id stepsearch__locomo__memory-smoke
```

如果 unified MiniLM 下出现 search rate 极低、检索结果无关或明显异常，再增加
native E5/Wiki18 diagnostic；不要直接修改 StepSearch protocol 或删除该方法。
