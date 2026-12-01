# MemoryBank Fixed Top-m

## Method

This is a fixed evidence-count control for MB-SR. It keeps MemoryBank retrieval and candidate ranking, then sends the first `m` retrieved memories to the answer model. Unlike the adaptive MB-SR selector, it does not inspect the similarity-score distribution to choose a per-query count. The fixed selector is implemented in `src/ragbench/methods/memory/memorybank_fixed_top_m.py` and inherits the MemoryBank answer prompts and generation path.

The configs set `seed=42` and answer `temperature=0.0`, matching the MB-SR runs. For the DocQA setup, `answer_max_tokens` is inherited from MB-SR (MSRS-Story uses 1024, as in its MB-SR run). The fixed variant changes only the final evidence-count policy and the method/run identifier. It uses the same Qwen2.5-7B-Instruct model and prompt templates. Existing MB-SR prepare snapshots are loaded with `memory_snapshot_mode=load`; no memory preparation or summary-generation calls are repeated.

## Per-benchmark evidence budget

`m` is selected by first rounding the MB-SR mean selected-item count to two decimals, then rounding that displayed value to the nearest integer (half up). Candidate pools remain aligned to the corresponding MB-SR/baseline setup: top-10 for the conversation benchmarks and top-5 for DocQA.

| Benchmark | MB-SR mean selected items | Fixed `m` | Config |
|---|---:|---:|---|
| LoCoMo | 6.56 | 7 | `memorybank_fixed_top_m_locomo.yaml` |
| MAB-LME | 5.50 | 6 | `memorybank_fixed_top_m_mab_lme.yaml` |
| NQ-REAR | 3.953 | 4 | `memorybank_docqa_fixed_top_m_nq_rear.yaml` |
| HotpotQA | 2.822 | 3 | `memorybank_docqa_fixed_top_m_hotpotqa.yaml` |
| 2WikiMultihopQA-dev | 2.72 | 3 | `memorybank_docqa_fixed_top_m_twowikimultihopqa.yaml` |
| GraphRAG-Bench Medical | 3.841 | 4 | `memorybank_docqa_fixed_top_m_graphrag_bench_medical.yaml` |
| GraphRAG-Bench Novel | 3.495 (displayed as 3.50) | 4 | `memorybank_docqa_fixed_top_m_graphrag_bench_novel.yaml` |
| MSRS-Story | 3.719 | 4 | `memorybank_docqa_fixed_top_m_msrs_story.yaml` |

The means are calculated from the saved MB-SR traces' `n_selected_memories` field. They are used only to set the comparison budget, not to tune on QA outcomes.

## 2026-11-20 runs

All eight runs used the existing artifacts under `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/` with snapshot mode `load`, Qwen2.5-7B-Instruct on port 8005, and GPU 4 for query embedding. Each prediction/metrics run ID ends in `__snapshot_load_8005_20261120`.

| Benchmark | `m` | Questions | F1 reported | Prompt tokens | Avg inference latency |
|---|---:|---:|---:|---:|---:|
| LoCoMo C1-C4 | 7 | 1,540 | 33.58% simplified | 1,930,563 | 139.52 ms |
| MAB-LME | 6 | 300 | 32.42% simplified | 837,868 | 254.26 ms |
| NQ-REAR | 4 | 1,000 | 57.66% raw | 693,876 | 134.22 ms |
| HotpotQA | 3 | 1,000 | 50.62% raw | 479,304 | 101.62 ms |
| 2WikiMultihopQA-dev | 3 | 1,000 | 38.48% raw | 649,934 | 135.18 ms |
| GraphRAG-Bench Medical | 4 | 1,000 | 28.07% raw | 1,279,366 | 207.40 ms |
| GraphRAG-Bench Novel | 4 | 1,000 | 22.30% raw | 1,167,519 | 269.52 ms |
| MSRS-Story | 4 | 260 | 25.29% raw | 398,082 | 1,646.85 ms |

### Run files and reused prepare artifacts

Results root: `/raid5/zhiyangli/LLM-KnowledgeArena-Results`. For each run ID below, the inference outputs are:

- `predictions/<run_id>.jsonl`
- `metrics/<run_id>.json`
- `traces/<run_id>.jsonl`

These fixed-top-m runs use `memory_snapshot_mode=load`, so they do not create a second prepare artifact. They load the MB-SR snapshot pairs (`.json` + `.npz`) from the listed artifact directories.

| Benchmark | Fixed-top-m run ID | Reused MB-SR artifact directory |
|---|---|---|
| LoCoMo | `memorybank_fixed_top_m__locomo__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/locomo/` |
| MAB-LME | `memorybank_fixed_top_m__mab_lme__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/mab_lme/` |
| NQ-REAR | `memorybank_docqa_fixed_top_m__nq_rear__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/nq_rear/` |
| HotpotQA | `memorybank_docqa_fixed_top_m__hotpotqa__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/hotpotqa/` |
| 2WikiMultihopQA-dev | `memorybank_docqa_fixed_top_m__2wikimultihopqa-dev__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/2wikimultihopqa-dev/` |
| GraphRAG-Bench Medical | `memorybank_docqa_fixed_top_m__graphrag_bench_medical__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/graphrag_bench_medical/` |
| GraphRAG-Bench Novel | `memorybank_docqa_fixed_top_m__graphrag_bench_novel__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/graphrag_bench_novel/` |
| MSRS-Story | `memorybank_docqa_fixed_top_m__msrs_story__qwen25-7b-instruct__snapshot_load_8005_20261120` | `/raid5/zhiyangli/LLM-KnowledgeArena-Results/artifacts/memorybank_score_pruning/msrs_story/` |

For the simplified evaluations, the exact reports are `reports/memorybank_fixed_top_m__locomo__qwen25-7b-instruct__snapshot_load_8005_20261120.memory_eval.{json,md}` and `reports/memorybank_fixed_top_m__mab_lme__qwen25-7b-instruct__snapshot_load_8005_20261120.memory_eval.{json,md}` under the same results root.

LoCoMo and MAB-LME simplified lexical evaluation used `scripts/eval_memory_predictions.sh`, Qwen2.5-7B-Instruct on port 8005, offline Hugging Face/Transformers settings, `CUDA_VISIBLE_DEVICES=''`, and `--no-semantic`. LoCoMo was restricted to categories 1-4, matching the MB-SR reporting scope. Simplified EM/F1 were 14.55%/33.58% on LoCoMo and 20.33%/32.42% on MAB-LME. Evaluation summaries are in the results root `reports/` directory with the corresponding run IDs and `.memory_eval.md` suffix.

Reproduction commands:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' \
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank_fixed_top_m__locomo__qwen25-7b-instruct__snapshot_load_8005_20261120.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --no-semantic \
  --simplify-base-url http://127.0.0.1:8005/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='' \
bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memorybank_fixed_top_m__mab_lme__qwen25-7b-instruct__snapshot_load_8005_20261120.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --no-semantic \
  --simplify-base-url http://127.0.0.1:8005/v1 \
  --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

The serial eight-benchmark launcher is `scripts/run_memorybank_fixed_top_m_8bench_8005.sh`.

## Comparison with MB-SR

All values below are rounded to two decimals before computing the displayed F1-point and latency changes. Prompt-token percentages are computed from the integer counts. LoCoMo and MAB-LME use simplified F1; the other six use raw F1.

| Benchmark | F1 MB-SR → fixed top-m (Δ) | Prompt tokens MB-SR → fixed top-m (Δ) | Avg latency MB-SR → fixed top-m (Δ) |
|---|---:|---:|---:|
| LoCoMo C1-C4 | 33.06% → 33.58% (+0.52 pp) | 1,853,542 → 1,930,563 (+4.16%) | 142.37 → 139.52 ms (-2.00%) |
| MAB-LME | 31.55% → 32.42% (+0.87 pp) | 771,856 → 837,868 (+8.55%) | 245.56 → 254.26 ms (+3.54%) |
| NQ-REAR | 57.27% → 57.66% (+0.39 pp) | 686,310 → 693,876 (+1.10%) | 139.76 → 134.22 ms (-3.96%) |
| HotpotQA | 48.08% → 50.62% (+2.54 pp) | 456,704 → 479,304 (+4.95%) | 109.81 → 101.62 ms (-7.46%) |
| 2WikiMultihopQA-dev | 32.81% → 38.48% (+5.67 pp) | 598,241 → 649,934 (+8.64%) | 136.99 → 135.18 ms (-1.32%) |
| GraphRAG-Bench Medical | 28.05% → 28.07% (+0.02 pp) | 1,232,091 → 1,279,366 (+3.84%) | 208.27 → 207.40 ms (-0.42%) |
| GraphRAG-Bench Novel | 22.04% → 22.30% (+0.26 pp) | 1,024,642 → 1,167,519 (+13.94%) | 260.53 → 269.52 ms (+3.45%) |
| MSRS-Story | 25.04% → 25.29% (+0.25 pp) | 370,734 → 398,082 (+7.38%) | 1,612.76 → 1,646.85 ms (+2.11%) |

In these runs, fixed top-m has higher F1 on all eight benchmarks, with the largest gaps on 2WikiMultihopQA-dev (+5.67 pp) and HotpotQA (+2.54 pp). It also uses more prompt tokens on all eight. The comparison therefore does not show an adaptive-selection quality advantage for MB-SR. The fixed budgets round average selected-item counts to integer `m` (slightly increasing the realized evidence budget), so this is not an exactly token-matched comparison. Latencies were measured in separate runs on different ports (MB-SR on 8008/8010/8011; fixed top-m on 8005); treat small latency differences as directional rather than a controlled head-to-head result.
