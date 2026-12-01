"""Index existing 7B Mem0-G runtimes without copying or converting them."""
from __future__ import annotations

import glob
import json
import pickle
from pathlib import Path

import faiss
import yaml

ROOT = Path('/raid5/zhiyangli/LLM-KnowledgeArena-Results')
OUT = Path('results/mem0_g_7b_native').resolve()
SPECS = {
    'hotpotqa': ('runtime/mem0_g_docqa_neo4j_hotpot_8012/*isolated_gpu7_build_20260915_v2/samples/*', 'mem0_g_docqa_neo4j_hotpot_8012', 1000, 'mem0_g_docqa_hotpotqa_qwen35_27b_reuse.yaml'),
    'twowiki': ('parallel/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3/**/samples/*', 'mem0_g_docqa_neo4j', 1000, 'mem0_g_docqa_twowikimultihopqa_qwen35_27b_reuse_7717.yaml'),
    'locomo': ('runtime/mem0_g/*graphsave__8012__20260920/samples/*', 'mem0_g_neo4j', 10, 'mem0_g_locomo_qwen35_27b_reuse.yaml'),
    'mab_lme': (None, 'mem0_g_neo4j', 5, 'mem0_g_mab_lme_qwen35_27b_reuse.yaml'),
    'medical': ('runtime/mem0_g_docqa_neo4j/*medical*20260918-1757', 'mem0_g_docqa_neo4j', 1, 'mem0_g_docqa_graphrag_bench_medical_qwen35_27b_reuse.yaml'),
    'novel': ('runtime/mem0_g_docqa_neo4j/*novel*isolated_20260919/samples/*', 'mem0_g_docqa_neo4j', 1, 'mem0_g_docqa_graphrag_bench_novel_qwen35_27b_reuse.yaml'),
    'nq_rear': ('runtime/mem0_g_docqa_nq_rear_8007/*savegraph*/samples/*', 'mem0_g_docqa_nq_rear_8007', 1, 'mem0_g_docqa_nq_rear_qwen35_27b_reuse.yaml'),
    'msrs_story': ('runtime/mem0_g_docqa_msrs_story_8007/*savegraph*/samples/*', 'mem0_g_docqa_msrs_story_8007', 1, 'mem0_g_docqa_msrs_story_qwen35_27b_reuse.yaml'),
}

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (pattern, collection, expected, config_name) in SPECS.items():
        mapping = {}
        if name == 'mab_lme':
            patterns = [
                'parallel/mem0_g__mab_lme__qwen25-7b__graph-rerun-8007-tool__20260921/**/samples/*',
                'parallel/mem0_g__mab_lme__qwen25-7b__graph-parallel__ports8007-8012__20260921/worker-8012-1/**/samples/memoryagentbench_longmemeval_s_19',
                'parallel/mem0_g__mab_lme__qwen25-7b__graph-repair-s20-s21__8007__20260921-v2/**/samples/*',
            ]
        else:
            patterns = [pattern]
        sources = sorted(raw for pat in patterns for raw in glob.glob(str(ROOT / pat), recursive=True))
        for raw in sources:
            path = Path(raw)
            if not (path / 'faiss' / f'{collection}.pkl').is_file():
                continue
            with (path / 'faiss' / f'{collection}.pkl').open('rb') as handle:
                docs, ids = pickle.load(handle)
            index = faiss.read_index(str(path / 'faiss' / f'{collection}.faiss'))
            samples = {str(d['sample_id']) for d in docs.values() if d.get('sample_id') is not None}
            if len(samples) != 1 or index.d != 384 or index.ntotal == 0 or len(ids) != index.ntotal:
                raise ValueError(f'Invalid or ambiguous source {path}: samples={samples}')
            sample = samples.pop()
            if sample in mapping:
                raise ValueError(f'Duplicate sample {sample}: {path}')
            mapping[sample] = str(path)
        if len(mapping) != expected:
            raise ValueError(f'{name}: expected {expected} sources, found {len(mapping)}')
        map_path = OUT / f'{name}_mapping.json'
        map_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + '\n')
        config = yaml.safe_load((Path('configs/experiments') / config_name).read_text())
        config['name'] = f'mem0_g__{name}__qwen35_27b__reuse_7b_native'
        config['method']['overrides'].update(vector_state_mode='load_native', vector_state_dir=str(map_path), vector_state_collection_name=collection)
        (OUT / f'{name}.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        print(f'{name}: {len(mapping)} original indices -> {map_path}')

if __name__ == '__main__':
    main()
