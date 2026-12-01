"""Smoke/evaluation entrypoint for original InstructRAG ICL on local HotpotQA."""
from __future__ import annotations
import argparse,datetime,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.methods.agentic.instructrag import InstructRAGICL
from ragbench.pipelines.run_method import run_method

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',default='/raid5/zhiyangli/CompareMethod/InstructRAG')
 p.add_argument('--demos',default=str(ROOT/'runs/instructrag_smoke_20260918/author_data/demos.json'))
 p.add_argument('--llm-base-url',default='http://localhost:7010/v1')
 p.add_argument('--llm-model',default='/raid5/zhiyangli/model/Qwen2.5-7B-Instruct')
 p.add_argument('--parquet',default='/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet')
 p.add_argument('--answer-format',choices=['raw','final'],default='raw')
 p.add_argument('--n',type=int,default=1)
 p.add_argument('--output-dir',default='/raid5/zhiyangli/LLM-KnowledgeArena-Results')
 p.add_argument('--run-id',default='instructrag_icl_smoke_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
 a=p.parse_args()
 if a.n<1 or Path(a.run_id).name!=a.run_id:p.error('positive n and filename-only run-id required')
 out=Path(a.output_dir)
 for d,e in [('predictions','jsonl'),('traces','jsonl'),('metrics','json')]:
  if (out/d/f'{a.run_id}.{e}').exists():raise FileExistsError(a.run_id)
 native=out/'instructrag_native'/a.run_id
 if native.exists():raise FileExistsError(native)
 import torch
 torch.set_num_threads(4)
 samples=load_hotpotqa(a.parquet,a.n)
 assert len(samples)==a.n
 method=InstructRAGICL(a.repo,a.demos,a.llm_base_url,a.llm_model,a.answer_format)
 records=[]
 original_answer=method.answer
 def answer(query):
  result=original_answer(query);records.append(method.last_native_record);return result
 method.answer=answer
 metrics=run_method(method,samples,out,a.run_id)
 preds=[json.loads(s) for s in (out/'predictions'/f'{a.run_id}.jsonl').read_text().splitlines()]
 if len(preds)!=a.n or any(r['error'] or not r['prediction'].strip() for r in preds):
  raise RuntimeError('Smoke failed; inspect prediction error fields')
 native.mkdir(parents=True)
 (native/'result.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
 native_metrics=method.native_metrics.get_metrics(records,str(native),is_asqa=False)
 metrics.update(native_answer_presence_accuracy_pct=native_metrics['accuracy'],
                answer_format=a.answer_format,
                benchmark_metric_note=('EM/F1 on the explicit final short answer; native accuracy on full rationale'
                    if a.answer_format == 'final' else 'EM/F1 are computed on raw rationale, not an extracted short answer'))
 (out/'metrics'/f'{a.run_id}.json').write_text(json.dumps(metrics,indent=2))
 print(json.dumps(metrics,indent=2));print('PASS',len(preds))
if __name__=='__main__':main()
