"""Execute original ARM retrieval stages plus a separate HotpotQA answer readout."""
from __future__ import annotations
import argparse,json,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.methods.agentic.arm import OfficialARM
from ragbench.pipelines.run_method import run_method

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',default='/raid5/zhiyangli/CompareMethod/arm')
 p.add_argument('--model',default='/raid5/zhiyangli/model/Qwen2.5-7B-Instruct')
 p.add_argument('--embedding-model',default=str(ROOT/'.reference_models/snowflake-arctic-embed-m-v2.0'))
 p.add_argument('--examples-dir',default=str(ROOT/'runs/arm_reproduction_20260917/author_data'))
 p.add_argument('--parquet',default='/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet')
 p.add_argument('--output-dir',default='/raid5/zhiyangli/LLM-KnowledgeArena-Results')
 p.add_argument('--work-dir',default=str(ROOT/'runs/arm_reproduction_20260917/artifacts'))
 p.add_argument('--run-id',default='arm_hotpotqa_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
 p.add_argument('--device',default='cuda:0')
 p.add_argument('--n',type=int,default=1)
 p.add_argument('--resume-predictions',help='Skip successful matching samples from a prior prediction file; write a separate shard')
 a=p.parse_args()
 if a.n<1 or Path(a.run_id).name!=a.run_id:p.error('positive n and filename-only run-id required')
 out=Path(a.output_dir)
 for d,s in [('predictions','.jsonl'),('metrics','.json'),('traces','.jsonl')]:
  if (out/d/(a.run_id+s)).exists(): raise FileExistsError(a.run_id)
 import torch
 torch.set_num_threads(4)
 samples=load_hotpotqa(a.parquet,a.n)
 assert len(samples)==a.n
 if a.resume_predictions:
  prior=[json.loads(line) for line in Path(a.resume_predictions).read_text().splitlines()]
  by_id={s.qid:s for s in samples}
  seen=set()
  for row in prior:
   qid=row['qid']
   if qid not in by_id or qid in seen: raise ValueError('Resume IDs must be unique and within the requested sample set')
   seen.add(qid)
   sample=by_id[qid]
   if row['question']!=sample.question or row['gold_answers']!=sample.answers:
    raise ValueError('Resume dataset mismatch: '+qid)
  completed={r['qid'] for r in prior if not r.get('error') and r.get('prediction','').strip()}
  samples=[s for s in samples if s.qid not in completed]
  print(f'Resume: preserving {len(completed)} completed samples; evaluating {len(samples)} remaining; outputs are a separate shard')
  if not samples: raise ValueError('No remaining samples; refusing to start an empty run')
 method=OfficialARM(a.repo,a.model,a.embedding_model,a.examples_dir,Path(a.work_dir)/a.run_id,a.device)
 metrics=run_method(method,samples,out,a.run_id)
 print(json.dumps(metrics,indent=2))
 rows=list(map(json.loads,(out/'predictions'/(a.run_id+'.jsonl')).read_text().splitlines()))
 if len(rows)!=len(samples) or any(r['error'] or not r['prediction'].strip() for r in rows): raise RuntimeError('ARM run contains failed predictions; inspect JSONL and stage artifacts')
 print('PASS',len(rows))
if __name__=='__main__':main()
