"""Smoke/evaluate native ETC on HotpotQA distractor (local BM25 corpus)."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.methods.agentic.etc import OfficialETC
from ragbench.pipelines.run_method import run_method

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',default='/raid5/zhiyangli/CompareMethod/ETC')
 p.add_argument('--model',default='/raid5/zhiyangli/model/Qwen2.5-7B-Instruct')
 p.add_argument('--device',default='cuda:0');p.add_argument('--n',type=int,default=1)
 p.add_argument('--parquet',default='/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet')
 p.add_argument('--output-dir',default='/raid5/zhiyangli/LLM-KnowledgeArena-Results')
 p.add_argument('--run-id',required=True);p.add_argument('--threshold',type=float,default=1.3)
 p.add_argument('--answer-mode',choices=['author','shared_short'],default='shared_short')
 a=p.parse_args();out=Path(a.output_dir)
 if a.n<1 or Path(a.run_id).name!=a.run_id:p.error('positive n and filename-only run-id required')
 for folder,ext in [('predictions','jsonl'),('traces','jsonl'),('metrics','json')]:
  if (out/folder/f'{a.run_id}.{ext}').exists():raise FileExistsError(a.run_id)
 samples=load_hotpotqa(a.parquet,a.n);assert len(samples)==a.n
 m=OfficialETC(a.repo,a.model,a.device,threshold=a.threshold,answer_mode=a.answer_mode)
 metrics=run_method(m,samples,out,a.run_id);print(json.dumps(metrics,indent=2))
 rows=[json.loads(x) for x in (out/'predictions'/f'{a.run_id}.jsonl').read_text().splitlines()]
 if len(rows)!=a.n or any(r['error'] for r in rows):raise RuntimeError('ETC smoke failed; inspect predictions')
 print('PASS',len(rows),'empty_answers',sum(not r['prediction'] for r in rows))
if __name__=='__main__':main()
