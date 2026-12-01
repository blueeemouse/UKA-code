"""Small end-to-end checks only; never overwrites historical benchmark results."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/method_alignment_20260912/final_smoke'
GP='/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python'
RP='/raid5/zhiyangli/anaconda3/envs/raptor/bin/python'
RUN.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',LITELLM_LOCAL_MODEL_COST_MAP='True')
commands=[
 [GP,'scripts/run_ircot_reference_eval.py','--dataset','hotpotqa','--n','1','--llm-base-url','http://127.0.0.1:8010/v1','--run-id','ircot_reference_hotpotqa_final'],
 [GP,'scripts/run_ircot_reference_eval.py','--dataset','2wikimultihopqa','--n','1','--llm-base-url','http://127.0.0.1:8010/v1','--run-id','ircot_reference_2wiki_final'],
 [RP,'scripts/run_raptor_eval.py','--dataset','hotpotqa','--n','1','--device','cpu','--llm-base-url','http://127.0.0.1:8011/v1','--run-id','raptor_reference_build_final'],
 [RP,'scripts/run_raptor_eval.py','--dataset','hotpotqa','--n','1','--device','cpu','--llm-base-url','http://127.0.0.1:8011/v1','--run-id','raptor_reference_cache_final'],
 [GP,'scripts/run_graphrag_local_reference.py','--dataset','hotpotqa','--n','1','--llm-base-url','http://127.0.0.1:8012/v1','--run-id','graphrag_local_reference_final']]
results=[]
for cmd in commands:
 rid=cmd[-1];cmd+=['--output-dir',str(RUN)]
 print('START '+rid,flush=True)
 with (RUN/(rid+'.log')).open('x') as log:
  code=subprocess.call(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 if code:raise RuntimeError(f'{rid} failed: read {RUN/(rid+".log")}')
 pred=RUN/'predictions'/f'{rid}.jsonl';rows=[json.loads(l) for l in pred.read_text().splitlines()]
 assert len(rows)==1 and all(not x.get('error') and x['prediction'].strip() for x in rows)
 metric=json.loads((RUN/'metrics'/f'{rid}.json').read_text())
 if rid=='raptor_reference_cache_final':assert metric['tree_cache_hits']==1 and metric['tree_cache_misses']==0
 results.append({'run_id':rid,'predictions':str(pred),'sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),'metrics':metric})
 print('PASS '+rid,flush=True)
(RUN/'verification.json').write_text(json.dumps(results,indent=2))
print('ALL CHECKS PASSED',flush=True)
