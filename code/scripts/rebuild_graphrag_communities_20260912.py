"""Rebuild only community layers of the validated 100-question index set."""
import argparse,asyncio,datetime as dt,hashlib,json,os,shutil,sys,time
from pathlib import Path
import pandas as pd
import yaml
from graphrag.config.load_config import load_config
from graphrag.api.index import build_index
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.operations.summarize_communities import community_reports_extractor as extractor
ORIGINAL_REPORT_SCHEMA=extractor.CommunityReportResponse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/graphrag_community_rebuild_20260912'
INDEX=ROOT/'workspaces/graphrag_community_rebuild_20260912'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,default=str));t.replace(p)
def event(ds,kind,**kw):
 row={'time':dt.datetime.now(dt.timezone.utc).isoformat(),'dataset':ds,'event':kind,**kw}
 with (OUT/f'{ds}.events.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
 print(json.dumps(row,default=str),flush=True)
class Callbacks(NoopWorkflowCallbacks):
 def __init__(self,ds,ws):self.ds=ds;self.ws=ws;self.last=0
 def workflow_start(self,name,instance):event(self.ds,'workflow_start',workspace=str(self.ws),workflow=name)
 def progress(self,progress):
  if time.monotonic()-self.last>20:
   event(self.ds,'progress',workspace=str(self.ws),progress=str(progress));self.last=time.monotonic()


def run(ws,settings,workflows,ds):
 settings['workflows']=workflows
 (ws/'settings.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
 cwd=Path.cwd()
 try:
  cfg=load_config(root_dir=ws)
  outputs=asyncio.run(build_index(cfg,callbacks=[Callbacks(ds,ws)]))
  errors=[str(o.error) for o in outputs if o.error]
  if errors:raise RuntimeError(errors)
  assert [o.workflow for o in outputs]==workflows
 finally:os.chdir(cwd)


def clone(source,dest,ds,port):
 if (dest/'rebuild_source.json').exists():
  assert json.loads((dest/'rebuild_source.json').read_text())['source']==str(source)
  return yaml.safe_load((dest/'settings.yaml').read_text())
 dest.mkdir(parents=True,exist_ok=True);(dest/'output').mkdir(exist_ok=True);(dest/'input').mkdir(exist_ok=True)
 for folder in ['prompts','cache']:
  if (source/folder).exists():shutil.copytree(source/folder,dest/folder,dirs_exist_ok=True)
 for p in (source/'output').glob('*.parquet'):
  if p.name not in ['communities.parquet','community_reports.parquet']:shutil.copy2(p,dest/'output'/p.name)
 (dest/'output/lancedb').mkdir(exist_ok=True)
 for name in ['entity_description.lance','text_unit_text.lance']:
  if (source/'output/lancedb'/name).exists():shutil.copytree(source/'output/lancedb'/name,dest/'output/lancedb'/name,dirs_exist_ok=True)
 for name in ['source_documents.jsonl','qid_to_source_docs.json','corpus_stats.json']:
  if (source/name).exists():shutil.copy2(source/name,dest/name)
 settings=yaml.safe_load((source/'settings.yaml').read_text())
 settings['cluster_graph']['use_lcc']=False
 settings['concurrent_requests']=8
 for model in settings['completion_models'].values():
  model['api_base']=f'http://127.0.0.1:{port}/v1';model['retry']={'type':'exponential_backoff','max_retries':2}
 for model in settings['embedding_models'].values():model['api_base']='http://127.0.0.1:8013/v1'
 settings['embed_text']['names']=['community_full_content']
 settings['workflows']=['create_communities','create_community_reports','generate_text_embeddings']
 # Never point storage or prompts at the original workspace.
 settings['output_storage']['base_dir']='output';settings['input_storage']['base_dir']='input'
 settings['reporting']['base_dir']='logs';settings['cache']['storage']['base_dir']='cache';settings['vector_store']['db_uri']='output/lancedb'
 (dest/'settings.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
 save(dest/'rebuild_source.json',{'source':str(source),'dataset':ds,'source_hashes':{n:sha(source/'output'/f'{n}.parquet') for n in ['entities','relationships','text_units']},'settings_original':yaml.safe_load((source/'settings.yaml').read_text())})
 return settings


def rebuild(source,ws,ds,port,concurrency=8):
 t=time.monotonic();settings=clone(source,ws,ds,port)
 settings['concurrent_requests']=concurrency
 # Infer vector dimensions from the reused entity index, not GraphRAG's OpenAI default.
 import pyarrow as pa
 import lancedb
 schema=lancedb.connect(str(ws/'output/lancedb')).open_table('entity_description').schema
 dimensions=next(field.type.list_size for field in schema if pa.types.is_fixed_size_list(field.type))
 settings['vector_store']['vector_size']=dimensions
 for index_schema in settings['vector_store'].get('index_schema',{}).values():index_schema['vector_size']=dimensions
 extractor.CommunityReportResponse=ORIGINAL_REPORT_SCHEMA
 if (ws/'index_complete.json').exists():return json.loads((ws/'index_complete.json').read_text())
 cluster_marker=ws/'clustering_complete.json'
 if not cluster_marker.exists():
  run(ws,settings,['create_communities'],ds)
  shutil.copy2(ws/'output/communities.parquet',ws/'all_communities.parquet')
  save(cluster_marker,{'complete':True})
 communities=pd.read_parquet(ws/'all_communities.parquet')
 communities.to_parquet(ws/'output/communities.parquet',index=False)
 entities=pd.read_parquet(ws/'output/entities.parquet');relationships=pd.read_parquet(ws/'output/relationships.parquet')
 community_ids=set(communities.community.astype(int));covered=set(communities.entity_ids.explode().dropna());by_title=dict(zip(entities.title,entities.id))
 positive_edges=relationships[(relationships.source!=relationships.target)&(relationships.weight>0)]
 connected_titles=set(positive_edges.source)|set(positive_edges.target)
 any_edge_titles=set(relationships.source)|set(relationships.target)
 zero_or_self_only=sum(title in any_edge_titles and title not in connected_titles for title in entities.title)
 connected_ids={by_title[x] for x in connected_titles if x in by_title}
 assert connected_ids<=covered, f'{len(connected_ids-covered)} connected entities still missing from communities'
 event(ds,'clustered',workspace=str(ws),communities=len(communities),entities=len(entities),covered_entities=len(covered),isolated_entities=len(entities)-len(connected_ids))
 report_path=ws/'output/community_reports.parquet'
 # A durable accumulator makes a retry safe if a report workflow exits midway.
 good_path=ws/'validated_reports.parquet'
 good=pd.read_parquet(good_path) if good_path.exists() else pd.DataFrame()
 for attempt in range(4):
  present=set(good.community.astype(int)) if not good.empty else set();missing=community_ids-present
  if not missing:break
  event(ds,'reports_pending',workspace=str(ws),attempt=attempt,missing=len(missing),total=len(community_ids))
  model=settings['completion_models'][settings['community_reports']['completion_model_id']]
  if attempt:
   model['call_args']['max_tokens']=4096;model['call_args']['extra_body']={'repetition_penalty':1.1 if attempt==1 else 1.15}
   if attempt>=2:
    prompt=ws/settings['community_reports']['graph_prompt']
    suffix='\n\nAdditional output limits: Use at most 3 findings. Keep each explanation under 60 words. Each data citation may contain at most 3 IDs copied from supplied tables. Never enumerate numeric IDs. Close all JSON strings, arrays and objects.\n'
    text=prompt.read_text()
    if suffix not in text:prompt.write_text(text+suffix)
   if attempt==3:
    from scripts import graphrag_bounded_reports_cli_20260911
    extractor.CommunityReportResponse=graphrag_bounded_reports_cli_20260911.CommunityReportResponse
  # First attempt retains the complete hierarchy; subsequent attempts repair only missing reports.
  communities[communities.community.isin(missing)].to_parquet(ws/'output/communities.parquet',index=False)
  try:
   run(ws,settings,['create_community_reports'],ds)
   produced=pd.read_parquet(report_path)
   if produced.empty:continue
   produced=produced[produced.full_content.notna() & produced.full_content.astype(str).str.strip().ne('')]
   good=pd.concat([good,produced],ignore_index=True).drop_duplicates('community',keep='last')
   good.to_parquet(good_path,index=False)
  except Exception as exc:
   event(ds,'report_attempt_error',workspace=str(ws),attempt=attempt,error=repr(exc))
  finally:
   communities.to_parquet(ws/'output/communities.parquet',index=False)
   if not good.empty:good.to_parquet(report_path,index=False)
 missing=community_ids-(set(good.community.astype(int)) if not good.empty else set())
 if missing:raise RuntimeError(f'Missing reports after retries: {sorted(missing)}')
 assert len(good)==len(communities) and good.community.is_unique
 run(ws,settings,['generate_text_embeddings'],ds)
 source_info=json.loads((ws/'rebuild_source.json').read_text())
 for name,value in source_info['source_hashes'].items():
  assert sha(source/'output'/f'{name}.parquet')==value
  assert sha(ws/'output'/f'{name}.parquet')==value
 from graphrag.query.indexer_adapters import read_indexer_entities
 loaded=read_indexer_entities(entities,communities,2)
 oldc=pd.read_parquet(source/'output/communities.parquet');old_loaded=read_indexer_entities(entities,oldc,2)
 import lancedb
 db=lancedb.connect(str(ws/'output/lancedb'))
 assert db.open_table('community_full_content').count_rows()==len(good)
 result={'source':str(source),'workspace':str(ws),'communities':len(communities),'reports':len(good),'missing_reports':0,'entities':len(entities),'covered_entities':len(covered),'connected_entities':len(connected_ids),'isolated_entities':sum(title not in any_edge_titles for title in entities.title),'zero_weight_or_self_only_entities':zero_or_self_only,'old_query_entities':len(old_loaded),'new_query_entities':len(loaded),'cluster_use_lcc':False,'source_tables_unchanged':True,'elapsed_s':time.monotonic()-t,'completed':dt.datetime.now(dt.timezone.utc).isoformat()}
 save(ws/'index_complete.json',result);event(ds,'index_complete',**result)
 return result


def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--limit',type=int,default=100);p.add_argument('--concurrency',type=int,default=8);args=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 manifest=next((ROOT/'runs/graphrag_validation100_20260912/full/metadata').glob(f'*__{args.dataset}__*.json'))
 original=json.loads(manifest.read_text());sources=list(dict.fromkeys(original['workspaces'][qid] for qid in original['qids'][:args.limit]))
 successes=[];failures=[]
 for idx,s in enumerate(sources):
  source=Path(s);dest=INDEX/args.dataset/('shared' if args.dataset=='nq-rear' else source.parents[1].name)
  event(args.dataset,'index_start',number=idx+1,total=len(sources),source=s,destination=str(dest))
  try:successes.append(rebuild(source,dest,args.dataset,args.port,args.concurrency))
  except Exception as e:
   import traceback
   traceback.print_exc();failures.append({'source':s,'workspace':str(dest),'error':repr(e)});event(args.dataset,'failed',**failures[-1])
  save(OUT/f'{args.dataset}.status.json',{'dataset':args.dataset,'requested':len(sources),'completed':len(successes),'failed':len(failures),'results':successes,'failures':failures})
 if failures:raise SystemExit(1)

if __name__=='__main__':main()
