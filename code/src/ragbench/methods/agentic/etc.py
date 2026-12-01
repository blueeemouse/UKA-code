"""Execute author ETC with a HotpotQA question-local BM25 adapter."""
from __future__ import annotations
import ast,copy,hashlib,json,sys,time,types
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM,set_seed
from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer,Trace
from ragbench.methods.short_answer import SHORT_ANSWER_SYSTEM, short_answer_messages

class LocalBM25:
    def __init__(self,*args):
        self.docs=[];self.calls=[];self.cache=OrderedDict()
    def prepare(self,docs,cache_key=None):
        import bm25s
        self.docs=docs;self.calls=[]
        if cache_key is not None and cache_key in self.cache:
            self.index=self.cache[cache_key];self.cache.move_to_end(cache_key)
            return
        self.index=bm25s.BM25()
        self.index.index(bm25s.tokenize([(d.title or '')+' '+d.text for d in docs],show_progress=False),show_progress=False)
        if cache_key is not None:
            self.cache[cache_key]=self.index
            if len(self.cache)>2:self.cache.popitem(last=False)
    def __call__(self,qry,topk=1):
        import bm25s
        indices,scores=self.index.retrieve(bm25s.tokenize([qry],show_progress=False),k=min(topk,len(self.docs)),show_progress=False)
        chosen=[self.docs[int(i)] for i in indices[0]]
        self.calls.append({'query':qry,'doc_ids':[d.doc_id for d in chosen],'scores':[float(x) for x in scores[0]],'texts':[d.text for d in chosen]})
        return [d.text for d in chosen]

class OfficialETC(RAGMethod):
    name='etc';requires_corpus_index=False
    def __init__(self,repo,model_path,device='cuda:0',fewshot=8,threshold=1.3,max_tokens=128,answer_mode='shared_short',shared_model=None):
        if answer_mode not in ('author', 'shared_short', 'native_only'):
            raise ValueError('Unknown answer_mode')
        self.answer_mode=answer_mode
        self.repo=Path(repo);set_seed(0);torch.set_num_threads(2)
        name='_ragbench_author_etc_generate'
        module=types.ModuleType(name);sys.modules[name]=module;module.BM25=LocalBM25
        source=(self.repo/'generate.py').read_text()
        # Only dependency binding and no-BOS tokenizer guard change author source.
        source=source.replace('from retriever import BM25','')
        source=source.replace('if not is_start and tokens[0] == self.tokenizer.bos_token:', 'if not is_start and tokens and tokens[0] == self.tokenizer.bos_token:')
        exec(compile(source,str(self.repo/'generate.py'),'exec'),module.__dict__)
        self.module=module
        model=shared_model if shared_model is not None else AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).to(device).eval()
        model.generation_config.do_sample=False
        args=json.loads((self.repo/'config.json').read_text())
        args.update(model_name_or_path=model_path,dataset='hotpotqa',fewshot=fewshot,hallucination_threshold=threshold,generate_max_length=max_tokens)
        with patch.object(module.AutoModelForCausalLM,'from_pretrained',return_value=model):
            self.native=module.ETC(__import__('argparse').Namespace(**args))
        if 'qwen' in model.config.model_type.lower():self.native.generator.space_token='Ġ'
        self.native.generator.tokens_cannot_merged.add(self.native.generator.space_token)
        self.model=model;self.tokenizer=self.native.tokenizer
        self.data_module=types.ModuleType('_ragbench_author_etc_data')
        exec(compile((self.repo/'data.py').read_text(),str(self.repo/'data.py'),'exec'),self.data_module.__dict__)
        self.dataset=self.data_module.HotpotQA.__new__(self.data_module.HotpotQA)
        self.demos=[{'question':e['question'],'case':self.dataset.demo_input_template(e['question'])+' '+self.dataset.output_template(e['cot'],e['answer'])} for e in self.dataset.examplars[:fewshot]]
        assert len(self.demos)==fewshot
        tree=ast.parse((self.repo/'evaluate_.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='regenerate_answer')
        scope={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(self.repo/'evaluate_.py'),'exec'),scope)
        self.regenerate=scope['regenerate_answer']
        self.provenance={'repo':str(self.repo),'source_sha256':{f:hashlib.sha256((self.repo/f).read_bytes()).hexdigest() for f in ['generate.py','data.py','evaluate_.py','retriever.py','config.json']},'model':model_path,'dtype':'bfloat16','attention':'eager','seed':0,'do_sample':False,'config':args,'adaptations':['Question-local BM25S 0.2.0 title+text index instead of global Wikipedia Elasticsearch; return original text, top3','Reuse same model weights for duplicate author model load','Qwen byte-BPE word boundary Ġ and empty-token guard (Qwen has no automatic BOS)','Original 8 Hotpot demonstrations, ETC loop/entropy/attention/threshold unchanged','Original evaluation regenerate_answer and HotpotQA.get_real_prediction'],'demos':self.demos}
        self.provenance['answer_mode']=answer_mode
        if answer_mode=='shared_short':
            self.provenance['adaptations'][-1]='Shared ARM short-answer chat readout replaces author evaluation continuation/parser; actual retrieved document union in original corpus order'
            self.provenance['answer_system']=SHORT_ANSWER_SYSTEM
            self.provenance['answer_max_new_tokens']=256
        elif answer_mode=='native_only':
            self.provenance['adaptations'][-1]='Native ETC checkpoint; final readout is queued separately and accounted by the suite'
        generate=model.generate
        def logged_generate(*args,**kwargs):
            ids=kwargs.get('input_ids',args[0] if args else None)
            t=time.perf_counter();out=generate(*args,**kwargs)
            seq=out.sequences if hasattr(out,'sequences') else out
            new=seq[0,ids.shape[1]:]
            self.generation_calls.append({'prompt':self.tokenizer.decode(ids[0]),'output':self.tokenizer.decode(new),'prompt_tokens':ids.shape[1],'completion_tokens':len(new),'elapsed_s':time.perf_counter()-t,'max_new_tokens':kwargs.get('max_new_tokens')})
            return out
        model.generate=logged_generate
        original=self.native.generator.generate
        def record_entropy(*args,**kwargs):
            out=original(*args,**kwargs)
            if not out.empty:
                vals=out.entropies.detach().float().cpu()
                if not torch.isfinite(vals).all():raise ValueError('Nonfinite entropy')
                self.entropy_calls.append({'text':out.new_text,'word_ranges':out.blocks[-1].range_,'entropies':vals.tolist(),'smoothed_second_differences':[float(x['val']) for x in out.mt_s2],'max_attention':out.max_atten.detach().float().cpu().tolist()})
            return out
        self.native.generator.generate=record_entropy
        checker=self.native.hallucination_check
        def logged_check(out):
            result=checker(out)
            self.check_calls.append({'hallucination':bool(result.hallucination),'curr_st':result.curr_st,'curr_en':result.curr_en,'trigger_mask':result.curr_thres.detach().cpu().tolist() if result.curr_thres is not None else None})
            return result
        self.native.hallucination_check=logged_check
    def prepare_sample(self,sample):
        self.started=time.perf_counter();self.sample=sample
        assert sample.question not in {d['question'] for d in self.demos},'Demo overlaps evaluation'
        self.native.retriever.prepare(sample.context_docs,sample.metadata.get('corpus_hash'))
        self.generation_calls=[];self.entropy_calls=[];self.check_calls=[]
    def answer(self,query):
        before=copy.copy(self.native.counter)
        case=self.dataset.test_input_template(query.question)
        with torch.inference_mode():
            raw=self.native.inference(query.question,self.demos,case)
        retrieved={did for call in self.native.retriever.calls for did in call['doc_ids']}
        selected=[d for d in self.sample.context_docs if d.doc_id in retrieved]
        readout_start=len(self.generation_calls)
        messages=None
        with torch.inference_mode():
            if self.answer_mode=='native_only':
                evaluated=raw
                pred=raw.strip()
            elif self.answer_mode=='author':
                evaluated=self.regenerate(raw,self.tokenizer,self.model,case,self.demos)
                pred=self.dataset.get_real_prediction(evaluated).strip()
            else:
                messages=short_answer_messages(query.question,selected)
                prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=self.tokenizer(prompt,return_tensors='pt').to(self.model.device)
                generated=self.model.generate(**inputs,do_sample=False,max_new_tokens=256)
                evaluated=self.tokenizer.decode(generated[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                pred=evaluated.strip()
        calls=self.generation_calls
        for i,call in enumerate(calls):
            call['stage']='etc_native' if i<readout_start else 'answer_readout'
        trace=Trace(retrieved_docs=selected,prompt=calls[-1]['prompt'] if self.answer_mode=='shared_short' else (calls[0]['prompt'] if calls else None),raw_completion=raw,
            token_usage={'prompt_tokens':sum(c['prompt_tokens'] for c in calls),'completion_tokens':sum(c['completion_tokens'] for c in calls)},latency_ms=(time.perf_counter()-self.started)*1000,
            extra={'provenance':self.provenance,'generation_calls':calls,'entropy_calls':self.entropy_calls,'checks':self.check_calls,'retrieval_calls':self.native.retriever.calls,'counter':self.native.counter.calc(before),'evaluated_completion':evaluated,'answer_messages':messages,'readout_start':readout_start,'answer_parse_empty':not bool(pred),'corpus_sha256':hashlib.sha256(json.dumps([(d.doc_id,d.text) for d in self.sample.context_docs]).encode()).hexdigest()})
        return Answer(pred),trace
