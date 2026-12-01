"""HotpotQA data/infrastructure adapter executing the original ARM stages.

The upstream WikiHop document branch is used with each sample's local corpus.
See docs/arm_hotpotqa.md for explicit deviations and prerequisite provenance.
"""
from __future__ import annotations
import contextlib
import hashlib
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from sentence_transformers import SentenceTransformer
from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Trace
from ragbench.methods.short_answer import short_answer_messages


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))


class OfficialARM(RAGMethod):
    name = 'arm_official_hotpotqa_adapter'
    requires_corpus_index = False

    def __init__(self, repo, model_path, embedding_path, examples_dir, work_dir, device='cuda:0'):
        self.repo = Path(repo).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.examples_dir = Path(examples_dir).resolve()
        for name in ['examples.json', 'train_passages.json']:
            if not (self.examples_dir/name).is_file():
                raise FileNotFoundError(self.examples_dir/name)
        sys.path.insert(0, str(self.repo))
        import align_info, align_structure_expand, align_structure_filter, verify, aggregate
        import constraint_decoder, utils.execute, utils.utils
        from tiger_utils import cosine_sim
        self.ai, self.expand, self.filter, self.verify, self.aggregate = (
            align_info, align_structure_expand, align_structure_filter, verify, aggregate)
        self.cosine_sim = cosine_sim
        self.utils = utils.utils
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        set_seed(0)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, local_files_only=True,
            attn_implementation='sdpa').to(device).eval()
        self.embedding = SentenceTransformer(
            embedding_path, device='cpu', trust_remote_code=True,
            config_kwargs={'use_memory_efficient_attention': False, 'unpad_inputs': False})
        self.embed_path = embedding_path
        # Preserve upstream inference/generate settings; replace only model loading.
        runtime = utils.utils.Execute.__new__(utils.utils.Execute)
        runtime.model_name = 'qwen7'
        runtime.model = {'model': self.model, 'tokenizer': self.tokenizer}
        self.runtime = runtime
        upstream_inference = runtime.inference
        self.calls = []
        def tracked_inference(*args, **kwargs):
            prompt = kwargs.get('p')
            result = upstream_inference(*args, **kwargs)
            text = result['sentence'] if isinstance(result, dict) else result
            self.calls.append(dict(messages=prompt, output=text,
                constrained=kwargs.get('partial_prefix_allowed_tokens_fn') is not None,
                prompt_tokens=len(self.tokenizer.encode(self.tokenizer.apply_chat_template(
                    prompt, tokenize=False, add_generation_prompt=True))),
                completion_tokens=len(result['tokens']) if isinstance(result, dict)
                    else len(self.tokenizer.encode(text, add_special_tokens=False))))
            return result
        runtime.inference = tracked_inference
        utils.execute.Execute = lambda _: runtime
        # The method already takes [:50]; relax only its corpus-size assertion.
        code = inspect.getsource(constraint_decoder.get_vocab_for_q)
        old = 'assert len(embeds_ranking[q_idx]) == 50'
        assert old in code
        code = code.replace(old, 'assert len(embeds_ranking[q_idx]) == min(50, len(vocab_dict))')
        exec(compile(code, str(self.repo/'constraint_decoder.py'), 'exec'), constraint_decoder.__dict__)
        # Aggregation needs only the tokenizer; use the identical local tokenizer.
        class LocalTokenizerFactory:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return self.tokenizer
        aggregate.AutoTokenizer = LocalTokenizerFactory
        self.provenance = dict(repo=str(self.repo), source_sha256={
            str(p.relative_to(self.repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.repo.rglob('*.py')}, model=str(model_path), embedding=str(embedding_path),
            dataset_adapter='HotpotQA distractor question-local -> WikiHop document branch',
            expand_ks=[1,2,3], ilp_k=10, beam_size=5, aggregation_threshold=-0.11,
            candidate_assertion='min(50, number of local documents)',
            examples_sha256=hashlib.sha256((self.examples_dir/'examples.json').read_bytes()).hexdigest(),
            generation_config=self.model.generation_config.to_dict(), device=device,
            final_qa='benchmark short-answer readout, separate from upstream retrieval method')

    def prepare_sample(self, sample):
        self.started = time.perf_counter()
        self.sample = sample
        self.calls = []
        self.folder = self.work_dir/sample.qid
        self.folder.mkdir(parents=True, exist_ok=False)
        data = self.folder/'data/wikihop'
        embed = data/'embeds/snowflake/dev'
        embed.mkdir(parents=True)
        result = self.folder/'results/wikihop/snowflake_qwen7'
        result.mkdir(parents=True)
        (self.folder/'keyword_objects/wikihop/snowflake_qwen7').mkdir(parents=True)
        for name in ['examples.json','train_passages.json']:
            (data/name).symlink_to(self.examples_dir/name)
        docs = {d.doc_id:d.text for d in sample.context_docs}
        sentences = {d.doc_id:d.metadata.get('sentences', [d.text]) for d in sample.context_docs}
        sentences = {k:[s for s in v if s.strip()] or [docs[k]] for k,v in sentences.items()}
        entities = {d.doc_id:d.title or d.doc_id for d in sample.context_docs}
        from utils.tokenizer import tokenize
        vocab = {k:sorted(tokenize(k+' '+text)) for k,text in docs.items()}
        # No answers or supporting facts are provided to the retrieval method.
        for name,value in [('dev.json',[{'question':sample.question,'supporting_facts':[]}]),
                           ('dev_passages.json',docs),('dev_sents.json',sentences),
                           ('dev_entities.json',entities),('vocab_dev.json',vocab)]:
            write_json(data/name,value)
        flat_sents = [s for values in sentences.values() for s in values]
        texts = [sample.question] + [k+'\n'+v for k,v in docs.items()] + flat_sents + list(entities.values())
        # Same Snowflake query prefix for every text type as upstream embed_snowflake.
        embeddings = self.embedding.encode(texts, prompt_name='query', batch_size=32,
                                          show_progress_bar=False, convert_to_tensor=True).cpu()
        n = len(docs); ns = len(flat_sents)
        q = embeddings[:1]; doc = embeddings[1:1+n]
        scores = self.cosine_sim(q,doc).numpy()
        np.save(embed/'q_embeds.npy',q.numpy()); np.save(embed/'score.npy',scores)
        np.save(embed/'doc_sents.npy',embeddings[1+n:1+n+ns].numpy())
        np.save(embed/'entities.npy',embeddings[1+n+ns:].numpy())
        order = np.argsort(-scores[0]); names=list(docs)
        write_json(data/'embeds/snowflake_pred_dev.json',
                   [[[names[i] for i in order], [float(scores[0,i]) for i in order]]])

    def answer(self, query):
        from tiger_utils import read_json
        result = Path('results/wikihop/snowflake_qwen7')
        with working_directory(self.folder):
            self.ai.obtain_keywords('qwen7','snowflake','wikihop',1,0)
            shutil.copyfile(result/'ia_0.json',result/'ia.json')
            ia=read_json(str(result/'ia.json'))[0]
            if '#sep#' not in ia or '<>' not in ia:
                raise RuntimeError(f'Original ARM information alignment produced invalid output: {ia!r}')
            self.ai.obtain_base_search_objects('qwen7','snowflake','wikihop',save=True)
            # Upstream producer and consumer use different base.json directories.
            shutil.copyfile(result/'base.json',Path('keyword_objects/wikihop/snowflake_qwen7/base.json'))
            for k in [1,2,3]:
                self.expand.expand_base_search_objects('wikihop','snowflake','qwen7',k,1,0)
                shutil.copyfile(result/f'base_expand_{k}_0.json',result/f'base_expand_{k}.json')
                self.filter.filter_expanded_search_objects('snowflake','qwen7','wikihop',k,1,0)
                self.verify.vote_filtered_search_objects('wikihop','qwen7','snowflake',1,0,f'base_expand_{k}_filtered')
                for prefix,ext in [('verify','json'),('verify_aux','pkl')]:
                    stem=f'{prefix}_base_expand_{k}_filtered'
                    shutil.copyfile(result/f'{stem}_0.{ext}',result/f'{stem}.{ext}')
            self.aggregate.aggregate_votes('wikihop','snowflake','qwen7',save=True)
            retrieved = read_json(str(result/'pred.json'))[0]
            artifacts={p.name:read_json(str(p)) for p in result.glob('*.json')}
        selected = [d for d in self.sample.context_docs if d.doc_id in retrieved]
        # ARM repository ends at retrieval; a separate answer readout enables EM/F1.
        messages=short_answer_messages(query.question, selected)
        prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(prompt,return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            generated=self.model.generate(**inputs,do_sample=False,max_new_tokens=256)
        tokens=generated[0,inputs.input_ids.shape[1]:]
        prediction=self.tokenizer.decode(tokens,skip_special_tokens=True)
        self.calls.append(dict(messages=messages,output=prediction,constrained=False,
                               prompt_tokens=inputs.input_ids.shape[1],completion_tokens=len(tokens)))
        usage={k:sum(c[k] for c in self.calls) for k in ['prompt_tokens','completion_tokens']}
        return Answer(prediction),Trace(retrieved_docs=selected,raw_completion=prediction,
            token_usage=usage,latency_ms=(time.perf_counter()-self.started)*1000,
            extra=dict(provenance=self.provenance,calls=self.calls,artifacts=artifacts,
                       artifact_dir=str(self.folder),retrieved_ids=retrieved,
                       token_accounting='generation calls only; nested keyword beam-search forward passes excluded'))
