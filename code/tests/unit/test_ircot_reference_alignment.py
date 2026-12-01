import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as S
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from ragbench.core.types import Document,Query
from ragbench.methods.process.ircot import IRCoTRAG,IRCoTConfig,SOURCE,ANSWER_PATTERN
from ragbench.retrievers.bm25 import BM25Retriever

class FakeLLM:
    def __init__(self,answers):self.answers=iter(answers);self.prompts=[]
    def complete(self,prompt,**kwargs):
        self.prompts.append(prompt)
        return S(text=next(self.answers),prompt_tokens=1,completion_tokens=1)

def method(llm=None,**kwargs):
    return IRCoTRAG(S(),llm or FakeLLM([]),IRCoTConfig(**kwargs),
        sentence_splitter=lambda s:[s] if s else [],tokenizer=S(encode=lambda s:s.split()))

class IRCoTReferenceTests(unittest.TestCase):
    def test_cap_before_append(self):
        m=method(max_context_docs=15)
        current=[Document(str(i),str(i),str(i)) for i in range(15)]
        self.assertEqual(m._merge_docs(current,[Document('new','new text','new')]),current)
    def test_author_near_duplicate_and_long_paragraph_filters(self):
        m=method();d=Document('a','An identical paragraph','Same title')
        self.assertEqual(len(m._merge_docs([d],[Document('b',d.text,d.title),Document('c','word '*601,'Long')])),1)
    def test_paragraph_truncation(self):
        m=method();text=m._format_context([Document('a','word '*400,'Title')])
        self.assertTrue(text.startswith('Wikipedia Title: Title\n'))
        self.assertEqual(text.count('word'),350)
    def test_multihop_new_evidence_and_fresh_reader(self):
        llm=FakeLLM(['Beacon was founded by Xenonstage.','So the answer is: Oslo.','So the answer is: Oslo.'])
        m=method(llm)
        class Retriever:
            name='fixture'
            def search(self,q,top_k):
                if 'Xenonstage' in q:return [Document('b','Founder born in Oslo','Biography')]
                return [Document('a','Beacon company information','Company')]
        m.retriever=Retriever()
        answer,trace=m.answer(Query('test','Where was the founder of Beacon born?'))
        self.assertEqual(answer.text,'Oslo')
        self.assertEqual([x['new_doc_ids'] for x in trace.tool_calls],[['a'],['b']])
        self.assertEqual(trace.extra['stop_reason'],'answer_marker')
        self.assertIn('Xenonstage',trace.tool_calls[1]['query'])
        self.assertNotIn('Xenonstage',trace.prompt)
        self.assertEqual(len(llm.prompts),3)
    def test_answer_marker_with_and_without_colon(self):
        for s in ['So the answer is Oslo.','So the answer is: Oslo.']:
            self.assertIsNotNone(ANSWER_PATTERN.match(s))
    def test_max_steps_and_empty_generation(self):
        for generations,steps,reason in [(['Fact.']*2+['So the answer is: x.'],2,'max_steps'),(['','So the answer is: x.'],0,'empty_generation')]:
            m=method(FakeLLM(generations),max_steps=2);m.retriever=S(search=lambda *a,**k:[])
            _,trace=m.answer(Query('x','Q?'))
            self.assertEqual(len(trace.reasoning_steps),steps);self.assertEqual(trace.extra['stop_reason'],reason)
    def test_demonstrations_exclude_eval_ids(self):
        ids=json.loads((SOURCE/'prompt_sets.json').read_text())['hotpotqa']['1']
        m=method(excluded_qids=tuple(ids[:3]))
        self.assertEqual(len(m.cot_examples),12)
        self.assertFalse(set(ids[:3]) & {x[0] for x in m.cot_examples})
    def test_budget_removes_demos_not_question(self):
        m=method(model_context_tokens=350,max_tokens_per_step=300,max_answer_tokens=300)
        prompt,ids=m._prompt([('a','long '*80),('b','short')],'evidence','Keep question?')
        self.assertNotIn('a',ids);self.assertIn('Keep question?',prompt)
        with self.assertRaises(ValueError):m._prompt([],'word '*100,'Keep question?')
    def test_verbatim_source_helpers(self):
        upstream=ast.parse((SOURCE/'commaqa/inference/ircot.py').read_text())
        copied=ast.parse((ROOT/'src/ragbench/methods/process/ircot_source_helpers.py').read_text())
        functions={n.name:ast.dump(n,include_attributes=False) for n in upstream.body if isinstance(n,ast.FunctionDef)}
        for n in copied.body:
            if isinstance(n,ast.FunctionDef):self.assertEqual(ast.dump(n,include_attributes=False),functions[n.name])
    def test_bm25_no_zero_score_padding_and_query_sensitive(self):
        r=BM25Retriever();r.index_documents([Document('a','alpha alpha','first'),Document('b','omega omega','second'),Document('c','unrelated','third')])
        self.assertEqual([d.doc_id for d in r.search('alpha',6)],['a'])
        self.assertEqual([d.doc_id for d in r.search('omega',6)],['b'])
        self.assertEqual(r.search('absent',6),[])
    def test_bm25_cache_includes_title(self):
        r=BM25Retriever();r.index_documents([Document('a','body','alpha')]);r.index_documents([Document('a','body','omega')])
        self.assertEqual(r.search('alpha'),[]);self.assertEqual(r.search('omega')[0].doc_id,'a')

if __name__=='__main__':unittest.main()
