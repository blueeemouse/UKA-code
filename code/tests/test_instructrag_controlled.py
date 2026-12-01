import unittest
from types import SimpleNamespace
from ragbench.core.types import Document, Answer, Trace, Query
from ragbench.methods.agentic.instructrag_controlled import (
    ControlledInstructRAG, decision_from_text, merge_hits, ReaderView)

class Tokenizer:
    def encode(self, text, **kwargs): return text.split()

class Fake(ControlledInstructRAG):
    def __init__(self,mode,stop_at):
        self.mode=mode;self.stop_at=stop_at;self.events=[];self.inputs=[];self.calls=0;self.searches=[]
    def control(self,q,previous,evidence):
        self.inputs.append((list(previous),evidence));self.calls+=1
        return dict(next_query=f'q{self.calls+1}',stop=self.calls==self.stop_at)
    def search(self,q):
        self.searches.append(q)
        return dict(query=q,hits=[(Document('a','A'),2.),(Document('b','B'),1.)])
    def set_hits(self,hits): self.hits=hits
    def build_reader_view(self): return ReaderView('unchanged',[dict(id='D1',text='A')],{})
    def finish(self,q,view): return Answer('x'),Trace()

class Tests(unittest.TestCase):
    def test_control_branches(self):
        for mode,stop,expected in [('planned',1,3),('feedback',1,3),('adaptive',1,1),('adaptive',2,2),('adaptive',0,3)]:
            with self.subTest(mode=mode,stop=stop):
                m=Fake(mode,stop);_,t=m.answer(Query('id','q1'))
                self.assertEqual(len(m.searches),expected)
                self.assertEqual(m.calls,1 if expected==1 else 2)
                if mode=='planned': self.assertTrue(all(e is None for _,e in m.inputs))
                else: self.assertTrue(all(e for _,e in m.inputs))
                self.assertEqual(t.extra['rounds'],expected)
    def test_invalid_and_valid_stop(self):
        import json
        def parse(**change):
            d=dict(sufficient=True,evidence_ids=['D1'],missing_information='',next_query='new')
            d.update(change)
            return decision_from_text(json.dumps(d),'original',['original'],['D1'],Tokenizer())
        self.assertTrue(parse()['stop'])
        self.assertFalse(parse(evidence_ids=['D9'])['stop'])
        self.assertFalse(parse(evidence_ids=[])['stop'])
        self.assertTrue(parse(next_query=' ORIGINAL ')['stop'])
        self.assertEqual(parse(next_query='')['next_query'],'original')
        self.assertFalse(decision_from_text('broken','q',['q'],[],Tokenizer())['stop'])
    def test_reader_usage_and_failure_preserved(self):
        from ragbench.methods.agentic.instructrag_controlled import PublishedICL
        import time
        m=object.__new__(PublishedICL)
        m.started=time.perf_counter()
        m.events=[dict(stage='controller',usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12))]
        usage=SimpleNamespace(model_dump=lambda:dict(prompt_tokens=20,completion_tokens=3,total_tokens=23))
        response=SimpleNamespace(usage=usage,choices=[SimpleNamespace(text='Final answer: yes')])
        original=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:response))
        m.client=original
        def generate(q,prompt):
            m.client.completions.create(model='fake',prompt=prompt,max_tokens=5)
            return Answer('yes'),Trace(raw_completion='Final answer: yes')
        m.generate_from_prompt=generate
        answer,trace=m.finish(Query('id','q'),ReaderView('prompt',[],{}))
        self.assertEqual(trace.token_usage['total_tokens'],35)
        self.assertIs(m.client,original)
        def fail(q,prompt):
            m.client.completions.create(model='fake',prompt=prompt,max_tokens=5)
            raise ValueError('post-response validation failure')
        m.generate_from_prompt=fail
        with self.assertRaises(ValueError): m.finish(Query('id','q'),ReaderView('prompt',[],{}))
        self.assertEqual(m.events[-1]['usage']['total_tokens'],23)
        self.assertIs(m.client,original)

    def test_fusion_dedup_and_stability(self):
        a,b,c=[Document(x,x) for x in 'abc']
        r1=dict(query='q',hits=[(a,10.),(b,2.)])
        self.assertEqual(merge_hits([r1])[0],r1['hits'])
        self.assertEqual(merge_hits([r1,dict(query=' Q ',hits=r1['hits'])])[0],r1['hits'])
        hits,scores=merge_hits([r1,dict(query='other',hits=[(c,8.),(b,1.),(b,1.)])])
        self.assertEqual([d.doc_id for d,_ in hits],['b','a','c'])
        self.assertAlmostEqual(scores['b'],2/62)
        self.assertEqual(len(set(d.doc_id for d,_ in hits)),3)

if __name__=='__main__': unittest.main()
