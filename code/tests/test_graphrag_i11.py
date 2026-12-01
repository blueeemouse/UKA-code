"""Run: <graphrag-python> -m unittest tests.test_graphrag_i11 -v."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from graphrag.data_model.entity import Entity
from graphrag.data_model.relationship import Relationship
from graphrag.data_model.community_report import CommunityReport
from graphrag.data_model.text_unit import TextUnit
from graphrag.data_model.covariate import Covariate
from graphrag.query.context_builder import local_context as local
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
from scripts.graphrag_i11 import (DenseRecordIndex, DirectRecordContext, record_groups,
                                 calibrate_candidate_budgets, read_retained_entities,
                                 _render_covariates)


class Tokenizer:
    def encode(self, text):return text.split()
    def num_tokens(self, text):return len(self.encode(text))


class TestI11(unittest.TestCase):
    def setUp(self):
        self.seed = Entity(id='a',short_id='1',title='A',description='seed',community_ids=['c1'],text_unit_ids=['t1'])
        entities = [self.seed, Entity(id='b',short_id='2',title='B')]
        relationships = [Relationship(id='r1',short_id='1',source='A',target='B',description='irrelevant',rank=10),
                         Relationship(id='r2',short_id='2',source='C',target='D',description='answer',rank=1)]
        reports = [CommunityReport(id='p1',short_id='1',title='irrelevant',community_id='c1',full_content='irrelevant'),
                   CommunityReport(id='p2',short_id='2',title='answer',community_id='c2',full_content='answer')]
        units = [TextUnit(id='t1',short_id='1',text='irrelevant'),TextUnit(id='t2',short_id='2',text='answer')]
        self.builder = LocalSearchMixedContext(entities, None, None, text_units=units,
            community_reports=reports, relationships=relationships, tokenizer=Tokenizer())
        self.groups = record_groups(self.builder)
        self.vectors = {k:np.array([[0.,1.],[1.,0.]]) for k in self.groups}
        self.budgets = calibrate_candidate_budgets(self.builder,[self.seed],top_k_relationships=1)

    def direct(self):
        return DirectRecordContext.from_original(self.builder,DenseRecordIndex(self.groups,self.vectors),
                                                self.budgets,'question',np.array([1.,0.]))

    def test_direct_retrieves_disconnected_records_without_graph_helpers(self):
        direct = self.direct()
        with patch.object(local,'_filter_relationships',side_effect=AssertionError('Graph traversal invoked')):
            local_text,local_data = direct._build_local_context([self.seed],top_k_relationships=1)
            report_text,reports = direct._build_community_context([self.seed],max_context_tokens=100)
            source_text,sources = direct._build_text_unit_context([self.seed],max_context_tokens=100)
        self.assertIn('C|D|answer',local_text)
        self.assertEqual(local_data['relationships']['id'].tolist(),['2'])
        self.assertIn('answer',report_text)
        self.assertEqual(sources['sources']['id'].tolist(),['2'])
        self.assertEqual([a['ids'] for a in direct.audit['selection']],[['r2'],['p2'],['t2']])

    def test_baseline_temporary_attributes_cannot_leak_into_direct_records(self):
        direct = self.direct()
        self.builder.relationships['r2'].attributes = {'links': 999}
        selected = direct._select('relationships', 1)
        self.assertIsNone(selected[0].attributes)
        self.assertIsNot(selected[0], self.builder.relationships['r2'])

    def test_direct_selection_does_not_change_with_connectivity(self):
        direct = self.direct()
        first=direct._build_local_context([self.seed],top_k_relationships=1)[1]['relationships']['id'].tolist()
        # After offline calibration, changing graph links must not affect direct discovery.
        direct.entities['a'].text_unit_ids=[]
        direct.entities['a'].community_ids=[]
        for rel in direct.relationships.values():rel.source='unrelated';rel.target='unrelated'
        second=direct._build_local_context([self.seed],top_k_relationships=1)[1]['relationships']['id'].tolist()
        self.assertEqual(first,second)
        self.assertEqual(direct._build_text_unit_context([self.seed])[1]['sources']['id'].tolist(),['2'])

    def test_formatter_and_budget_match_when_candidates_are_same(self):
        self.vectors={k:np.array([[1.,0.],[0.,1.]]) for k in self.groups}
        direct=self.direct()
        original=self.builder._build_local_context([self.seed],top_k_relationships=1,max_context_tokens=100)
        actual=direct._build_local_context([self.seed],top_k_relationships=1,max_context_tokens=100)
        self.assertEqual(original[0],actual[0])
        for k in original[1]:pd.testing.assert_frame_equal(original[1][k],actual[1][k])
        for limit in [0,5,10,20]:
            old=self.builder._build_local_context([self.seed],top_k_relationships=1,max_context_tokens=limit)
            new=direct._build_local_context([self.seed],top_k_relationships=1,max_context_tokens=limit)
            self.assertEqual(old[0],new[0])

    def test_budget_calibration_does_not_mutate_original(self):
        self.builder.relationships['r3']=Relationship(id='r3',short_id='3',source='A',target='E',description='third')
        before=deepcopy(self.builder.relationships)
        budget=calibrate_candidate_budgets(self.builder,[self.seed],top_k_relationships=1)
        self.assertEqual(budget.relationships_by_prefix,[0,1])
        self.assertEqual(before,self.builder.relationships)

    def test_fast_budget_counts_match_official_all_prefixes(self):
        self.builder.relationships['r3'] = Relationship(id='r3',short_id='3',source='A',target='E')
        self.builder.relationships['r4'] = Relationship(id='r4',short_id='4',source='A',target='A')
        seeds=[self.seed,self.builder.entities['b'],self.seed]
        for k in [0,1,5]:
            budgets=calibrate_candidate_budgets(self.builder,seeds,top_k_relationships=k)
            for n in range(len(seeds)+1):
                expected=len(local._filter_relationships(seeds[:n],deepcopy(list(self.builder.relationships.values())),k))
                self.assertEqual(budgets.relationships_by_prefix[n],expected)

    def test_empty_seeds_do_not_fill_unused_slots(self):
        budgets=calibrate_candidate_budgets(self.builder,[],top_k_relationships=1)
        direct=DirectRecordContext.from_original(self.builder,DenseRecordIndex(self.groups,self.vectors),budgets,'q',[1.,0.])
        self.assertTrue(direct._build_local_context([],top_k_relationships=1)[1]['entities'].empty)
        self.assertFalse(direct._build_text_unit_context([])[0])
        self.assertFalse(direct._build_community_context([])[0])

    def test_seed_or_budget_mismatch_fails_closed(self):
        direct=self.direct()
        with self.assertRaises(ValueError):direct._build_local_context([],top_k_relationships=1)
        with self.assertRaises(ValueError):direct._build_local_context([self.seed],top_k_relationships=2)
        with self.assertRaises(ValueError):direct.build_context('different')
        with self.assertRaises(ValueError):direct.build_context('question',return_candidate_context=True)

    def test_covariate_renderer_matches_official(self):
        record=Covariate(id='c',short_id='1',subject_id='A',subject_type='entity',covariate_type='claim',attributes={'description':'answer'})
        old=local.build_covariates_context([self.seed],[record],tokenizer=Tokenizer(),context_name='claims')
        new=_render_covariates([record],Tokenizer(),8000,'|','claims')
        self.assertEqual(old[0],new[0]);pd.testing.assert_frame_equal(old[1],new[1])

    def test_retain_unclustered_does_not_add_higher_level_memberships(self):
        entities=pd.DataFrame([dict(id=i,title=i,type='entity',human_readable_id=n,description=i,degree=1,text_unit_ids=['t']) for n,i in enumerate(['a','b','c'])])
        communities=pd.DataFrame([dict(community=1,level=1,entity_ids=['a']),dict(community=9,level=3,entity_ids=['a','c'])])
        result={e.id:e for e in read_retained_entities(entities,communities,2)}
        self.assertEqual(set(result),{'a','b'})
        self.assertEqual(result['a'].community_ids,['1'])
        self.assertEqual(result['b'].community_ids,['-1'])


if __name__=='__main__':unittest.main()
