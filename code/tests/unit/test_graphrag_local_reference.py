import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import AsyncMock,patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.run_graphrag_local_reference import reference_config,query_official,validate_index
from graphrag.config.models.local_search_config import LocalSearchConfig

class GraphRAGLocalReferenceTests(unittest.TestCase):
    def args(self):return S(llm_model='qwen',llm_base_url='http://127.0.0.1:8010/v1',embed_model='minilm',
        embed_base_url='http://127.0.0.1:8013/v1',index_max_tokens=4096,embed_dimensions=384,
        llm_max_tokens=1024,community_level=2,response_type='Single Short Answer',answer_style='official')
    def test_defaults_and_embedding_dimensions(self):
        cfg=reference_config(self.args(),Path('/tmp/graph-test'))
        self.assertEqual(cfg.local_search,LocalSearchConfig())
        self.assertTrue(cfg.cluster_graph.use_lcc)
        self.assertEqual(cfg.community_reports.max_input_length,8000)
        self.assertEqual(cfg.community_reports.max_length,2000)
        self.assertEqual(cfg.chunking.size,1200)
        self.assertIsNone(cfg.extract_graph.prompt)
        self.assertIsNone(cfg.local_search.prompt)
        self.assertTrue(all(x.vector_size==384 for x in cfg.vector_store.index_schema.values()))
    def test_partial_reports_allowed_and_coverage_recorded(self):
        import pandas as pd
        tables={k:pd.DataFrame({'id':['a']}) for k in ['entities','relationships','text_units']}
        tables['communities']=pd.DataFrame({'community':[1,2]})
        tables['community_reports']=pd.DataFrame({'community':[1]})
        with patch('pandas.read_parquet',side_effect=lambda p:tables[p.stem]):
            result=validate_index(Path('/tmp/index'))
            self.assertEqual(result['missing_community_reports'],1)
            self.assertEqual(result['community_report_coverage'],0.5)
            tables['community_reports']=pd.DataFrame({'community':[1,2]})
            self.assertEqual(validate_index(Path('/tmp/index'))['community_reports'],2)
    def test_official_api_and_cwd_restore(self):
        a=self.args();cfg=reference_config(a,Path('/tmp/graph-test'));cfg.local_search.prompt='wrong.txt'
        start=Path.cwd()
        import os
        def load(**kwargs):os.chdir('/tmp');return cfg
        mock=AsyncMock(return_value=('answer',{}))
        with patch('graphrag.config.load_config.load_config',side_effect=load),patch('graphrag.api.query.local_search',mock),patch('pandas.read_parquet',return_value=None):
            self.assertEqual(query_official(Path('/tmp/graph-test'),a,'question',Path('/tmp/logs')),('answer',{}))
        self.assertEqual(Path.cwd(),start)
        call=mock.call_args.kwargs
        self.assertEqual(call['community_level'],2)
        self.assertEqual(call['config'].local_search,LocalSearchConfig())
        self.assertIsNone(call['config'].local_search.prompt)
        self.assertEqual(call['query'],'question')
    def test_short_answer_changes_only_query_prompt(self):
        from scripts.run_graphrag_local_reference import SHORT_ANSWER_PROMPT
        a=self.args();a.answer_style='short';cfg=reference_config(a,Path('/tmp/graph-test'))
        index_defaults=cfg.model_dump(mode='json')
        mock=AsyncMock(return_value=('yes',{}))
        with patch('graphrag.config.load_config.load_config',return_value=cfg),patch('graphrag.api.query.local_search',mock),patch('pandas.read_parquet',return_value=None):
            query_official(Path('/tmp/graph-test'),a,'question',Path('/tmp/logs'))
        local=mock.call_args.kwargs['config'].local_search.model_dump()
        self.assertEqual(local.pop('prompt'),str(SHORT_ANSWER_PROMPT))
        official=LocalSearchConfig().model_dump();official.pop('prompt')
        self.assertEqual(local,official)
        self.assertEqual(cfg.chunking.model_dump(mode='json'),index_defaults['chunking'])
        self.assertEqual(cfg.extract_graph.model_dump(mode='json'),index_defaults['extract_graph'])
if __name__=='__main__':unittest.main()
