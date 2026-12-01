import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts import run_raptor_eval as r
from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.tree_structures import Node,Tree
from raptor.tree_retriever import TreeRetriever,TreeRetrieverConfig
from raptor.cluster_tree_builder import ClusterTreeConfig

class Embed(BaseEmbeddingModel):
    def create_embedding(self,text):return [1.,0.]

class RAPTORReferenceTests(unittest.TestCase):
    def args(self):
        return S(embed_model='/tmp/embedding',llm_model='answer',summary_model='summary',leaf_only=False,tree_max_tokens=100,
                 tree_num_layers=5,summary_max_tokens=100,top_k=0,answer_max_tokens=128,max_tokens=2000)
    def test_author_source_hashes(self):
        m=json.loads((r.RAPTOR_ROOT/'UPSTREAM.json').read_text())
        for f,h in m['sha256'].items():self.assertEqual(hashlib.sha256((r.RAPTOR_ROOT/f).read_bytes()).hexdigest(),h)
    def test_cluster_default_is_ten(self):
        import inspect
        self.assertEqual(inspect.signature(ClusterTreeConfig).parameters['reduction_dimension'].default,10)
    def test_more_than_five_nodes_under_token_budget(self):
        nodes={i:Node('two words',i,set(),{'EMB':[1.,i*.01]}) for i in range(10)}
        tree=Tree(nodes,{9:nodes[9]},{i:nodes[i] for i in range(9)},1,{0:list(nodes.values())[:9],1:[nodes[9]]})
        cfg=TreeRetrieverConfig(tokenizer=S(encode=lambda s:s.split()),embedding_model=Embed(),context_embedding_model='EMB')
        retriever=TreeRetriever(cfg,tree)
        selected,_=retriever.retrieve_information_collapse_tree('q',top_k=len(nodes),max_tokens=14)
        self.assertEqual(len(selected),7)
    def test_cache_changes_with_build_settings_not_query_budget(self):
        a=self.args();original=r._tree_config_identity(a)
        for field,value in [('summary_model','new'),('tree_max_tokens',150),('embed_model','other')]:
            b=copy.copy(a);setattr(b,field,value);self.assertNotEqual(r._corpus_digest('text',original),r._corpus_digest('text',r._tree_config_identity(b)))
        b=copy.copy(a);b.llm_model='new_reader';b.top_k=20;b.max_tokens=1000
        self.assertEqual(original,r._tree_config_identity(b))
    def test_reject_cache_before_unpickling(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=r._tree_config_identity(self.args());digest=r._corpus_digest('text',cfg)
            p,m=r._tree_paths(root,'dataset','scope',digest);p.write_bytes(b'not a pickle')
            m.write_text(json.dumps({'tree_config':cfg,'tree_digest':digest,'tree_sha256':'wrong'}))
            with patch.object(r,'RetrievalAugmentation') as constructor:
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    r._load_or_build_tree(config=None,context_text='text',cache_dir=root,dataset='dataset',scope='scope',
                        tree_config=cfg,usage=None,build_model='summary',rebuild=False)
                constructor.assert_not_called()
if __name__=='__main__':unittest.main()
