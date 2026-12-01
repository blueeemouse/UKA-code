from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.llm.base import LLMResponse
from ragbench.methods.classic.naive_rag import NaiveRAG, NaiveRAGConfig
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark

class Retriever:
    def __init__(self):
        self.builds = 0
        self.queries = []
    def index_documents(self, docs):
        self.builds += 1
        self.docs = docs
    def search(self, query, top_k=5):
        self.queries.append(query)
        return self.docs[:top_k]

class LLM:
    def complete(self, prompt, **kwargs):
        return LLMResponse(text='answer', prompt_tokens=1, completion_tokens=1)

def test_naive_rag_builds_once_then_retrieves_per_question(tmp_path):
    retriever = Retriever()
    method = NaiveRAG(retriever, LLM(), NaiveRAGConfig(method_name='naive_rag'))
    sample = Sample(qid='conversation', question='', answers=[], sample_id='conversation',
                    context_docs=[Document(doc_id='d1', text='context')],
                    qa_items=[{'qid': 'q1', 'question': 'first?', 'answers': ['answer']},
                              {'qid': 'q2', 'question': 'second?', 'answers': ['answer']}])
    metrics = run_memory_benchmark(method, [sample], tmp_path, 'test', progress=False)
    assert retriever.builds == 1
    assert retriever.queries == ['first?', 'second?']
    assert metrics['prepare_records'] == 1
    assert metrics['n_questions'] == 2
