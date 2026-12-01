"""Local two-field BM25 and an adapter to the author's IRCoT retrieval server.

Local backend mirrors title+paragraph BM25 (k1=1.2,b=.75), English stop words
and Porter stemming. It is NOT byte-identical to Elasticsearch's English
analyzer, field norms or shard statistics. Use AuthorIRCoTRetriever with the
original server/corpus for exact Elasticsearch retrieval.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re
from ..core.types import Document

ENGLISH_STOP = frozenset('a an and are as at be but by for if in into is it no not of on or such that the their then there these they this to was will with'.split())

class BM25Retriever:
    name = 'bm25-local-english-two-field'
    def __init__(self, k1=1.2, b=.75):
        from nltk.stem import PorterStemmer
        self.stemmer = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
        self.k1, self.b = k1, b
        self._signature = None
        self._corpus = []
    def tokenize(self, text):
        text = re.sub(r"['’]s\b", '', text.lower())
        return [self.stemmer.stem(w) for w in re.findall(r'\w+', text) if w not in ENGLISH_STOP]
    def index_documents(self, docs):
        signature = tuple((d.doc_id, d.title, d.text) for d in docs)
        if signature == self._signature:
            return
        if len({d.doc_id for d in docs}) != len(docs):
            raise ValueError('Duplicate corpus doc_ids')
        self._signature = signature
        self._corpus = list(docs)
        self.fields = []
        for field in ['title', 'text']:
            counts = [Counter(self.tokenize(getattr(d, field) or '')) for d in docs]
            lengths = [sum(c.values()) for c in counts]
            postings = defaultdict(list)
            for i, c in enumerate(counts):
                for term, tf in c.items():
                    postings[term].append((i, tf))
            self.fields.append((lengths, sum(lengths)/max(1,len(docs)), postings))
    def search(self, query, top_k=6):
        if top_k < 1:
            raise ValueError('top_k must be positive')
        scores = defaultdict(float)
        terms = set(self.tokenize(query))
        for lengths, avg, postings in self.fields:
            n = sum(length > 0 for length in lengths)
            for term in terms:
                hits = postings.get(term, [])
                if not hits:
                    continue
                idf = math.log(1 + (n-len(hits)+.5)/(len(hits)+.5))
                for i, tf in hits:
                    norm = self.k1*(1-self.b+self.b*lengths[i]/max(avg,1e-12))
                    scores[i] += idf*tf/(tf+norm)
        # Like the author server: buffer hits, deduplicate paragraph text, then top-k.
        order = sorted(scores, key=lambda i: (-scores[i], i))[:100]
        unique = {}
        for i in order:
            unique[self._corpus[i].text.strip().lower()] = i
        order = sorted(unique.values(), key=lambda i: (-scores[i], i))[:top_k]
        return [replace(self._corpus[i], score=scores[i]) for i in order]

class AuthorIRCoTRetriever:
    name = 'ircot-author-elasticsearch-server'
    def __init__(self, url, corpus_name):
        import requests
        self.url, self.corpus_name = url.rstrip('/'), corpus_name
        self.session = requests.Session()
    def index_documents(self, docs):
        # Author server owns its full, prebuilt corpus; local candidates are unused.
        pass
    def search(self, query, top_k=6):
        if not query.strip():
            return []
        r = self.session.post(self.url+'/retrieve', json={
            'retrieval_method':'retrieve_from_elasticsearch', 'query_text':query,
            'max_hits_count':top_k,'corpus_name':self.corpus_name,
            'document_type':'title_paragraph_text'}, timeout=180)
        r.raise_for_status()
        rows = r.json()['retrieval']
        if any(x['corpus_name'] != self.corpus_name for x in rows):
            raise ValueError('Author server returned a different corpus')
        return [Document(str(x['id']),x['paragraph_text'],x['title'],x.get('score')) for x in rows]
