"""I11: direct record retrieval with the official GraphRAG Local execution.

No installed package is patched. The official local packing loop and renderers
are reused. A paired, offline budget calibration passes ONLY candidate counts
(and the common entity seeds) to the direct branch, never graph-selected IDs.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from types import FunctionType
from typing import Any

import numpy as np
import pandas as pd

from graphrag.query.context_builder import local_context as local
from graphrag.query.context_builder.community_context import build_community_context
from graphrag.query.context_builder.source_context import build_text_unit_context
from graphrag.query.input.retrieval.covariates import to_covariate_dataframe
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext


def isolated_function(function, **replacements):
    """Bind function-local dependencies without changing module globals."""
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    result = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def read_retained_entities(entities, communities, level):
    """Preserve <=level membership exactly and also retain unclustered entities."""
    from graphrag.query import indexer_adapters as adapters
    reader = isolated_function(
        adapters.read_indexer_entities,
        _filter_under_community_level=lambda df, community_level: df[
            (df.level <= community_level) | df.level.isna()
        ],
    )
    return reader(entities, communities, level)


def record_groups(builder):
    """Eligible records from this workspace only; no rewriting or graph traversal."""
    groups = {
        'relationships': list(builder.relationships.values()),
        'reports': list(builder.community_reports.values()),
        'sources': list(builder.text_units.values()),
    }
    for name, records in builder.covariates.items():
        if name.lower() in groups:
            raise ValueError(f'Reserved covariate type: {name}')
        groups[name.lower()] = list(records)
    return groups


def record_text(kind, record):
    if kind == 'relationships':
        return '\n'.join([record.source, record.target, record.description or ''])
    if kind == 'reports':
        return '\n'.join([record.title, record.full_content or record.summary or ''])
    if kind == 'sources':
        return record.text
    return '\n'.join([record.subject_id, *[str(v) for v in (record.attributes or {}).values()]])


@dataclass
class CandidateBudgets:
    seed_ids: list[str]
    reports: int
    sources: int
    relationships_by_prefix: list[int]
    covariates_by_prefix: dict[str, list[int]]
    top_k_relationships: int


def calibrate_candidate_budgets(builder, seeds, *, top_k_relationships=10,
                                relationship_ranking_attribute='rank', min_community_rank=0):
    """Offline matched-count control, NOT part of I11 online retrieval.

    Official Local keeps all internal edges plus at most k*n external edges;
    k is not an absolute relationship cap. Calibrate the exact pre-truncation
    counts for EVERY seed prefix (the official packer may roll back a prefix).
    No relationship/source/community candidate identifiers leave this function.
    """
    community_ids = {c for e in seeds for c in (e.community_ids or [])}
    reports = sum(c in community_ids and r.rank is not None and r.rank >= min_community_rank
                  for c, r in builder.community_reports.items())
    sources = len({u for e in seeds for u in (e.text_unit_ids or []) if u in builder.text_units})
    # Count the official selector's output without sorting/deep-copying the whole
    # graph for each prefix. Its returned length is all internal edges plus the
    # capped external edges (the <=1 external-edge branch bypasses that cap).
    first_position = {}
    for n, entity in enumerate(seeds, 1):
        first_position.setdefault(entity.title, n)
    outside = len(seeds) + 1
    relations = list(builder.relationships.values())
    source_positions = np.fromiter((first_position.get(r.source, outside) for r in relations), dtype=np.int32)
    target_positions = np.fromiter((first_position.get(r.target, outside) for r in relations), dtype=np.int32)
    rel_counts = [0]
    cov_counts = {name.lower(): [0] for name in builder.covariates}
    for n in range(1, len(seeds) + 1):
        source_in, target_in = source_positions <= n, target_positions <= n
        internal = int(np.count_nonzero(source_in & target_in))
        external = int(np.count_nonzero(source_in ^ target_in))
        rel_counts.append(internal + (external if external <= 1 else min(external, top_k_relationships * n)))
        for name, records in builder.covariates.items():
            # Match the official selector, including multiplicity of same-title seeds.
            cov_counts[name.lower()].append(sum(r.subject_id == e.title for e in seeds[:n] for r in records))
    return CandidateBudgets([e.id for e in seeds], int(reports), sources, rel_counts,
                            cov_counts, top_k_relationships)


class DenseRecordIndex:
    """Cosine ranking of unchanged record text, with deterministic ID tie breaks."""
    def __init__(self, groups, vectors):
        # Official graph selectors attach temporary degree/link attributes in-place.
        # Keep direct records immutable with respect to the paired graph run.
        self.groups = deepcopy(groups)
        self.vectors = {}
        self.calls = []
        for kind, records in groups.items():
            arr = np.asarray(vectors[kind], dtype=np.float32)
            if arr.ndim != 2 or len(arr) != len(records) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid record embeddings: {kind}')
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            self.vectors[kind] = arr / np.maximum(norms, 1e-12)

    def ranked(self, kind, query_vector, *, allowed=None):
        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim != 1 or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
            raise ValueError('Invalid query embedding')
        q = q / np.linalg.norm(q)
        scores = self.vectors[kind] @ q
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), str(self.groups[kind][i].id)))
        if allowed is not None:
            order = [i for i in order if allowed(self.groups[kind][i])]
        self.calls.append({'type': kind, 'scored_records': len(scores)})
        return [(self.groups[kind][i], float(scores[i])) for i in order]


def _render_covariates(records, tokenizer, max_context_tokens, column_delimiter, context_name):
    """Same table fields and prefix packing as official build_covariates_context."""
    frame = to_covariate_dataframe(records)
    if frame.empty:
        return '', frame
    text = f'-----{context_name}-----\n' + column_delimiter.join(frame.columns) + '\n'
    used = tokenizer.num_tokens(text)
    count = 0
    for row in frame.itertuples(index=False, name=None):
        line = column_delimiter.join(str(v) for v in row) + '\n'
        tokens = tokenizer.num_tokens(line)
        if used + tokens > max_context_tokens:
            break
        text += line
        used += tokens
        count += 1
    return text, frame.iloc[:count].copy()


class DirectRecordContext(LocalSearchMixedContext):
    """Replace candidate discovery, retaining the upstream context-packing loop."""
    @classmethod
    def from_original(cls, original, index, budgets, query, query_vector, *, copy_source_records=True):
        result = cls.__new__(cls)
        # Avoid mutation leaking into the paired baseline (official helpers add attrs).
        result.__dict__ = dict(original.__dict__)
        if copy_source_records:
            for key in ('entities', 'relationships', 'text_units', 'community_reports', 'covariates'):
                setattr(result, key, deepcopy(getattr(original, key)))
        # The batch runner can share a read-only builder; selected records still
        # come from the isolated index and are copied before official rendering.
        result.index = index
        result.budgets = budgets
        result.query = query
        result.query_vector = query_vector
        result.audit = {'mode': 'direct', 'selection': [], 'seed_ids': budgets.seed_ids,
                        'candidate_budget_source': 'offline_paired_graph_counts',
                        'online_adjacency_expansion': False}
        result._rankings = {}
        return result

    def build_context(self, query, **kwargs):
        if query != self.query or kwargs.get('conversation_history') is not None:
            raise ValueError('I11 budgets/query vector must match the exact effective query')
        if kwargs.get('return_candidate_context', False):
            raise ValueError('Use I11 audit for candidate IDs; graph candidate diagnostics are disabled')
        self.audit['selection'] = []
        self._rankings = {}
        return super().build_context(query=query, **kwargs)

    def _check_seeds(self, selected_entities):
        if [e.id for e in selected_entities] != self.budgets.seed_ids:
            raise ValueError('Seed retrieval changed after budget calibration')

    def _select(self, kind, cap, *, min_rank=None):
        key = (kind, min_rank)
        if key not in self._rankings:
            predicate = None if min_rank is None else lambda r: r.rank is not None and r.rank >= min_rank
            self._rankings[key] = self.index.ranked(kind, self.query_vector, allowed=predicate)
        hits = self._rankings[key][:cap]
        self.audit['selection'].append({'type': kind, 'cap': cap, 'available': len(self._rankings[key]),
                                       'ids': [r.id for r, _ in hits], 'scores': [s for _, s in hits]})
        return deepcopy([r for r, _ in hits])

    def _build_community_context(self, selected_entities, **kwargs):
        self._check_seeds(selected_entities)
        args = dict(kwargs)
        args.pop('return_candidate_context', None)
        records = self._select('reports', self.budgets.reports, min_rank=args.get('min_community_rank', 0))
        text, data = build_community_context(community_reports=records, tokenizer=self.tokenizer,
                                             shuffle_data=False, single_batch=True, **args)
        return ('\n\n'.join(text) if isinstance(text, list) else text), data

    def _build_text_unit_context(self, selected_entities, **kwargs):
        self._check_seeds(selected_entities)
        args = dict(kwargs)
        args.pop('return_candidate_context', None)
        records = self._select('sources', self.budgets.sources)
        return build_text_unit_context(records, tokenizer=self.tokenizer, shuffle_data=False, **args)

    def _build_local_context(self, selected_entities, **kwargs):
        self._check_seeds(selected_entities)
        if kwargs.get('top_k_relationships', 10) != self.budgets.top_k_relationships:
            raise ValueError('Relationship budget configuration changed')

        def select_relationships(selected_entities, **unused):
            return self._select('relationships', self.budgets.relationships_by_prefix[len(selected_entities)])

        # Keep the complete official relationship renderer; replace only its selector.
        relationship_renderer = isolated_function(local.build_relationship_context,
                                                    _filter_relationships=select_relationships)

        def covariate_renderer(selected_entities, covariates, tokenizer, max_context_tokens,
                               column_delimiter, context_name):
            kind = context_name.lower()
            records = self._select(kind, self.budgets.covariates_by_prefix[kind][len(selected_entities)])
            return _render_covariates(records, tokenizer, max_context_tokens, column_delimiter, context_name)

        pack = isolated_function(LocalSearchMixedContext._build_local_context,
                                 build_relationship_context=relationship_renderer,
                                 build_covariates_context=covariate_renderer)
        return pack(self, selected_entities=selected_entities, **kwargs)
