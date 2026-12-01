"""Explicit query-only adaptation of the installed official Local engine."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import pandas as pd


def _direct_tokens(value: object) -> set[str]:
    """Small deterministic lexical scorer used only for I11 candidate ranking."""
    return {
        token for token in re.findall(r"[a-z0-9]+", str(value).lower())
        if len(token) > 2
    }


def _direct_rank(records, query: str, text_fn):
    query_tokens = _direct_tokens(query)
    ranked = []
    for position, record in enumerate(records):
        text = text_fn(record)
        overlap = len(query_tokens & _direct_tokens(text))
        ranked.append((overlap, -position, record))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked]


def _direct_relationship_context(relationships, tokenizer, max_context_tokens, *, include_weight=True):
    """Render directly-ranked relationship records in the native Local format."""
    if not relationships:
        return "", pd.DataFrame()
    header = ["id", "source", "target", "description"]
    if include_weight:
        header.append("weight")
    attrs = list((relationships[0].attributes or {}).keys())
    attrs = [name for name in attrs if name not in header]
    header.extend(attrs)
    text = "-----Relationships-----\n" + "|".join(header) + "\n"
    rows = []
    used = tokenizer.num_tokens(text)
    for rel in relationships:
        row = [rel.short_id or "", rel.source, rel.target, rel.description or ""]
        if include_weight:
            row.append(str(rel.weight or ""))
        row.extend(str((rel.attributes or {}).get(name, "")) for name in attrs)
        line = "|".join(row) + "\n"
        if used + tokenizer.num_tokens(line) > max_context_tokens:
            break
        text += line
        rows.append(row)
        used += tokenizer.num_tokens(line)
    return text, pd.DataFrame(rows, columns=header) if rows else pd.DataFrame()


def _direct_text_context(text_units, tokenizer, max_context_tokens):
    from graphrag.query.context_builder.source_context import build_text_unit_context

    return build_text_unit_context(
        text_units=list(text_units), tokenizer=tokenizer,
        shuffle_data=False, max_context_tokens=max_context_tokens,
        context_name="Sources",
    )


class _NoGraphExpansionContextBuilder:
    """Local context builder for I11: seed entities, then direct record search.

    The entity seed lookup remains GraphRAG's native vector lookup. Relationship,
    source-text, and community candidates are instead ranked directly against the
    question; no selected entity is used to traverse graph adjacency.
    """

    def __init__(self, baseline_builder):
        self._baseline = baseline_builder
        self.entities = baseline_builder.entities
        self.community_reports = baseline_builder.community_reports
        self.text_units = baseline_builder.text_units
        self.relationships = baseline_builder.relationships
        self.covariates = baseline_builder.covariates
        self.entity_text_embeddings = baseline_builder.entity_text_embeddings
        self.text_embedder = baseline_builder.text_embedder
        self.tokenizer = baseline_builder.tokenizer
        self.embedding_vectorstore_key = baseline_builder.embedding_vectorstore_key

    def build_context(self, query: str, conversation_history=None, **kwargs):
        from graphrag.query.context_builder.builders import ContextBuilderResult
        from graphrag.query.context_builder.community_context import build_community_context
        from graphrag.query.context_builder.entity_extraction import map_query_to_entities
        from graphrag.query.context_builder.local_context import build_entity_context

        if conversation_history:
            history = "\n".join(conversation_history.get_user_turns(
                kwargs.get("conversation_history_max_turns", 5)
            ))
            if history:
                query = f"{query}\n{history}"
        max_context_tokens = int(kwargs.get("max_context_tokens", 8000))
        text_unit_prop = float(kwargs.get("text_unit_prop", 0.5))
        community_prop = float(kwargs.get("community_prop", 0.25))
        if community_prop + text_unit_prop > 1:
            raise ValueError("community_prop + text_unit_prop must not exceed 1")
        selected_entities = map_query_to_entities(
            query=query,
            text_embedding_vectorstore=self.entity_text_embeddings,
            text_embedder=self.text_embedder,
            all_entities_dict=self.entities,
            embedding_vectorstore_key=self.embedding_vectorstore_key,
            include_entity_names=kwargs.get("include_entity_names") or [],
            exclude_entity_names=kwargs.get("exclude_entity_names") or [],
            k=int(kwargs.get("top_k_mapped_entities", 10)),
            oversample_scaler=2,
        )

        final_context = []
        final_data = {}
        community_tokens = max(int(max_context_tokens * community_prop), 0)
        reports = _direct_rank(
            list(self.community_reports.values()), query,
            lambda report: " ".join(str(value) for value in (
                getattr(report, "title", ""), getattr(report, "summary", ""),
                getattr(report, "full_content", ""),
            )),
        )
        if reports:
            report_text, report_data = build_community_context(
                community_reports=reports, tokenizer=self.tokenizer,
                use_community_summary=kwargs.get("use_community_summary", False),
                column_delimiter=kwargs.get("column_delimiter", "|"),
                shuffle_data=False, include_community_rank=kwargs.get("include_community_rank", False),
                min_community_rank=kwargs.get("min_community_rank", 0),
                max_context_tokens=community_tokens, single_batch=True,
                context_name=kwargs.get("community_context_name", "Reports"),
            )
            if isinstance(report_text, list):
                report_text = "\n\n".join(report_text)
            if str(report_text).strip():
                final_context.append(str(report_text)); final_data.update(report_data)

        local_tokens = max(int(max_context_tokens * (1 - community_prop - text_unit_prop)), 0)
        entity_text, entity_data = build_entity_context(
            selected_entities=selected_entities, tokenizer=self.tokenizer,
            max_context_tokens=local_tokens,
            column_delimiter=kwargs.get("column_delimiter", "|"),
            include_entity_rank=kwargs.get("include_entity_rank", False),
            rank_description=kwargs.get("rank_description", "number of relationships"),
            context_name="Entities",
        )
        if entity_text.strip():
            final_context.append(entity_text); final_data["entities"] = entity_data

        # Match the baseline upper bound (top-k relationships per mapped entity),
        # but rank that many records globally instead of traversing adjacency.
        relation_limit = int(kwargs.get("top_k_relationships", 10)) * max(1, len(selected_entities))
        relations = _direct_rank(
            list(self.relationships.values()), query,
            lambda rel: f"{rel.source} {rel.target} {rel.description or ''}",
        )[:relation_limit]
        rel_text, rel_data = _direct_relationship_context(
            relations, self.tokenizer,
            max(local_tokens - self.tokenizer.num_tokens(entity_text), 0),
            include_weight=kwargs.get("include_relationship_weight", False),
        )
        if rel_text.strip():
            final_context.append(rel_text); final_data["relationships"] = rel_data

        # Preserve the baseline context-record schema even when claims are
        # disabled/empty; no claim records are discovered in I11.
        for covariate_name in self.covariates:
            final_data.setdefault(str(covariate_name).lower(), pd.DataFrame())

        units = _direct_rank(list(self.text_units.values()), query, lambda unit: unit.text)
        text_tokens = max(int(max_context_tokens * text_unit_prop), 0)
        source_text, source_data = _direct_text_context(units, self.tokenizer, text_tokens)
        if source_text.strip():
            final_context.append(source_text); final_data.update(source_data)
        return ContextBuilderResult("\n\n".join(final_context), final_data)


def query_local(workspace: Path, args, question: str):
    """Run official Local search with explicit prompt and endpoint settings."""
    original_cwd = Path.cwd()
    prompt_path = getattr(args, "local_search_prompt", None)
    prompt = Path(prompt_path).read_text(encoding="utf-8") if prompt_path else None
    try:
        return _query_local(workspace.resolve(), args, question, prompt)
    finally:
        os.chdir(original_cwd)


def _query_local(workspace: Path, args, question: str, prompt: str | None):
    import graphrag.api.query as api
    from graphrag.callbacks.noop_query_callbacks import NoopQueryCallbacks
    from graphrag.config.load_config import load_config

    config = load_config(root_dir=workspace)
    # A resumed workspace may still contain the endpoint used during indexing.
    config.get_completion_model_config(
        config.local_search.completion_model_id
    ).api_base = args.llm_base_url
    config.get_embedding_model_config(
        config.local_search.embedding_model_id
    ).api_base = args.embed_base_url
    tables = {
        name: pd.read_parquet(workspace / "output" / f"{name}.parquet")
        for name in (
            "entities",
            "communities",
            "community_reports",
            "text_units",
            "relationships",
        )
    }
    covariates = workspace / "output" / "covariates.parquet"
    if prompt is None:
        prompt = api.load_search_prompt(config.local_search.prompt)
    level = (
        None
        if getattr(args, "include_unclustered_entities", False)
        else args.community_level
    )
    context = {}

    def on_context(value):
        context.update(value)

    callback = NoopQueryCallbacks()
    callback.on_context = on_context
    engine = api.get_local_search_engine(
        config=config,
        reports=api.read_indexer_reports(
            tables["community_reports"], tables["communities"], args.community_level
        ),
        text_units=api.read_indexer_text_units(tables["text_units"]),
        entities=api.read_indexer_entities(tables["entities"], tables["communities"], level),
        relationships=api.read_indexer_relationships(tables["relationships"]),
        covariates={
            "claims": (
                api.read_indexer_covariates(pd.read_parquet(covariates))
                if covariates.exists()
                else []
            )
        },
        description_embedding_store=api.get_embedding_store(
            config.vector_store, api.entity_description_embedding
        ),
        response_type=args.response_type,
        system_prompt=prompt,
        callbacks=[callback],
    )
    if getattr(args, "no_graph_expansion", False):
        # Keep GraphRAG's official answer engine, prompt, tokenizer, budgets,
        # and entity seed lookup; replace only adjacency-based context growth.
        engine.context_builder = _NoGraphExpansionContextBuilder(engine.context_builder)

    async def run():
        return "".join([chunk async for chunk in engine.stream_search(query=question)])

    prediction = asyncio.run(run())
    if getattr(args, "no_graph_expansion", False):
        context["retrieval_mode"] = "direct_records_lexical"
        context["direct_record_index"] = {
            "created": False,
            "embedding_calls": 0,
            "source": "existing GraphRAG parquet records",
        }
        context["direct_candidate_counts"] = {
            key: int(len(value)) for key, value in context.items()
            if isinstance(value, pd.DataFrame)
        }
    return prediction, context


def serialize_context(context):
    """Retain actual table contents instead of pandas' abbreviated repr."""
    if isinstance(context, dict):
        return {key: serialize_context(value) for key, value in context.items()}
    if isinstance(context, pd.DataFrame):
        import json

        return json.loads(context.to_json(orient="records", force_ascii=False))
    return context
