"""I04 reader-only ablations for Zep/Graphiti retrieval results.

The class in this module intentionally owns only answer-context rendering.  It
does not construct, mutate, or search a Graphiti graph; the shared Zep runner
continues to own those baseline operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RenderedZepContext:
    """Reader context plus auditable source-selection metadata."""

    text: str
    trace_extra: dict[str, Any]


class _ZepContextRenderer:
    """Render a selected subset of the result granularities.

    Search and graph construction remain owned by the shared Zep runner.  The
    renderer is deliberately the only moving part between the I04 reader
    conditions, so paired runs can reuse the same graph and search result
    schema.
    """

    mode = "custom"

    """Render selected retrieved records for the I04 answer reader.

    This mirrors the baseline edge formatting in ``search_ctx`` exactly,
    including temporal fields. Entity summaries and communities are never
    rendered by the I04 variants; episodes are opt-in.
    """

    def __init__(
        self,
        *,
        edge_limit: int = 5,
        episode_limit: int | None = None,
        include_episodes: bool = False,
    ) -> None:
        if edge_limit <= 0:
            raise ValueError("edge_limit must be positive")
        if episode_limit is not None and episode_limit <= 0:
            raise ValueError("episode_limit must be positive or None")
        self.edge_limit = edge_limit
        self.episode_limit = episode_limit
        self.include_episodes = include_episodes

    @staticmethod
    def _item_id(item: Any, fallback: str) -> str:
        return str(getattr(item, "uuid", fallback))

    @staticmethod
    def _format_edge(edge: Any) -> str:
        name = getattr(edge, "name", "")
        fact = getattr(edge, "fact", "")
        parts = [f"{name}: {fact}"]
        if getattr(edge, "expired_at", None):
            parts.append(f"(Expired at: {edge.expired_at})")
        if getattr(edge, "valid_at", None):
            parts.append(f"(Valid from: {edge.valid_at})")
        if getattr(edge, "invalid_at", None):
            parts.append(f"(Valid until: {edge.invalid_at})")
        return "".join(parts)

    def render(self, results: Any) -> RenderedZepContext:
        edges = list(getattr(results, "edges", None) or [])
        visible_edges = edges[: self.edge_limit]
        lines = [self._format_edge(edge) for edge in visible_edges]
        episodes = list(getattr(results, "episodes", None) or [])
        visible_episodes = (
            episodes if self.episode_limit is None else episodes[: self.episode_limit]
        )
        text = "[Edges]\n" + "\n".join(lines) if lines else ""
        if self.include_episodes and visible_episodes and visible_edges:
            edge_text = "\n".join(self._format_edge(edge) for edge in visible_edges)
            episode_text = "\n".join(
                f"{getattr(episode, 'source_description', '')}: "
                f"{getattr(episode, 'content', '')}"
                for episode in visible_episodes
            )
            text = f"[Edges]\n{edge_text}\n\n[Episodes]\n{episode_text}"
        elif self.include_episodes and visible_episodes:
            text = "[Episodes]\n" + "\n".join(
                f"{getattr(episode, 'source_description', '')}: "
                f"{getattr(episode, 'content', '')}"
                for episode in visible_episodes
            )

        returned_ids = {
            "edge": [self._item_id(item, f"edge:{index}") for index, item in enumerate(edges)],
            "node": [
                self._item_id(item, f"node:{index}")
                for index, item in enumerate(getattr(results, "nodes", None) or [])
            ],
            "episode": [
                self._item_id(item, f"episode:{index}")
                for index, item in enumerate(getattr(results, "episodes", None) or [])
            ],
            "community": [
                self._item_id(item, f"community:{index}")
                for index, item in enumerate(getattr(results, "communities", None) or [])
            ],
        }
        return RenderedZepContext(
            text=text,
            trace_extra={
                "reader_context_mode": self.mode,
                "reader_fact_edge_limit": self.edge_limit,
                "reader_episode_limit": self.episode_limit,
                "reader_visible_ids": {
                    "edge": returned_ids["edge"][: self.edge_limit],
                    **(
                        {
                            "episode": (
                                returned_ids["episode"]
                                if self.episode_limit is None
                                else returned_ids["episode"][: self.episode_limit]
                            )
                        }
                        if self.include_episodes
                        else {}
                    ),
                },
                "reader_excluded_ids": {
                    "edge": returned_ids["edge"][self.edge_limit :],
                    "node": returned_ids["node"],
                    "episode": (
                        []
                        if self.include_episodes and self.episode_limit is None
                        else (
                            returned_ids["episode"][self.episode_limit :]
                            if self.include_episodes
                            else returned_ids["episode"]
                        )
                    ),
                    "community": returned_ids["community"],
                },
                "reader_context_characters": len(text),
            },
        )


class ZepFactOnlyContextRenderer(_ZepContextRenderer):
    """Render only retrieved temporal facts."""

    mode = "facts_only"

    def __init__(self, *, edge_limit: int = 5) -> None:
        super().__init__(edge_limit=edge_limit, include_episodes=False)


class ZepNoEntitySummaryContextRenderer(_ZepContextRenderer):
    """Render facts and source episodes, excluding entity summaries."""

    mode = "no_entity_summary"

    def __init__(self, *, edge_limit: int = 5, episode_limit: int | None = None) -> None:
        super().__init__(
            edge_limit=edge_limit,
            episode_limit=episode_limit,
            include_episodes=True,
        )


async def async_run_fact_only(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run I04 through the shared baseline ingest/search implementation."""
    from ._run_zep_async import async_run

    supplied_renderer = kwargs.pop("context_renderer", None)
    if supplied_renderer is not None:
        raise ValueError(
            "async_run_fact_only owns the I04 FactOnly renderer; do not pass "
            "a second context_renderer"
        )
    method_config = dict(kwargs.pop("method_config", args[1] if len(args) > 1 else {}))
    method_config["method_name"] = "zep_fact_only"
    renderer = ZepFactOnlyContextRenderer(
        edge_limit=int(method_config.get("reader_fact_edge_limit", 5))
    )
    if len(args) > 1:
        args = (args[0], method_config, *args[2:])
    else:
        kwargs["method_config"] = method_config
    return await async_run(*args, context_renderer=renderer, **kwargs)


async def async_run_no_entity_summary(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run the edge-plus-episode I04 reader through the shared runner."""
    from ._run_zep_async import async_run

    supplied_renderer = kwargs.pop("context_renderer", None)
    if supplied_renderer is not None:
        raise ValueError(
            "async_run_no_entity_summary owns the I04 renderer; do not pass "
            "a second context_renderer"
        )
    method_config = dict(kwargs.pop("method_config", args[1] if len(args) > 1 else {}))
    method_config["method_name"] = "zep_no_entity_summary"
    renderer = ZepNoEntitySummaryContextRenderer(
        edge_limit=int(method_config.get("reader_fact_edge_limit", 5)),
        episode_limit=(
            None
            if method_config.get("reader_episode_limit") is None
            else int(method_config["reader_episode_limit"])
        ),
    )
    if len(args) > 1:
        args = (args[0], method_config, *args[2:])
    else:
        kwargs["method_config"] = method_config
    return await async_run(*args, context_renderer=renderer, **kwargs)


async def async_run_document_qa_fact_only(
    samples: Any,
    method_config: dict[str, Any],
    output_dir: Any,
    run_id: str,
) -> dict[str, Any]:
    """Run I04 on the isolated Zep Document-QA pipeline."""
    from .zep_document_qa import async_run_document_qa

    config = dict(method_config)
    config["method_name"] = "zep_docqa_fact_only"
    renderer = ZepFactOnlyContextRenderer(
        edge_limit=int(config.get("context_edges_limit", 2))
    )
    return await async_run_document_qa(
        samples,
        config,
        output_dir,
        run_id,
        context_renderer=renderer,
    )


async def async_run_document_qa_no_entity_summary(
    samples: Any,
    method_config: dict[str, Any],
    output_dir: Any,
    run_id: str,
) -> dict[str, Any]:
    """Run I04 Document-QA with edges and episodes but no entity summaries."""
    from .zep_document_qa import async_run_document_qa

    config = dict(method_config)
    config["method_name"] = "zep_docqa_no_entity_summary"
    renderer = ZepNoEntitySummaryContextRenderer(
        edge_limit=int(config.get("context_edges_limit", 2)),
        episode_limit=(
            None
            if config.get("context_episodes_limit") is None
            else int(config["context_episodes_limit"])
        ),
    )
    return await async_run_document_qa(
        samples,
        config,
        output_dir,
        run_id,
        context_renderer=renderer,
    )
