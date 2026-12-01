"""Loader for the FRAMES benchmark TSV."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from ...core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/frames-benchmark")
DEFAULT_ARTICLE_CACHE = DEFAULT_ROOT / "wiki_articles.jsonl"


def _wiki_title(url: str) -> str:
    parsed = urlparse(url)
    title = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return unquote(title).replace("_", " ")


def _wiki_cache_key(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    title = path.rsplit("/", 1)[-1]
    return unquote(title).split("#", 1)[0].replace("_", " ")


def _parse_wiki_links(row: dict[str, str]) -> list[str]:
    raw_links = (row.get("wiki_links") or "").strip()
    if raw_links:
        try:
            parsed = ast.literal_eval(raw_links)
            if isinstance(parsed, list):
                return [str(link) for link in parsed if str(link).strip()]
        except (SyntaxError, ValueError):
            pass

    links: list[str] = []
    for key, value in row.items():
        if key.startswith("wikipedia_link") and value.strip():
            links.append(value.strip())
    return links


def _load_article_cache(path: str | Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    cache_path = Path(path)
    if not cache_path.exists():
        return {}

    articles: dict[str, dict[str, str]] = {}
    with cache_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            title = str(record.get("title") or "").strip()
            text = str(record.get("text") or record.get("extract") or "").strip()
            if not title or not text:
                continue
            articles[title] = {
                "title": title,
                "text": text,
                "url": str(record.get("url") or ""),
                "pageid": str(record.get("pageid") or ""),
            }
            original_title = str(record.get("original_title") or "").strip()
            if original_title and original_title not in articles:
                articles[original_title] = articles[title]
    return articles


def load_frames(
    root: str | Path = DEFAULT_ROOT,
    *,
    split: str = "test",
    n_samples: int | None = None,
    article_cache: str | Path | None = DEFAULT_ARTICLE_CACHE,
    skip_missing_articles: bool = False,
) -> list[Sample]:
    """Load FRAMES rows as samples.

    When ``skip_missing_articles`` is true, rows are skipped unless every linked
    Wikipedia title has cached article plaintext.
    """
    path = Path(root) / f"{split}.tsv"
    articles = _load_article_cache(article_cache)
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        for row in reader:
            qid = str(row.get("") or len(samples))
            question = (row.get("Prompt") or "").strip()
            answer = (row.get("Answer") or "").strip()
            reasoning_types = (row.get("reasoning_types") or "").strip()
            links = _parse_wiki_links(row)
            docs: list[Document] = []
            for i, link in enumerate(links):
                title = _wiki_title(link)
                cache_key = _wiki_cache_key(link)
                article = articles.get(cache_key) or articles.get(title)
                if article:
                    doc_title = article["title"]
                    text = article["text"]
                    metadata = {
                        "url": article.get("url") or link,
                        "source_url": link,
                        "pageid": article.get("pageid") or "",
                        "has_article_text": True,
                    }
                else:
                    doc_title = title
                    text = f"Wikipedia title: {title}\nURL: {link}"
                    metadata = {"url": link, "has_article_text": False}
                docs.append(
                    Document(
                        doc_id=f"{qid}:wiki:{i}",
                        title=doc_title,
                        text=text,
                        metadata=metadata,
                    )
                )
            missing_article_docs = sum(1 for doc in docs if not doc.metadata.get("has_article_text"))
            if skip_missing_articles and missing_article_docs:
                continue
            samples.append(
                Sample(
                    qid=qid,
                    question=question,
                    answers=[answer],
                    supporting_doc_ids=[doc.doc_id for doc in docs],
                    context_docs=docs,
                    metadata={
                        "dataset": "frames",
                        "split": split,
                        "type": reasoning_types,
                        "level": reasoning_types,
                        "wiki_links": links,
                        "article_cache": str(article_cache) if article_cache else "",
                        "article_docs": sum(1 for doc in docs if doc.metadata.get("has_article_text")),
                        "missing_article_docs": missing_article_docs,
                    },
                )
            )
            if n_samples is not None and len(samples) >= n_samples:
                break
    return samples
