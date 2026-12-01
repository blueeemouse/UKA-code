"""Build a FRAMES Wikipedia article cache from local QA parquet evidence."""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

import pyarrow.parquet as pq


DEFAULT_FRAMES_ROOT = Path("/raid5/zhiyangli/benchmark/frames-benchmark")
DEFAULT_HOTPOT_ROOT = Path("/raid5/zhiyangli/benchmark/HotpotQA/fullwiki")
DEFAULT_TRIVIA_ROOT = Path("/raid5/zhiyangli/benchmark/trivia_qa/rc.wikipedia")


def _parse_links(row: dict[str, str]) -> list[str]:
    raw = (row.get("wiki_links") or "").strip()
    if raw:
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(link) for link in parsed if str(link).strip()]
        except (SyntaxError, ValueError):
            pass
    return [value.strip() for key, value in row.items() if key.startswith("wikipedia_link") and value.strip()]


def _title_from_url(url: str) -> str:
    parsed = urlparse(url)
    title = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return unquote(title).split("#", 1)[0].replace("_", " ")


def _load_needed_titles(frames_root: Path, split: str) -> dict[str, str]:
    titles: dict[str, str] = {}
    with (frames_root / f"{split}.tsv").open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        for row in reader:
            for url in _parse_links(row):
                titles.setdefault(_title_from_url(url), url)
    return titles


def _put_article(articles: dict[str, dict[str, str]], needed: set[str], title: str, text: str, source: str) -> None:
    title = str(title or "").strip()
    text = str(text or "").strip()
    if not title or not text or title not in needed or title in articles:
        return
    articles[title] = {
        "original_title": title,
        "title": title,
        "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
        "text": text,
        "source": source,
    }


def _load_hotpot(articles: dict[str, dict[str, str]], needed: set[str], hotpot_root: Path) -> None:
    for parquet in sorted(glob.glob(str(hotpot_root / "*.parquet"))):
        table = pq.read_table(parquet, columns=["context"])
        for ctx in table.column("context").to_pylist():
            if not ctx:
                continue
            titles = ctx.get("title") or []
            sentences = ctx.get("sentences") or []
            for title, sent_list in zip(titles, sentences):
                _put_article(articles, needed, title, " ".join(sent_list or []), f"hotpotqa:{Path(parquet).name}")


def _load_trivia(articles: dict[str, dict[str, str]], needed: set[str], trivia_root: Path) -> None:
    for parquet in sorted(glob.glob(str(trivia_root / "*.parquet"))):
        table = pq.read_table(parquet, columns=["entity_pages", "search_results"])
        for entity_pages, search_results in zip(
            table.column("entity_pages").to_pylist(),
            table.column("search_results").to_pylist(),
        ):
            if entity_pages:
                for title, text in zip(entity_pages.get("title") or [], entity_pages.get("wiki_context") or []):
                    _put_article(articles, needed, title, text, f"triviaqa_entity:{Path(parquet).name}")
            if search_results:
                for title, text in zip(search_results.get("title") or [], search_results.get("search_context") or []):
                    _put_article(articles, needed, title, text, f"triviaqa_search:{Path(parquet).name}")


def _coverage(frames_root: Path, split: str, articles: dict[str, dict[str, str]]) -> dict[str, int]:
    total = kept = missing_link_refs = 0
    with (frames_root / f"{split}.tsv").open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        for row in reader:
            links = _parse_links(row)
            titles = [_title_from_url(url) for url in links]
            total += 1
            missing = [title for title in titles if title not in articles]
            if missing:
                missing_link_refs += len(missing)
            else:
                kept += 1
    return {
        "total_samples": total,
        "covered_samples": kept,
        "skipped_samples": total - kept,
        "missing_link_refs": missing_link_refs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", default=str(DEFAULT_FRAMES_ROOT))
    parser.add_argument("--split", default="test")
    parser.add_argument("--hotpot-root", default=str(DEFAULT_HOTPOT_ROOT))
    parser.add_argument("--trivia-root", default=str(DEFAULT_TRIVIA_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_FRAMES_ROOT / "wiki_articles.local_qa_parquet.jsonl"))
    args = parser.parse_args()

    frames_root = Path(args.frames_root)
    title_to_url = _load_needed_titles(frames_root, args.split)
    articles: dict[str, dict[str, str]] = {}
    needed = set(title_to_url)
    _load_hotpot(articles, needed, Path(args.hotpot_root))
    _load_trivia(articles, needed, Path(args.trivia_root))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fout:
        for title in sorted(articles):
            fout.write(json.dumps(articles[title], ensure_ascii=False) + "\n")

    stats = _coverage(frames_root, args.split, articles)
    stats.update(
        {
            "needed_titles": len(title_to_url),
            "cached_titles": len(articles),
            "title_coverage": len(articles) / len(title_to_url) if title_to_url else 0.0,
            "output": str(output),
        }
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
