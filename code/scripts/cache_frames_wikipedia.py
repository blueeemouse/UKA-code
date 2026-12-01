"""Fetch Wikipedia plaintext articles referenced by FRAMES URLs."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/frames-benchmark")
API_URL = "https://en.wikipedia.org/w/api.php"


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
    parsed = urllib.parse.urlparse(url)
    title = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return urllib.parse.unquote(title).split("#", 1)[0].replace("_", " ")


def _load_frame_titles(path: Path) -> dict[str, str]:
    titles: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        for row in reader:
            for url in _parse_links(row):
                title = _title_from_url(url)
                titles.setdefault(title, url)
    return titles


def _read_existing(path: Path) -> set[str]:
    if not path.exists():
        return set()
    titles: set[str] = set()
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            title = str(record.get("original_title") or record.get("title") or "").strip()
            if title:
                titles.add(title)
    return titles


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _fetch_batch(titles: list[str], timeout: int) -> dict[str, Any]:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "prop": "extracts|info",
        "explaintext": "1",
        "exsectionformat": "plain",
        "inprop": "url",
        "titles": "|".join(titles),
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "LLM-KnowledgeArena/frames-cache"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _redirect_map(data: dict[str, Any]) -> dict[str, str]:
    redirects = data.get("query", {}).get("redirects", []) or []
    return {str(item.get("from")): str(item.get("to")) for item in redirects if item.get("from") and item.get("to")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output) if args.output else root / "wiki_articles.jsonl"
    title_to_url = _load_frame_titles(root / f"{args.split}.tsv")
    resume = not args.no_resume
    done = _read_existing(output) if resume else set()
    pending = [title for title in sorted(title_to_url) if title not in done]

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"titles={len(title_to_url)} done={len(done)} pending={len(pending)} output={output}")
    fetched = 0
    missing = 0
    mode = "a" if resume else "w"
    with output.open(mode, encoding="utf-8") as fout:
        for batch in _chunks(pending, args.batch_size):
            data = _fetch_batch(batch, timeout=args.timeout)
            redirects = _redirect_map(data)
            pages = data.get("query", {}).get("pages", []) or []
            by_title = {str(page.get("title")): page for page in pages}
            for original_title in batch:
                resolved_title = redirects.get(original_title, original_title)
                page = by_title.get(resolved_title) or by_title.get(original_title)
                if not page or page.get("missing"):
                    missing += 1
                    continue
                text = str(page.get("extract") or "").strip()
                if not text:
                    missing += 1
                    continue
                record = {
                    "original_title": original_title,
                    "title": str(page.get("title") or resolved_title),
                    "pageid": page.get("pageid"),
                    "url": str(page.get("fullurl") or title_to_url[original_title]),
                    "source_url": title_to_url[original_title],
                    "text": text,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fetched += 1
            fout.flush()
            print(f"fetched={fetched} missing={missing} remaining={max(0, len(pending) - fetched - missing)}")
            if args.sleep:
                time.sleep(args.sleep)
    print(f"complete fetched={fetched} missing={missing} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
