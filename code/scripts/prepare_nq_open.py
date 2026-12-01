"""Convert raw Natural Questions JSONL rows to the NQ-Open question format.

The official NQ-Open conversion keeps questions with at least one short
answer of at most five tokens and writes rows containing ``question`` and
``answer``. This small streaming-friendly variant also accepts the local
uncompressed ``nq-dev-all.jsonl`` file used by the historical NQ-HTML setup.

Example:
    python scripts/prepare_nq_open.py \
        --input /raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl \
        --output /raid5/zhiyangli/benchmark/NaturalQuestions/NQ-open.dev.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.natural_questions import _extract_tokens  # noqa: E402


def _convert_row(row: dict, max_tokens: int) -> dict | None:
    answers: set[str] = set()
    tokens = row.get("document_tokens", [])
    html = row.get("document_html", "")
    for annotation in row.get("annotations", []):
        for short_answer in annotation.get("short_answers", []):
            token_count = int(short_answer.get("end_token", 0)) - int(
                short_answer.get("start_token", 0)
            )
            if token_count > max_tokens:
                continue
            answer = _extract_tokens(
                tokens,
                int(short_answer.get("start_byte", 0)),
                int(short_answer.get("end_byte", len(html))),
            ).strip()
            if answer:
                answers.add(answer)
    if not answers:
        return None
    return {"question": str(row.get("question_text", "")).strip(), "answer": sorted(answers)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle converted rows, matching the original ORQA conversion utility.",
    )
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")

    converted: list[dict] = []
    opener = gzip.open if args.input.name.endswith(".gz") else open
    with opener(args.input, "rt", encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                converted_row = _convert_row(json.loads(line), args.max_tokens)
                if converted_row is not None:
                    converted.append(converted_row)

    if args.shuffle:
        random.Random(args.seed).shuffle(converted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for row in converted:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(converted)} NQ-Open rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
