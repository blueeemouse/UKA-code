#!/usr/bin/env python3
"""Build a qid -> A-MEM n_context_memories map from a saved trace JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    counts: dict[str, int] = {}
    for line_no, line in enumerate(args.trace.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row.get("qid") or "")
        sample_id = str(row.get("sample_id") or "")
        extra = row.get("extra") or {}
        if not qid or not sample_id or "n_context_memories" not in extra:
            raise ValueError(f"trace row {line_no} missing sample_id, qid, or extra.n_context_memories")
        key = f"{sample_id}::{qid}"
        if key in counts:
            raise ValueError(f"duplicate sample_id/qid in trace: {key}")
        count = int(extra["n_context_memories"])
        if count < 1:
            raise ValueError(f"invalid n_context_memories={count} for {key}")
        counts[key] = count
    if not counts:
        raise ValueError("trace contains no question records")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"source_trace": str(args.trace.resolve()), "count_field": "n_context_memories", "counts": counts}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(counts)} question counts to {args.output}")


if __name__ == "__main__":
    main()
