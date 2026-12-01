#!/usr/bin/env python3
"""Build a suite manifest from the existing LoCoMo/MAB simplified exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_EXPORT_DIR = Path("results/llm_judge_inputs_existing_simplified_20260929")
DEFAULT_OUTPUT = Path(
    "results/llm_judge/post_graphrag_unified_qwen25_32b_20260929/"
    "simplified_manifest.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    blocks = []
    for benchmark in ("locomo", "mab_lme"):
        manifest = json.loads(
            (args.export_dir / f"manifest.{benchmark}.json").read_text()
        )
        methods = []
        for item in manifest["methods"]:
            if not item.get("valid_for_unified_judge"):
                continue
            methods.append(
                {
                    "name": item["method"],
                    "predictions": str(Path(item["output"]).resolve()),
                    "source_ref": item.get("source_report", item.get("report")),
                    "judge_protocol": "unified_llm_score",
                }
            )
        blocks.append(
            {
                "benchmark": benchmark,
                "judge_protocol": "unified_llm_score",
                "methods": methods,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"benchmarks": blocks}, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"output": str(args.output), "benchmarks": blocks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
