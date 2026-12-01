#!/usr/bin/env python3
"""Run Table 2 inputs, pausing when a method has widespread judge errors."""
import json
from pathlib import Path

from run_llm_judge_suite import _load_manifest, _run_method

ROOT = Path("results/llm_judge/gpt6_sol_full_table2")
OUTPUTS = {
    "7b": Path("results/llm_judge/gpt6_sol_mab_lme_pilot"),
    "27b": ROOT / "27b",
}


def main():
    for model_size, output in OUTPUTS.items():
        for block in _load_manifest(ROOT / f"manifest_{model_size}.json"):
            for method in block["methods"]:
                print(f"{model_size} {block['benchmark']} {method['name']}", flush=True)
                result = _run_method(
                    block, method, output_dir=output,
                    base_url="https://sudocode.us/v1", model="gpt-6-sol",
                    workers=20, timeout=180, retries=2, max_tokens=512,
                    limit=None, include_errors=False, cli_mab_source=None,
                    cli_judge_protocol="unified_llm_score", resume=True,
                )
                print(json.dumps({k: result[k] for k in (
                    "method", "benchmark", "n_scored", "n_errors", "n_reused"
                )}, ensure_ascii=False), flush=True)
                # Isolated failures remain in the output for a later --resume.
                # Stop on widespread failures rather than spending the whole run
                # against an unavailable service. The denominator includes both
                # newly requested and reused rows, excluding zero-score skips.
                attempted = result["n_llm_judged"] + result["n_reused"]
                if result["n_errors"] >= 20 and result["n_errors"] / max(1, attempted) >= 0.10:
                    raise SystemExit("Widespread judge errors detected; stopping for inspection.")


if __name__ == "__main__":
    main()
