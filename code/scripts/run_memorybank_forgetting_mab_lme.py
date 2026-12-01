"""Run the isolated bounded-permanent MemoryBank variant on MAB-LME."""

from __future__ import annotations

import run_memorybank_longmemeval as baseline_runner

from ragbench.data.loaders.memoryagentbench_longmemeval_s import (
    load_memoryagentbench_longmemeval_s,
)
from ragbench.methods.memory.memorybank_forgetting import (
    MemoryBankForgettingConfig,
    MemoryBankForgettingMemoryMethod,
)


# The historical runner imports the LongMemEval JSON loader directly. MAB-LME
# is JSONL with one context sample and multiple QA items, so swap only the
# loader and method in this isolated entry point; baseline code remains intact.
baseline_runner.load_longmemeval = load_memoryagentbench_longmemeval_s
baseline_runner.MemoryBankMemoryMethod = MemoryBankForgettingMemoryMethod
baseline_runner.MemoryBankConfig = MemoryBankForgettingConfig


if __name__ == "__main__":
    raise SystemExit(baseline_runner.main())
