"""Run score-distribution-aware MemoryBank pruning on LongMemEval."""

from __future__ import annotations

import run_memorybank_longmemeval as baseline_runner

from ragbench.methods.memory.memorybank_score_pruning import (
    MemoryBankScorePruningConfig,
    MemoryBankScorePruningMemoryMethod,
)


baseline_runner.MemoryBankMemoryMethod = MemoryBankScorePruningMemoryMethod
baseline_runner.MemoryBankConfig = MemoryBankScorePruningConfig


if __name__ == "__main__":
    raise SystemExit(baseline_runner.main())
