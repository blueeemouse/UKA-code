"""Run the fixed-top-m MemoryBank control on LongMemEval/MAB-LME."""

from __future__ import annotations

import run_memorybank_longmemeval as baseline_runner

from ragbench.methods.memory.memorybank_fixed_top_m import (
    MemoryBankFixedTopMConfig,
    MemoryBankFixedTopMMethod,
)


baseline_runner.MemoryBankMemoryMethod = MemoryBankFixedTopMMethod
baseline_runner.MemoryBankConfig = MemoryBankFixedTopMConfig


if __name__ == "__main__":
    raise SystemExit(baseline_runner.main())
