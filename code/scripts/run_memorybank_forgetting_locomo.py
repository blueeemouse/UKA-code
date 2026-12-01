"""Run the isolated MemoryBank-forgetting variant on LOCOMO.

This wrapper leaves the baseline runner and MemoryBank implementation untouched.
"""

from __future__ import annotations

import run_memorybank_locomo as baseline_runner

from ragbench.methods.memory.memorybank_forgetting import (
    MemoryBankForgettingConfig,
    MemoryBankForgettingMemoryMethod,
)


baseline_runner.MemoryBankMemoryMethod = MemoryBankForgettingMemoryMethod
baseline_runner.MemoryBankConfig = MemoryBankForgettingConfig


if __name__ == "__main__":
    raise SystemExit(baseline_runner.main())
