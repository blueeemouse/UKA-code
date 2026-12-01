"""Run MAGMA on MemoryAgentBench LongMemEval-S.

Example:
    .venv-amem/bin/python scripts/run_magma_mab_lme.py \
        --config configs/experiments/magma_mab_lme.yaml
"""

from run_amem_longmemeval import main


if __name__ == "__main__":
    raise SystemExit(main())
