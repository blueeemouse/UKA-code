"""Run MAGMA on LoCoMo using the shared conversation-memory runner.

Example:
    .venv/bin/python scripts/run_magma_locomo.py \
        --config configs/experiments/magma_locomo.yaml
"""

from run_amem_locomo import main


if __name__ == "__main__":
    raise SystemExit(main())
