#!/usr/bin/env bash
set -euo pipefail
: "${PARENT:?Set PARENT to the existing ETTh1+ETTh2 best.pt}"
DEVICE="${DEVICE:-cuda:0}"
BANK="${BANK:-assets/synthetic/lmc_pilot_seed3101}"
SEED="${SEED:-0}"
UPDATES="${UPDATES:-4096}"
# One common warm-start, optimizer reset, loss, source selection and update budget.
for MODE in real mixed; do
  python scripts/synthetic_continuation.py train \
    --init-from "$PARENT" --mode "$MODE" \
    --sources ETTh1 ETTh2 --select-on ETTh1 ETTh2 \
    --bank "$BANK" --synthetic-fraction 0.5 \
    --updates "$UPDATES" --seed "$SEED" --device "$DEVICE" \
    --run "runs/synthetic_extension/${MODE}_u${UPDATES}_seed${SEED}"
done
# No test evaluation here. Explicitly evaluate after validation-based choices.
