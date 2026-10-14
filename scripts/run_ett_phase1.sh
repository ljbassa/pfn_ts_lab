#!/usr/bin/env bash
set -euo pipefail
# Does NOT evaluate test: run explicit evaluate commands after choices are frozen.
SEED="${1:-0}"
DEVICE="${2:-cuda:0}"
ROOT="${3:-runs/ett_extension}"
python scripts/ett_experiments.py prepare --datasets ETTh1 ETTh2
for DS in ETTh1 ETTh2; do
  python scripts/ett_experiments.py train --sources "$DS" --seed "$SEED" --device "$DEVICE" \
    --run "$ROOT/${DS}_only_seed${SEED}"
done
python scripts/ett_experiments.py train --sources ETTh1 ETTh2 --select-on ETTh2 \
  --seed "$SEED" --device "$DEVICE" --run "$ROOT/h1h2_select_h2_seed${SEED}"
