#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-0}"
DEVICE="${2:-cuda:0}"
pfn-ts train --config configs/experiment/etth1_basic.yaml \
  --set "run.seed=${SEED}" --set "run.device=${DEVICE}" \
  --set "run.output_dir=runs/etth1_B2_seed${SEED}"
# Deliberately no test evaluation in this script.
