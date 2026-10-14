#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${1:-0}"; SPLIT="${2:-val}"; DEVICE="${3:-cuda:0}"
if [[ "$SPLIT" != val && "$SPLIT" != test ]]; then echo 'split must be val or test'; exit 2; fi
TEST_FLAG=()
if [[ "$SPLIT" == test ]]; then
  if [[ "${4:-}" != --allow-test ]]; then echo 'Final test requires explicit fourth argument --allow-test'; exit 2; fi
  TEST_FLAG=(--allow-test)
fi
pfn-ts baseline --config configs/experiment/etth1_basic.yaml \
  --set "run.seed=${SEED}" --set "run.device=${DEVICE}" \
  --split "$SPLIT" "${TEST_FLAG[@]}" --out "runs/comparison/seed${SEED}/B0_${SPLIT}"
pfn-ts evaluate --checkpoint "runs/etth1_B2_seed${SEED}/initial.pt" \
  --split "$SPLIT" "${TEST_FLAG[@]}" --device "$DEVICE" --out "runs/comparison/seed${SEED}/B1_${SPLIT}"
pfn-ts evaluate --checkpoint "runs/etth1_B2_seed${SEED}/best.pt" \
  --split "$SPLIT" "${TEST_FLAG[@]}" --device "$DEVICE" --out "runs/comparison/seed${SEED}/B2_${SPLIT}"
pfn-ts summarize --root runs/comparison --out runs/comparison/summary.csv
