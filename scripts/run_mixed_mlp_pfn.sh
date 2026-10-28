#!/usr/bin/env bash
# All stages run sequentially. Re-running a stage resumes training or skips completed evaluations.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

PHASE="${1:-all}"
EXPERIMENT_ROOT="${2:-runs/synthetic/mixed_mlp_to_pfn_s0}"
LAB_PYTHON="${LAB_PYTHON:-/home/irteam/data-vol1/conda_envs/pfn-ts/bin/python}"
DEVICE="${DEVICE:-cuda:0}"
GPU_MAX_GIB="${GPU_MAX_GIB:-14}"
MLP_UPDATES="${MLP_UPDATES:-20000}"
PFN_UPDATES="${PFN_UPDATES:-200}"
MLP_RUN="$EXPERIMENT_ROOT/mlp_mixed"
PFN_RUN="$EXPERIMENT_ROOT/pfn_c40"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

execute() {
  "$LAB_PYTHON" -u scripts/with_gpu_budget.py --device "$DEVICE" \
    --max-gib "$GPU_MAX_GIB" --reserve-gib 8 -- \
    scripts/synthetic_experiments.py "$@" --device "$DEVICE"
}

finished() {
  "$LAB_PYTHON" - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]) / 'training_summary.json'
if not path.exists():
    raise SystemExit(1)
saved = json.loads(path.read_text())
raise SystemExit(0 if saved['global_update'] >= int(sys.argv[2]) else 1)
PY
}

train_mlp() {
  if finished "$MLP_RUN" "$MLP_UPDATES"; then
    echo "MLP training already complete: $MLP_RUN"
  elif [[ -f "$MLP_RUN/last.pt" ]]; then
    execute train --config configs/experiment/synthetic_mixed_mlp.yaml \
      --run "$MLP_RUN" --resume "$MLP_RUN/last.pt" --max-updates "$MLP_UPDATES"
  else
    execute train --config configs/experiment/synthetic_mixed_mlp.yaml \
      --run "$MLP_RUN" --max-updates "$MLP_UPDATES"
  fi
}

initialize_pfn() {
  if [[ -f "$PFN_RUN/initial.pt" && -f "$PFN_RUN/last.pt" ]]; then
    echo "PFN initialization already exists: $PFN_RUN"
  else
    execute initialize --config configs/experiment/synthetic_mlp_to_pfn40.yaml \
      --init-from "$MLP_RUN/best.pt" --load-parts features --run "$PFN_RUN" \
      --set "training.max_updates=$PFN_UPDATES"
  fi
}

evaluate_pfn() {
  local label="$1" checkpoint="$2" dataset out
  for dataset in ETTh1 ETTh2; do
    out="$PFN_RUN/eval_${label}_${dataset}"
    if [[ -f "$out/$dataset/B2_test/metrics.json" ]]; then
      echo "Evaluation already complete: $out"
    else
      execute evaluate --checkpoint "$checkpoint" --datasets "$dataset" \
        --data-root assets/data --split test --allow-test --stride 1 --batch-size 1 \
        --variants B2 --out "$out"
    fi
  done
}

adapt_front() {
  if finished "$PFN_RUN" "$PFN_UPDATES"; then
    echo "Frontend adaptation already complete: $PFN_RUN"
  else
    execute train --run "$PFN_RUN" --resume "$PFN_RUN/last.pt" \
      --max-updates "$PFN_UPDATES"
  fi
}

case "$PHASE" in
  all)
    train_mlp
    initialize_pfn
    evaluate_pfn before "$PFN_RUN/initial.pt"
    adapt_front
    # Fixed update budget comparison; best.pt is also retained for synthetic validation selection.
    evaluate_pfn after "$PFN_RUN/last.pt"
    ;;
  mlp) train_mlp ;;
  initialize) initialize_pfn ;;
  eval-before) evaluate_pfn before "$PFN_RUN/initial.pt" ;;
  adapt) adapt_front ;;
  eval-after) evaluate_pfn after "$PFN_RUN/last.pt" ;;
  *) echo "Usage: $0 {all|mlp|initialize|eval-before|adapt|eval-after} [experiment_root]" >&2; exit 2 ;;
esac
