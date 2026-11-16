#!/usr/bin/env bash
# Four independent supervised transfers; one sequential worker per physical GPU.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_dir"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"
ett_python="${ETT_PYTHON:-python}"
init_from=""
run_root="runs/ett_finetune/current14_$(TZ=Asia/Seoul date +%Y%m%d_%H%M%S)"
gpu_etth1=4
gpu_etth2=5
cpu_etth1=4,5
cpu_etth2=6,7
updates=5000
lr=0.00001
val_every=250
val_origins=256
patience=8
evaluate=0
dry_run=0

usage() {
    cat <<'HELP'
Usage: bash scripts/run_ett_finetune.sh --init-from SOURCE.pt [options]

ETTh1: GPU4, first L96/H96 then L512/H96. ETTh2: GPU5, same order.
Every case starts independently from the same immutable source snapshot.
Only the 14D temporal frontend trains; LimiX remains frozen.

  --init-from PATH       Synthetic-only checkpoint (required)
  --run-root PATH        New output directory (default: timestamp under runs/ett_finetune)
  --gpu-etth1 INDEX      Physical GPU for ETTh1 (default: 4)
  --gpu-etth2 INDEX      Physical GPU for ETTh2 (default: 5)
  --cpu-etth1 LIST       CPU affinity for ETTh1 (default: 4,5)
  --cpu-etth2 LIST       CPU affinity for ETTh2 (default: 6,7)
  --updates N           Maximum optimizer updates per case (default: 5000)
  --lr VALUE            Constant frontend LR (default: 0.00001)
  --val-every N         Validate every N updates (default: 250)
  --val-origins N       Fixed spread-out validation origins; 0=all (default: 256)
  --patience N          Stop after N validations without improvement; 0=off (default: 8)
  --evaluate            After each training, score initial and val-selected best on full test
  --dry-run             Check source/config and print commands; do not create runs or use GPUs
HELP
}

while (($#)); do
    case "$1" in
        --init-from) init_from="${2:?Missing checkpoint}"; shift 2 ;;
        --run-root) run_root="${2:?Missing output directory}"; shift 2 ;;
        --gpu-etth1) gpu_etth1="${2:?Missing GPU}"; shift 2 ;;
        --gpu-etth2) gpu_etth2="${2:?Missing GPU}"; shift 2 ;;
        --cpu-etth1) cpu_etth1="${2:?Missing CPU list}"; shift 2 ;;
        --cpu-etth2) cpu_etth2="${2:?Missing CPU list}"; shift 2 ;;
        --updates) updates="${2:?Missing updates}"; shift 2 ;;
        --lr) lr="${2:?Missing LR}"; shift 2 ;;
        --val-every) val_every="${2:?Missing interval}"; shift 2 ;;
        --val-origins) val_origins="${2:?Missing validation count}"; shift 2 ;;
        --patience) patience="${2:?Missing patience}"; shift 2 ;;
        --evaluate) evaluate=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$init_from" && -f "$init_from" ]] || { printf 'Provide an existing --init-from checkpoint.\n' >&2; exit 2; }
[[ "$gpu_etth1" != "$gpu_etth2" ]] || { printf 'Use different GPUs for the two workers.\n' >&2; exit 2; }
[[ ! -e "$run_root" ]] || { printf 'Output already exists: %s\n' "$run_root" >&2; exit 2; }
init_from="$(realpath -- "$init_from")"
[[ "$run_root" = /* ]] || run_root="$repo_dir/$run_root"
source_copy="$run_root/inputs/source.pt"

# Validate on CPU, including the exact frontend schema. Copy and hash the same
# open file, so an atomic best.pt update cannot change the four initializations.
CUDA_VISIBLE_DEVICES="" taskset -c "$cpu_etth1" "$ett_python" - "$init_from" "$source_copy" "$dry_run" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
import torch
from pfn_ts.config import load_config
from pfn_ts.synthetic import SUITE
source, destination, dry = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
with source.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    stream.seek(0)
    saved = torch.load(stream, map_location='cpu', weights_only=True)
    if saved.get('fresh_suite') != SUITE:
        raise ValueError('Expected the current synthetic checkpoint')
    for record in (saved.get('config', {}), saved.get('provenance', {})):
        if any(record.get(k) for k in ('real_gradient_exposure', 'real_selection_exposure', 'real_monitoring_exposure')):
            raise ValueError('Source must have synthetic-only ancestry')
    if saved['config']['module'] != load_config('configs/experiment/etth1_basic.yaml')['module']:
        raise ValueError('Source frontend differs from the current ETT configuration')
    metadata = dict(source_path=str(source), source_sha256=digest,
                    source_step=saved.get('global_update', saved.get('step')),
                    snapshot=str(destination), independent_ett_runs=4)
    if not dry:
        destination.parent.mkdir(parents=True, exist_ok=False)
        stream.seek(0)
        with destination.open('xb') as target:
            shutil.copyfileobj(stream, target)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Source snapshot checksum mismatch')
        (destination.parent/'source.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2), flush=True)
PY

print_command() {
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$1"
    shift
    printf '%q ' "$@"
    printf '\n'
}

run_worker() {
    local dataset="$1" gpu="$2" cpus="$3" length run
    local -a command
    for length in 96 512; do
        run="$run_root/${dataset}_L${length}_H96"
        command=(taskset -c "$cpus" "$ett_python" -u scripts/ett_experiments.py train
            --init-from "$source_copy" --sources "$dataset" --select-on "$dataset"
            --run "$run" --device cuda:0 --seed 0 --lookback "$length" --horizon 96
            --updates "$updates" --val-every "$val_every" --val-origins "$val_origins" --patience "$patience"
            --set "training.lr=$lr" --set training.batch_size=1 --set training.log_every=25
            --set backbone.task_chunk_size=1 --set backbone.checkpoint_tasks=true
            --set policy.mode=frozen --set policy.feature_mode=trainable)
        print_command "$gpu" "${command[@]}"
        if (( ! dry_run )); then
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "${command[@]}" 2>&1 | tee "$run.log" || return $?
        fi
        if (( evaluate )); then
            command=(taskset -c "$cpus" "$ett_python" -u scripts/ett_experiments.py evaluate
                --checkpoint "$run/best.pt" --datasets "$dataset" --variants B1 B2
                --split test --allow-test --stride 1 --device cuda:0
                --lookback "$length" --horizon 96 --out "$run/test_evaluation")
            print_command "$gpu" "${command[@]}"
            if (( ! dry_run )); then
                CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "${command[@]}" 2>&1 | tee "$run.eval.log" || return $?
            fi
        fi
    done
}

if (( dry_run )); then
    run_worker ETTh1 "$gpu_etth1" "$cpu_etth1"
    run_worker ETTh2 "$gpu_etth2" "$cpu_etth2"
    exit 0
fi
run_worker ETTh1 "$gpu_etth1" "$cpu_etth1" & etth1_pid=$!
run_worker ETTh2 "$gpu_etth2" "$cpu_etth2" & etth2_pid=$!
exit_status=0
wait "$etth1_pid" || exit_status=1
wait "$etth2_pid" || exit_status=1
(( exit_status == 0 )) || { printf 'A worker failed; inspect logs under %s\n' "$run_root" >&2; exit "$exit_status"; }
if (( evaluate )); then
    taskset -c "$cpu_etth1" "$ett_python" scripts/ett_experiments.py summarize --root "$run_root" --out "$run_root/results.csv"
fi
printf 'Completed. Runs and logs: %s\n' "$run_root"
