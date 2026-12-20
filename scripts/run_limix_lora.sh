#!/usr/bin/env bash
# Start or resume with two ranks. Pass 0 to share one GPU, or 0,1 for NCCL.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?provide a run root with input/tasks.json and input/train.npy}
devices=${2:-0,1}
mode=${3:-train}
arm=${4:-lora}
case "$arm" in
    lora) port=29863 ;;
    sample_lora) port=29864 ;;
    *) echo 'Expected lora or sample_lora' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$devices" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
extra=()
if [[ "$devices" != *,* ]]; then extra+=(--share-gpu); fi
case "$mode" in
    smoke)
        name=smoke_$arm
        panel=smoke_validation
        extra+=(--set episode_parallel.smoke=true --set episode_parallel.unfreeze_after=1
                --set episode_parallel.lr_schedules.backbone.start_update=1
                --set episode_parallel.lr_schedules.backbone.peak_update=1001
                --set training.max_updates=3 --set training.val_every=3
                --set training.save_last_every=1 --set training.log_every=1 --set validation.num_episodes=2)
        ;;
    train) name=$arm; panel=validation_episodes ;;
    *) exit 2 ;;
esac
run="$root/$name"
source_root=.
if [[ -f "$root/launch-src/scripts/train_episode_parallel.py" ]]; then
    source_root="$root/launch-src"
fi
if [[ -f "$run/last.pt" ]]; then extra+=(--resume "$run/last.pt"); fi
exec ../conda_envs/pfn-ts/bin/python -m torch.distributed.run --nproc-per-node=2 --master-port="${MASTER_PORT:-$port}" \
    "$source_root/scripts/train_episode_parallel.py" --run "$run" --validation-manifest "$root/$panel.json" \
    --config "$source_root/configs/conditional_events/episode_parallel_${arm}.yaml" \
    --set "episode_parallel.benchmark_input=$root/input" "${extra[@]}" >>"$root/$name.log" 2>&1
