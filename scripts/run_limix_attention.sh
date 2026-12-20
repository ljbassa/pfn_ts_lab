#!/usr/bin/env bash
# Run one of the two paired experiments. The parent directory holds both logs.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?provide a paired output directory}
policy=${2:?provide attention or sample_attention}
mode=${3:-train}
case "$policy" in
    attention)        gpus=0,1; port=29861 ;;
    sample_attention) gpus=2,3; port=29862 ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$gpus" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
extra=()
case "$mode" in
    smoke)
        name=smoke_$policy
        panel=smoke_validation
        extra+=(--set episode_parallel.smoke=true --set episode_parallel.unfreeze_after=1
                --set episode_parallel.lr_schedules.backbone.start_update=1
                --set episode_parallel.lr_schedules.backbone.peak_update=1001
                --set training.max_updates=3 --set training.val_every=3
                --set training.save_last_every=1 --set training.log_every=1 --set validation.num_episodes=2)
        ;;
    train) name=$policy; panel=validation_episodes ;;
    *) exit 2 ;;
esac
run="$root/$name"
source_root=.
if [[ -f "$run/last.pt" ]]; then
    # The shared checkout can change after launch. Resume with the exact
    # sampler and trainer versions pinned by this experiment's checkpoints.
    if [[ -f "$root/launch-src/scripts/train_episode_parallel.py" ]]; then
        source_root="$root/launch-src"
    fi
    extra+=(--resume "$run/last.pt")
fi
exec ../conda_envs/pfn-ts/bin/python -m torch.distributed.run --nproc-per-node=2 --master-port="$port" \
    "$source_root/scripts/train_episode_parallel.py" --run "$run" --validation-manifest "$root/$panel.json" \
    --config "$source_root/configs/conditional_events/episode_parallel_$policy.yaml" \
    --set "episode_parallel.benchmark_input=$root/input" "${extra[@]}" >>"$root/$name.log" 2>&1
