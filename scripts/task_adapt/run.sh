#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D=runs/synthetic/episode_parallel_20261209_221727
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec ../conda_envs/pfn-ts/bin/python -m torch.distributed.run --nproc-per-node=2 --master-port=29652 scripts/train_episode_parallel.py \
  --config configs/conditional_events/episode_parallel_joint.yaml --run "$D/b" \
  --validation-manifest "$D/validation_episodes.json" --resume "$D/b/last.pt" >>"$D/b.log" 2>&1
