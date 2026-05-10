#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_single.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 0 0 phase1_maze_large

CONFIG=${1:-configs/cts_d4rl_maze.yaml}
ENV_NAME=${2:-maze2d-medium-v1}
SEED=${3:-0}
GPU=${4:-0}
RUN_NAME=${5:-single}
STAGES=${STAGES:-all}

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${GPU}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

python -m cts.run \
  --config "${CONFIG}" \
  --env "${ENV_NAME}" \
  --seed "${SEED}" \
  --device cuda:0 \
  --run_name "${RUN_NAME}" \
  --stages "${STAGES}"
