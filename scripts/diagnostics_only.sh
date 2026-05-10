#!/usr/bin/env bash
set -euo pipefail

# Run only offline shortcut diagnostics from existing checkpoints.
# Usage:
#   bash scripts/diagnostics_only.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 0 0 path/to/distance_latest.pt

CONFIG=${1:-configs/cts_d4rl_maze.yaml}
ENV_NAME=${2:-maze2d-medium-v1}
SEED=${3:-0}
GPU=${4:-0}
DIST_CKPT=${5:?distance checkpoint required}
RUN_NAME=${6:-diag_only}

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${GPU}
python -m cts.run \
  --config "${CONFIG}" \
  --env "${ENV_NAME}" \
  --seed "${SEED}" \
  --device cuda:0 \
  --run_name "${RUN_NAME}" \
  --stages diagnostics \
  --distance_ckpt "${DIST_CKPT}"
