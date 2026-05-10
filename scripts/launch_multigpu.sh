#!/usr/bin/env bash
set -euo pipefail

# One process per GPU. This is usually better than DDP for CTS-v0 because the
# bottleneck is per-run calibration/planning and we need independent seeds.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 "0 1 2 3 4" phase1

CONFIG=${1:-configs/cts_d4rl_maze.yaml}
ENV_NAME=${2:-maze2d-medium-v1}
SEEDS_STR=${3:-"0 1 2 3 4"}
RUN_PREFIX=${4:-cts_v0}
STAGES=${STAGES:-all}
MAX_JOBS_PER_GPU=${MAX_JOBS_PER_GPU:-1}

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
NUM_GPUS=${#GPUS[@]}
if [[ ${NUM_GPUS} -lt 1 ]]; then
  echo "No GPU id found in CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

job_id=0
pids=()
for seed in ${SEEDS_STR}; do
  gpu=${GPUS[$((job_id % NUM_GPUS))]}
  run_name="${RUN_PREFIX}_seed${seed}"
  echo "[launch] env=${ENV_NAME} seed=${seed} physical_gpu=${gpu} run=${run_name}"
  (
    export CUDA_VISIBLE_DEVICES=${gpu}
    python -m cts.run \
      --config "${CONFIG}" \
      --env "${ENV_NAME}" \
      --seed "${seed}" \
      --device cuda:0 \
      --run_name "${run_name}" \
      --stages "${STAGES}"
  ) &
  pids+=("$!")
  job_id=$((job_id + 1))

  # If more seeds than GPUs, wait in waves.
  if [[ $((job_id % (NUM_GPUS * MAX_JOBS_PER_GPU))) -eq 0 ]]; then
    for pid in "${pids[@]}"; do wait "${pid}"; done
    pids=()
  fi
done

for pid in "${pids[@]}"; do wait "${pid}"; done
