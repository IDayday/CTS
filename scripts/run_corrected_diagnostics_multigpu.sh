#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_corrected_diagnostics_multigpu.sh \
#     configs/cts_d4rl_maze.yaml maze2d-large-v1 "0 1 2 3 4 5 6" \
#     phase1_maze2d_large "16 64 128" 4
#
# Arguments:
#   1 config yaml
#   2 env name
#   3 seeds, quoted string
#   4 run prefix used in run dir: ${prefix}_seed${seed}
#   5 candidate M list, quoted string
#   6 number of GPUs to schedule over

CONFIG=${1:?config yaml required}
ENV_NAME=${2:?env name required}
SEEDS=${3:-"0 1 2"}
RUN_PREFIX=${4:-"phase1_maze2d_large"}
MS=${5:-"16 64 128"}
NGPU=${6:-4}
RUN_ROOT=${RUN_ROOT:-"runs/cts_v0"}
POS_PER_PAIR=${POS_PER_PAIR:-8}
NUM_BATCHES=${NUM_BATCHES:-32}
BATCH_SIZE=${BATCH_SIZE:-256}
DIAG_SPLIT=${DIAG_SPLIT:-val}

export PYTHONPATH=${PYTHONPATH:-$PWD}:$PWD
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

mkdir -p logs

echo "[corrected-diag] env=${ENV_NAME} seeds=${SEEDS} M=${MS} ngpu=${NGPU}"

job_id=0
for seed in ${SEEDS}; do
  for M in ${MS}; do
    gpu=$(( job_id % NGPU ))
    run_dir="${RUN_ROOT}/${ENV_NAME}/seed_${seed}/${RUN_PREFIX}_seed${seed}"
    out="${run_dir}/corrected_shortcut_diagnostics_M${M}.json"
    if [[ ! -f "${run_dir}/checkpoints/distance_latest.pt" ]]; then
      echo "[skip] missing distance checkpoint: ${run_dir}/checkpoints/distance_latest.pt" >&2
      continue
    fi
    if [[ ! -f "${run_dir}/distance_calibration.npz" ]]; then
      echo "[skip] missing calibration: ${run_dir}/distance_calibration.npz" >&2
      continue
    fi
    echo "[launch] seed=${seed} M=${M} gpu=${gpu} out=${out}"
    CUDA_VISIBLE_DEVICES=${gpu} python scripts/diagnostics_corrected_same_traj.py \
      --config "${CONFIG}" \
      --env "${ENV_NAME}" \
      --seed "${seed}" \
      --device cuda:0 \
      --distance_ckpt "${run_dir}/checkpoints/distance_latest.pt" \
      --calibration_npz "${run_dir}/distance_calibration.npz" \
      --out "${out}" \
      --diag_split "${DIAG_SPLIT}" \
      --candidate_M "${M}" \
      --positive_per_pair "${POS_PER_PAIR}" \
      --num_batches "${NUM_BATCHES}" \
      --batch_size "${BATCH_SIZE}" \
      > "logs/corrected_diag_${ENV_NAME}_seed${seed}_M${M}.log" 2>&1 &
    job_id=$(( job_id + 1 ))
    if (( job_id % NGPU == 0 )); then
      wait
    fi
  done
done
wait

echo "[corrected-diag] done"
