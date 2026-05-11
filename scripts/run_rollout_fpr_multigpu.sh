#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_rollout_fpr_multigpu.sh \
#     configs/cts_d4rl_maze.yaml maze2d-large-v1 "0 1 2" phase1_maze2d_large 4
#
# Environment overrides:
#   NUM_PAIRS=128 MAX_ACCEPTED=64 CANDIDATE_M=128 LEG1_STEPS=50 LEG2_STEPS=250
#   VARIANTS="direct,pointwise,tube,calibrated_pointwise,full"

CONFIG=${1:?config yaml required}
ENV_NAME=${2:?env name required}
SEEDS=${3:-"0 1 2"}
RUN_PREFIX=${4:-"phase1_maze2d_large"}
NGPU=${5:-4}
RUN_ROOT=${RUN_ROOT:-"runs/cts_v0"}

NUM_PAIRS=${NUM_PAIRS:-128}
MAX_ACCEPTED=${MAX_ACCEPTED:-64}
CANDIDATE_M=${CANDIDATE_M:-128}
LEG1_STEPS=${LEG1_STEPS:-50}
LEG2_STEPS=${LEG2_STEPS:-250}
VARIANTS=${VARIANTS:-"direct,pointwise,tube,calibrated_pointwise,full"}
DIAG_SPLIT=${DIAG_SPLIT:-val}
POOL_SPLIT=${POOL_SPLIT:-train}
SUCCESS_THRESHOLD=${SUCCESS_THRESHOLD:-0.5}
SUBGOAL_THRESHOLD=${SUBGOAL_THRESHOLD:-0.5}

export PYTHONPATH=${PYTHONPATH:-$PWD}:$PWD
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

mkdir -p logs

echo "[rollout-fpr] env=${ENV_NAME} seeds=${SEEDS} num_pairs=${NUM_PAIRS} max_accepted=${MAX_ACCEPTED} M=${CANDIDATE_M} variants=${VARIANTS}"

job_id=0
for seed in ${SEEDS}; do
  gpu=$(( job_id % NGPU ))
  run_dir="${RUN_ROOT}/${ENV_NAME}/seed_${seed}/${RUN_PREFIX}_seed${seed}"
  out="${run_dir}/rollout_shortcut_fpr.json"
  if [[ ! -f "${run_dir}/checkpoints/distance_latest.pt" ]]; then
    echo "[skip] missing distance checkpoint: ${run_dir}/checkpoints/distance_latest.pt" >&2
    continue
  fi
  if [[ ! -f "${run_dir}/checkpoints/bc_latest.pt" ]]; then
    echo "[skip] missing BC checkpoint: ${run_dir}/checkpoints/bc_latest.pt" >&2
    continue
  fi
  if [[ ! -f "${run_dir}/distance_calibration.npz" ]]; then
    echo "[skip] missing calibration: ${run_dir}/distance_calibration.npz" >&2
    continue
  fi
  echo "[launch] seed=${seed} gpu=${gpu} out=${out}"
  CUDA_VISIBLE_DEVICES=${gpu} python scripts/rollout_shortcut_fpr.py \
    --config "${CONFIG}" \
    --env "${ENV_NAME}" \
    --seed "${seed}" \
    --device cuda:0 \
    --distance_ckpt "${run_dir}/checkpoints/distance_latest.pt" \
    --bc_ckpt "${run_dir}/checkpoints/bc_latest.pt" \
    --calibration_npz "${run_dir}/distance_calibration.npz" \
    --out "${out}" \
    --diag_split "${DIAG_SPLIT}" \
    --candidate_pool_split "${POOL_SPLIT}" \
    --num_pairs "${NUM_PAIRS}" \
    --max_accepted_per_variant "${MAX_ACCEPTED}" \
    --candidate_M "${CANDIDATE_M}" \
    --variants "${VARIANTS}" \
    --leg1_steps "${LEG1_STEPS}" \
    --leg2_steps "${LEG2_STEPS}" \
    --success_threshold "${SUCCESS_THRESHOLD}" \
    --subgoal_threshold "${SUBGOAL_THRESHOLD}" \
    > "logs/rollout_fpr_${ENV_NAME}_seed${seed}.log" 2>&1 &
  job_id=$(( job_id + 1 ))
  if (( job_id % NGPU == 0 )); then
    wait
  fi
done
wait

echo "[rollout-fpr] done"
