#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: bash scripts/run_rollout_fpr_v2_multigpu.sh <config> <env> '<seeds>' <run_name_prefix> <num_gpus>"
  echo "Example: bash scripts/run_rollout_fpr_v2_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 '0 1 2 3 4 5 6' phase1_maze2d_large 4"
  exit 1
fi

CONFIG="$1"
ENV_NAME="$2"
SEEDS="$3"
RUN_PREFIX="$4"
NUM_GPUS="$5"

RUN_ROOT="${RUN_ROOT:-runs/cts_v0/${ENV_NAME}}"
VARIANTS="${VARIANTS:-direct,pointwise,tube,calibrated_pointwise,full}"
PLANNER_VARIANTS="${PLANNER_VARIANTS:-direct,pointwise,full}"
NUM_PAIRS="${NUM_PAIRS:-2048}"
TARGET_ACCEPTED="${TARGET_ACCEPTED:-128}"
PLANNER_PAIRS="${PLANNER_PAIRS:-256}"
CANDIDATE_M="${CANDIDATE_M:-128}"
LEG1_STEPS="${LEG1_STEPS:-50}"
LEG2_STEPS="${LEG2_STEPS:-250}"
SUCCESS_THRESHOLD="${SUCCESS_THRESHOLD:-0.5}"
SUBGOAL_THRESHOLD="${SUBGOAL_THRESHOLD:-0.5}"
MIN_IMPROVEMENT="${MIN_IMPROVEMENT:-0.0}"
QSCALE="${QSCALE:-1.0}"
QCOMP_SCALE="${QCOMP_SCALE:-1.0}"
BSEARCH_SCALE="${BSEARCH_SCALE:-1.0}"
CANDIDATE_POOL_SPLIT="${CANDIDATE_POOL_SPLIT:-train}"
DIAG_SPLIT="${DIAG_SPLIT:-val}"
CANDIDATE_POOL_MAX="${CANDIDATE_POOL_MAX:-}"
ARRIVAL_REF_MAX="${ARRIVAL_REF_MAX:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p logs
pids=()
idx=0
for seed in ${SEEDS}; do
  gpu=$((idx % NUM_GPUS))
  run_dir="${RUN_ROOT}/seed_${seed}/${RUN_PREFIX}_seed${seed}"
  dist_ckpt="${run_dir}/checkpoints/distance_latest.pt"
  bc_ckpt="${run_dir}/checkpoints/bc_latest.pt"
  calib_npz="${run_dir}/distance_calibration.npz"
  out="${run_dir}/rollout_shortcut_fpr_v2_q${QSCALE}_M${CANDIDATE_M}.json"
  if [ ! -f "${dist_ckpt}" ]; then echo "Missing ${dist_ckpt}" >&2; exit 2; fi
  if [ ! -f "${bc_ckpt}" ]; then echo "Missing ${bc_ckpt}" >&2; exit 2; fi
  if [ ! -f "${calib_npz}" ]; then echo "Missing ${calib_npz}" >&2; exit 2; fi

  echo "[launch] seed=${seed} gpu=${gpu} out=${out}"
  CUDA_VISIBLE_DEVICES=${gpu} PYTHONPATH=${PYTHONPATH:-$PWD}:$PWD \
    python scripts/rollout_shortcut_fpr_v2.py \
      --config "${CONFIG}" \
      --env "${ENV_NAME}" \
      --seed "${seed}" \
      --device cuda:0 \
      --distance_ckpt "${dist_ckpt}" \
      --bc_ckpt "${bc_ckpt}" \
      --calibration_npz "${calib_npz}" \
      --out "${out}" \
      --diag_split "${DIAG_SPLIT}" \
      --candidate_pool_split "${CANDIDATE_POOL_SPLIT}" \
      --num_pairs "${NUM_PAIRS}" \
      --target_accepted_per_variant "${TARGET_ACCEPTED}" \
      --planner_pairs "${PLANNER_PAIRS}" \
      --candidate_M "${CANDIDATE_M}" \
      --variants "${VARIANTS}" \
      --planner_variants "${PLANNER_VARIANTS}" \
      --leg1_steps "${LEG1_STEPS}" \
      --leg2_steps "${LEG2_STEPS}" \
      --success_threshold "${SUCCESS_THRESHOLD}" \
      --subgoal_threshold "${SUBGOAL_THRESHOLD}" \
      --min_improvement "${MIN_IMPROVEMENT}" \
      --qdist_scale "${QSCALE}" \
      --qcomp_scale "${QCOMP_SCALE}" \
      --bsearch_scale "${BSEARCH_SCALE}" \
      ${CANDIDATE_POOL_MAX:+--candidate_pool_max "${CANDIDATE_POOL_MAX}"} \
      ${ARRIVAL_REF_MAX:+--arrival_ref_max "${ARRIVAL_REF_MAX}"} \
      ${EXTRA_ARGS} \
      > "logs/rollout_v2_${ENV_NAME}_seed${seed}_q${QSCALE}.log" 2>&1 &
  pids+=("$!")
  idx=$((idx + 1))
  if [ ${#pids[@]} -ge "${NUM_GPUS}" ]; then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "All rollout_v2 jobs finished."
