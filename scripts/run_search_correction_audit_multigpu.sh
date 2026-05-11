#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: bash scripts/run_search_correction_audit_multigpu.sh <config> <env> '<seeds>' <run_name_prefix> <num_gpus>"
  exit 1
fi

CONFIG="$1"
ENV_NAME="$2"
SEEDS="$3"
RUN_PREFIX="$4"
NUM_GPUS="$5"

RUN_ROOT="${RUN_ROOT:-runs/cts_v0/${ENV_NAME}}"
VARIANTS="${VARIANTS:-pointwise,tube,calibrated_pointwise,full}"
M_LIST="${M_LIST:-16,64,128,256}"
NUM_PAIRS="${NUM_PAIRS:-4096}"
BATCH_SIZE="${BATCH_SIZE:-256}"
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
  calib_npz="${run_dir}/distance_calibration.npz"
  out="${run_dir}/search_correction_audit_q${QSCALE}.json"
  if [ ! -f "${dist_ckpt}" ]; then echo "Missing ${dist_ckpt}" >&2; exit 2; fi
  if [ ! -f "${calib_npz}" ]; then echo "Missing ${calib_npz}" >&2; exit 2; fi

  echo "[launch] seed=${seed} gpu=${gpu} out=${out}"
  CUDA_VISIBLE_DEVICES=${gpu} PYTHONPATH=${PYTHONPATH:-$PWD}:$PWD \
    python scripts/search_correction_audit.py \
      --config "${CONFIG}" \
      --env "${ENV_NAME}" \
      --seed "${seed}" \
      --device cuda:0 \
      --distance_ckpt "${dist_ckpt}" \
      --calibration_npz "${calib_npz}" \
      --out "${out}" \
      --diag_split "${DIAG_SPLIT}" \
      --candidate_pool_split "${CANDIDATE_POOL_SPLIT}" \
      --variants "${VARIANTS}" \
      --M_list "${M_LIST}" \
      --num_pairs "${NUM_PAIRS}" \
      --batch_size "${BATCH_SIZE}" \
      --qdist_scale "${QSCALE}" \
      --qcomp_scale "${QCOMP_SCALE}" \
      --bsearch_scale "${BSEARCH_SCALE}" \
      ${CANDIDATE_POOL_MAX:+--candidate_pool_max "${CANDIDATE_POOL_MAX}"} \
      ${ARRIVAL_REF_MAX:+--arrival_ref_max "${ARRIVAL_REF_MAX}"} \
      ${EXTRA_ARGS} \
      > "logs/search_audit_${ENV_NAME}_seed${seed}_q${QSCALE}.log" 2>&1 &
  pids+=("$!")
  idx=$((idx + 1))
  if [ ${#pids[@]} -ge "${NUM_GPUS}" ]; then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "All search audit jobs finished."
