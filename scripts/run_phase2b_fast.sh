#!/usr/bin/env bash
set -euo pipefail

# Convenience pipeline for the next CTS fast kill-test.
# Usage:
#   bash scripts/run_phase2b_fast.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 '0 1 2 3 4 5 6' phase1_maze2d_large 4

if [ "$#" -lt 5 ]; then
  echo "Usage: bash scripts/run_phase2b_fast.sh <config> <env> '<seeds>' <run_name_prefix> <num_gpus>"
  exit 1
fi
CONFIG="$1"
ENV_NAME="$2"
SEEDS="$3"
RUN_PREFIX="$4"
NUM_GPUS="$5"

# 1) Audit empirical search residuals / M effect.
export M_LIST="${M_LIST:-16,64,128,256}"
export NUM_PAIRS="${AUDIT_NUM_PAIRS:-4096}"
export BATCH_SIZE="${AUDIT_BATCH_SIZE:-256}"
bash scripts/run_search_correction_audit_multigpu.sh "${CONFIG}" "${ENV_NAME}" "${SEEDS}" "${RUN_PREFIX}" "${NUM_GPUS}"

# 2) Main rollout at the original calibration scale.
unset NUM_PAIRS BATCH_SIZE
export NUM_PAIRS="${ROLLOUT_NUM_PAIRS:-2048}"
export TARGET_ACCEPTED="${TARGET_ACCEPTED:-128}"
export PLANNER_PAIRS="${PLANNER_PAIRS:-256}"
export CANDIDATE_M="${CANDIDATE_M:-128}"
export QSCALE="${QSCALE:-1.0}"
bash scripts/run_rollout_fpr_v2_multigpu.sh "${CONFIG}" "${ENV_NAME}" "${SEEDS}" "${RUN_PREFIX}" "${NUM_GPUS}"

# 3) Optional q_dist sensitivity for coverage-vs-FPR. Disabled by default.
#    Set RUN_QSCALE_SENS=1 to run q=0.50 and q=0.75 in addition to q=1.0.
if [ "${RUN_QSCALE_SENS:-0}" = "1" ]; then
  for q in 0.50 0.75; do
    export QSCALE="$q"
    export PLANNER_PAIRS="${SENS_PLANNER_PAIRS:-128}"
    export NUM_PAIRS="${SENS_NUM_PAIRS:-1536}"
    export TARGET_ACCEPTED="${SENS_TARGET_ACCEPTED:-96}"
    bash scripts/run_rollout_fpr_v2_multigpu.sh "${CONFIG}" "${ENV_NAME}" "${SEEDS}" "${RUN_PREFIX}" "${NUM_GPUS}"
  done
fi

python scripts/aggregate_phase2b.py \
  --root "runs/cts_v0/${ENV_NAME}" \
  --run_glob "seed_*/${RUN_PREFIX}_seed*" \
  --out_dir "runs/cts_v0/${ENV_NAME}/phase2b_summary"

echo "Phase2B pipeline finished. Summary: runs/cts_v0/${ENV_NAME}/phase2b_summary"
