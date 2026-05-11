#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/pack_fast_phase2_results.sh maze2d-large-v1 phase1_maze2d_large cts_fast_phase2_results.tar.gz

ENV_NAME=${1:?env name required}
RUN_PREFIX=${2:-"phase1_maze2d_large"}
OUT=${3:-"cts_fast_phase2_results_${ENV_NAME}.tar.gz"}
RUN_ROOT=${RUN_ROOT:-"runs/cts_v0"}
SUMMARY_DIR="${RUN_ROOT}/${ENV_NAME}/fast_phase2_summary"

python scripts/aggregate_fast_cts.py \
  --root "${RUN_ROOT}/${ENV_NAME}" \
  --run_glob "seed_*/${RUN_PREFIX}_seed*" \
  --out_dir "${SUMMARY_DIR}"

TMP=$(mktemp -d)
mkdir -p "${TMP}/cts_fast_phase2_results"
cp -r "${SUMMARY_DIR}" "${TMP}/cts_fast_phase2_results/aggregate"

# Copy only lightweight files needed for analysis.
mkdir -p "${TMP}/cts_fast_phase2_results/runs"
while IFS= read -r -d '' rd; do
  rel="${rd#${RUN_ROOT}/}"
  mkdir -p "${TMP}/cts_fast_phase2_results/runs/${rel}"
  for f in config.yaml meta.json shortcut_diagnostics.json corrected_shortcut_diagnostics*.json rollout_shortcut_fpr*.json distance_calibration.npz; do
    for src in "${rd}"/${f}; do
      [[ -e "${src}" ]] && cp "${src}" "${TMP}/cts_fast_phase2_results/runs/${rel}/"
    done
  done
done < <(find "${RUN_ROOT}/${ENV_NAME}" -path "*/${RUN_PREFIX}_seed*" -type d -print0)

# Include scripts for reproducibility.
mkdir -p "${TMP}/cts_fast_phase2_results/scripts"
cp scripts/diagnostics_corrected_same_traj.py "${TMP}/cts_fast_phase2_results/scripts/" 2>/dev/null || true
cp scripts/rollout_shortcut_fpr.py "${TMP}/cts_fast_phase2_results/scripts/" 2>/dev/null || true
cp scripts/aggregate_fast_cts.py "${TMP}/cts_fast_phase2_results/scripts/" 2>/dev/null || true
cp scripts/run_corrected_diagnostics_multigpu.sh "${TMP}/cts_fast_phase2_results/scripts/" 2>/dev/null || true
cp scripts/run_rollout_fpr_multigpu.sh "${TMP}/cts_fast_phase2_results/scripts/" 2>/dev/null || true

tar -C "${TMP}" -czf "${OUT}" cts_fast_phase2_results
rm -rf "${TMP}"
ls -lh "${OUT}"
