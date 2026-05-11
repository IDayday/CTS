#!/usr/bin/env bash
set -euo pipefail

# Run from inside the extracted kit, with first arg pointing to CTS project root.
PROJECT_ROOT=${1:-"."}
mkdir -p "${PROJECT_ROOT}/scripts"
cp scripts/diagnostics_corrected_same_traj.py "${PROJECT_ROOT}/scripts/"
cp scripts/rollout_shortcut_fpr.py "${PROJECT_ROOT}/scripts/"
cp scripts/aggregate_fast_cts.py "${PROJECT_ROOT}/scripts/"
cp scripts/run_corrected_diagnostics_multigpu.sh "${PROJECT_ROOT}/scripts/"
cp scripts/run_rollout_fpr_multigpu.sh "${PROJECT_ROOT}/scripts/"
cp scripts/pack_fast_phase2_results.sh "${PROJECT_ROOT}/scripts/"
chmod +x "${PROJECT_ROOT}"/scripts/diagnostics_corrected_same_traj.py \
         "${PROJECT_ROOT}"/scripts/rollout_shortcut_fpr.py \
         "${PROJECT_ROOT}"/scripts/aggregate_fast_cts.py \
         "${PROJECT_ROOT}"/scripts/run_corrected_diagnostics_multigpu.sh \
         "${PROJECT_ROOT}"/scripts/run_rollout_fpr_multigpu.sh \
         "${PROJECT_ROOT}"/scripts/pack_fast_phase2_results.sh

echo "Installed fast Phase-2 scripts into ${PROJECT_ROOT}/scripts"
