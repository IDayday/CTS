#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "Usage: bash install_phase2b_scripts.sh /path/to/CTS/project/root"
  exit 1
fi
ROOT="$1"
mkdir -p "${ROOT}/scripts"
cp -f scripts/rollout_shortcut_fpr_v2.py "${ROOT}/scripts/"
cp -f scripts/search_correction_audit.py "${ROOT}/scripts/"
cp -f scripts/aggregate_phase2b.py "${ROOT}/scripts/"
cp -f scripts/run_rollout_fpr_v2_multigpu.sh "${ROOT}/scripts/"
cp -f scripts/run_search_correction_audit_multigpu.sh "${ROOT}/scripts/"
cp -f scripts/run_phase2b_fast.sh "${ROOT}/scripts/"
cp -f scripts/pack_phase2b_results.sh "${ROOT}/scripts/"
chmod +x "${ROOT}"/scripts/rollout_shortcut_fpr_v2.py \
         "${ROOT}"/scripts/search_correction_audit.py \
         "${ROOT}"/scripts/aggregate_phase2b.py \
         "${ROOT}"/scripts/run_rollout_fpr_v2_multigpu.sh \
         "${ROOT}"/scripts/run_search_correction_audit_multigpu.sh \
         "${ROOT}"/scripts/run_phase2b_fast.sh \
         "${ROOT}"/scripts/pack_phase2b_results.sh

echo "Installed CTS Phase2B scripts into ${ROOT}/scripts"
