#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/pack_phase2b_results.sh <env> <run_name_prefix> <out_tar.gz>"
  echo "Example: bash scripts/pack_phase2b_results.sh maze2d-large-v1 phase1_maze2d_large cts_phase2b_maze2d_large.tar.gz"
  exit 1
fi
ENV_NAME="$1"
RUN_PREFIX="$2"
OUT="$3"
RUN_ROOT="${RUN_ROOT:-runs/cts_v0/${ENV_NAME}}"
TMP="$(mktemp -d)"
PKG="${TMP}/cts_phase2b_results"
mkdir -p "${PKG}/runs" "${PKG}/aggregate" "${PKG}/scripts"

if [ -d "${RUN_ROOT}/phase2b_summary" ]; then
  cp -r "${RUN_ROOT}/phase2b_summary"/* "${PKG}/aggregate/" || true
fi

for d in "${RUN_ROOT}"/seed_*/"${RUN_PREFIX}"_seed*; do
  [ -d "$d" ] || continue
  rel="${d#${RUN_ROOT}/}"
  mkdir -p "${PKG}/runs/${rel}"
  cp -f "$d"/rollout_shortcut_fpr_v2*.json "${PKG}/runs/${rel}/" 2>/dev/null || true
  cp -f "$d"/search_correction_audit*.json "${PKG}/runs/${rel}/" 2>/dev/null || true
  cp -f "$d"/corrected_shortcut_diagnostics*.json "${PKG}/runs/${rel}/" 2>/dev/null || true
  cp -f "$d"/shortcut_diagnostics.json "${PKG}/runs/${rel}/" 2>/dev/null || true
  cp -f "$d"/distance_calibration.npz "${PKG}/runs/${rel}/" 2>/dev/null || true
  cp -f "$d"/config.yaml "$d"/meta.json "${PKG}/runs/${rel}/" 2>/dev/null || true
done

cp -f scripts/rollout_shortcut_fpr_v2.py \
      scripts/search_correction_audit.py \
      scripts/aggregate_phase2b.py \
      scripts/run_rollout_fpr_v2_multigpu.sh \
      scripts/run_search_correction_audit_multigpu.sh \
      scripts/run_phase2b_fast.sh \
      scripts/pack_phase2b_results.sh \
      "${PKG}/scripts/" 2>/dev/null || true

cat > "${PKG}/README.txt" <<EOF
CTS Phase2B results pack.
Contains only diagnostics, summaries, configs, calibration files, and scripts.
It intentionally excludes checkpoints and raw D4RL datasets.
EOF

find "${PKG}" -maxdepth 4 -type f | sort > "${PKG}/TREE.txt"
tar -czf "${OUT}" -C "${TMP}" cts_phase2b_results
rm -rf "${TMP}"
ls -lh "${OUT}"
