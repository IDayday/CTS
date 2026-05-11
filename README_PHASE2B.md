# CTS Phase-2B Patch Kit

This kit is a focused patch for the next CTS kill-test.  It does not retrain the distance ensemble or BC policy.
It fixes the rollout diagnostics and adds a search-correction audit.

## What changed

1. `rollout_shortcut_fpr_v2.py`
   - Measures `arrival_dist_knn_feature` in the same standardized kNN feature space used by `RepresentationKNNIndex.radius`.
   - Separates accepted-shortcut FPR from planner-with-fallback success.
   - Logs low-level failure decomposition: `reached_z_success`, `reached_z_final_fail`, `missed_z_success`, `missed_z_final_fail`.
   - Supports `--qdist_scale`, `--qcomp_scale`, `--bsearch_scale` for sensitivity only.

2. `search_correction_audit.py`
   - Recomputes empirical residuals `[target - min_z C(s,z,g)]_+` over `M={16,64,128,256}`.
   - Reports residual quantiles and accepted-rate by variant.
   - This is the diagnostic needed because previous runs had strong M-effect but stored `b_search=0`.

3. `aggregate_phase2b.py`
   - Aggregates rollout and search-audit JSON into CSV summaries.

## Install

```bash
unzip cts_phase2b_patch_kit.zip
cd cts_phase2b_patch_kit
bash install_phase2b_scripts.sh /path/to/CTS/project/root
```

Then:

```bash
cd /path/to/CTS/project/root
export PYTHONPATH=$PWD:$PYTHONPATH
python -m py_compile \
  scripts/rollout_shortcut_fpr_v2.py \
  scripts/search_correction_audit.py \
  scripts/aggregate_phase2b.py
```

## Smoke test

```bash
export CUDA_VISIBLE_DEVICES=0
export NUM_PAIRS=64
export TARGET_ACCEPTED=8
export PLANNER_PAIRS=16
export CANDIDATE_M=64

bash scripts/run_rollout_fpr_v2_multigpu.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  "0" \
  phase1_maze2d_large \
  1
```

## Search-correction audit, all 7 seeds

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export M_LIST="16,64,128,256"
export NUM_PAIRS=4096
export BATCH_SIZE=256

bash scripts/run_search_correction_audit_multigpu.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  "0 1 2 3 4 5 6" \
  phase1_maze2d_large \
  4
```

## Main rollout, all 7 seeds

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NUM_PAIRS=2048
export TARGET_ACCEPTED=128
export PLANNER_PAIRS=256
export CANDIDATE_M=128
export VARIANTS="direct,pointwise,tube,calibrated_pointwise,full"
export PLANNER_VARIANTS="direct,pointwise,full"
export QSCALE=1.0

bash scripts/run_rollout_fpr_v2_multigpu.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  "0 1 2 3 4 5 6" \
  phase1_maze2d_large \
  4
```

## Optional q_dist sensitivity

```bash
for q in 0.50 0.75 1.00; do
  export QSCALE=$q
  export NUM_PAIRS=1536
  export TARGET_ACCEPTED=96
  export PLANNER_PAIRS=128
  bash scripts/run_rollout_fpr_v2_multigpu.sh \
    configs/cts_d4rl_maze.yaml \
    maze2d-large-v1 \
    "0 1 2 3 4 5 6" \
    phase1_maze2d_large \
    4
done
```

## Aggregate and pack

```bash
python scripts/aggregate_phase2b.py \
  --root runs/cts_v0/maze2d-large-v1 \
  --run_glob "seed_*/phase1_maze2d_large_seed*" \
  --out_dir runs/cts_v0/maze2d-large-v1/phase2b_summary

bash scripts/pack_phase2b_results.sh \
  maze2d-large-v1 \
  phase1_maze2d_large \
  cts_phase2b_maze2d_large.tar.gz
```

Upload `cts_phase2b_maze2d_large.tar.gz` for analysis.
