# CTS fast kill-test kit

This kit adds three diagnostics on top of the existing `cts_d4rl_experiments` project:

1. **Corrected same-trajectory offline FPR proxy**: fixes the previous train/val candidate-pool mismatch and injects oracle positive subgoals.
2. **Rollout shortcut FPR**: estimates `P(fail | accepted shortcut)` by actually executing `s -> z -> g` with the trained GCBC low-level policy.
3. **Aggregation/packing**: creates compact CSV/JSON summaries for analysis.

## Install

From the kit directory:

```bash
bash install_fast_phase2_scripts.sh /path/to/cts_d4rl_experiments
```

Then enter the project:

```bash
cd /path/to/cts_d4rl_experiments
export PYTHONPATH=$PWD:$PYTHONPATH
```

## Experiment 1: corrected offline diagnostics

Use all 7 existing seeds and run candidate-number sensitivity:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NUM_BATCHES=32
export BATCH_SIZE=256

bash scripts/run_corrected_diagnostics_multigpu.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  "0 1 2 3 4 5 6" \
  phase1_maze2d_large \
  "16 64 128" \
  4
```

Fast smoke version:

```bash
export NUM_BATCHES=4
export BATCH_SIZE=128
bash scripts/run_corrected_diagnostics_multigpu.sh \
  configs/cts_d4rl_maze.yaml maze2d-large-v1 "0" phase1_maze2d_large "16" 1
```

Outputs per run:

```text
runs/cts_v0/maze2d-large-v1/seed_<s>/phase1_maze2d_large_seed<s>/corrected_shortcut_diagnostics_M<M>.json
```

## Experiment 2: rollout shortcut FPR

Start with 3 seeds, because rollout is slower and more brittle than offline diagnostics:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NUM_PAIRS=128
export MAX_ACCEPTED=64
export CANDIDATE_M=128
export LEG1_STEPS=50
export LEG2_STEPS=250
export VARIANTS="direct,pointwise,tube,calibrated_pointwise,full"

bash scripts/run_rollout_fpr_multigpu.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  "0 1 2" \
  phase1_maze2d_large \
  4
```

If state-setting fails in your D4RL wrapper, the output will show high `skip_rate_given_accepted`. In that case, do a single debug run:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/rollout_shortcut_fpr.py \
  --config configs/cts_d4rl_maze.yaml \
  --env maze2d-large-v1 \
  --seed 0 \
  --device cuda:0 \
  --distance_ckpt runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/checkpoints/distance_latest.pt \
  --bc_ckpt runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/checkpoints/bc_latest.pt \
  --calibration_npz runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/distance_calibration.npz \
  --out runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/rollout_shortcut_fpr_debug.json \
  --num_pairs 8 \
  --max_accepted_per_variant 4 \
  --candidate_M 32 \
  --verbose
```

Outputs per run:

```text
runs/cts_v0/maze2d-large-v1/seed_<s>/phase1_maze2d_large_seed<s>/rollout_shortcut_fpr.json
```

## Aggregate

```bash
python scripts/aggregate_fast_cts.py \
  --root runs/cts_v0/maze2d-large-v1 \
  --run_glob "seed_*/phase1_maze2d_large_seed*" \
  --out_dir runs/cts_v0/maze2d-large-v1/fast_phase2_summary
```

Important CSVs:

```text
runs/cts_v0/maze2d-large-v1/fast_phase2_summary/corrected_diagnostics.csv
runs/cts_v0/maze2d-large-v1/fast_phase2_summary/rollout_shortcut_fpr.csv
runs/cts_v0/maze2d-large-v1/fast_phase2_summary/rollout_records.csv
```

## Pack results for analysis

```bash
bash scripts/pack_fast_phase2_results.sh \
  maze2d-large-v1 \
  phase1_maze2d_large \
  cts_fast_phase2_results_maze2d_large.tar.gz
```

Upload `cts_fast_phase2_results_maze2d_large.tar.gz` for analysis.

## Go / no-go interpretation

Continue CTS only if:

- pointwise corrected FPR is meaningfully high;
- full CTS corrected FPR and rollout FPR are lower than pointwise;
- full CTS accepted rate is not near zero;
- success does not collapse relative to direct/pointwise;
- support-only/tube-only does not already solve the problem.

If rollout skip rate is high, treat rollout numbers as invalid and fix the environment-state setter before drawing conclusions.
