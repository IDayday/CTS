# CTS-D4RL v0: Calibrated Transitive Stitching Experiments

This code implements a D4RL-compatible v0 experiment stack for **Calibrated Transitive Stitching (CTS)**:

- temporal distance ensemble `d_k(s,g)`;
- one-sided underestimation calibration `q_dist`;
- composition residual calibration `q_comp`;
- empirical search/winner's-curse correction `b_search`;
- arrival-tube continuation with CVaR/top-risk aggregation;
- CTS training-time min-plus backup target;
- goal-conditioned BC low-level policy;
- offline shortcut diagnostics for pointwise/tube/calibrated/full CTS variants;
- optional environment rollout planner for D4RL maze/antmaze-style tasks.

The first experiment is designed to test the CTS failure-mode hypothesis, not to be a final OGBench reproduction.

## Directory

```text
cts_d4rl_experiments/
  cts/
    config.py              # default config merge/load/save
    data.py                # D4RL trajectory builder and hindsight samplers
    models.py              # distance ensemble and goal-conditioned BC policy
    knn.py                 # candidate pool + precomputed arrival tubes
    core.py                # conservative distance, CVaR, CTS cost/backup
    calibration.py         # q_dist, q_comp, b_search calibration
    diagnostics.py         # offline shortcut FPR/precision proxy diagnostics
    evaluate.py            # optional rollout CTS planner
    train.py               # distance + BC training loops
    run.py                 # main CLI runner
  configs/
    cts_d4rl_quick.yaml
    cts_d4rl_maze.yaml
    cts_d4rl_antmaze.yaml
  scripts/
    run_single.sh
    launch_multigpu.sh
    sweep_phase1_3090.sh
    diagnostics_only.sh
  tests/
    smoke_synthetic.py
```

## Quick syntax/smoke check

```bash
cd cts_d4rl_experiments
export PYTHONPATH=$PWD:$PYTHONPATH
python -m compileall cts tests
python tests/smoke_synthetic.py
```

The synthetic smoke test does not require D4RL. It only verifies the CTS modules are wired correctly.

## Minimal D4RL quick run

```bash
cd cts_d4rl_experiments
bash scripts/run_single.sh configs/cts_d4rl_quick.yaml maze2d-umaze-v1 0 0 quick_umaze
```

Equivalent direct command:

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
CUDA_VISIBLE_DEVICES=0 python -m cts.run \
  --config configs/cts_d4rl_quick.yaml \
  --env maze2d-umaze-v1 \
  --seed 0 \
  --device cuda:0 \
  --run_name quick_umaze \
  --stages all
```

## Multi-GPU RTX 3090 server run

Use **one process per GPU** rather than DDP. CTS-v0 is calibration/planning heavy, and independent seeds/tasks parallelize better than one distributed learner.

```bash
cd cts_d4rl_experiments
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 "0 1 2 3 4" phase1_maze2d_large
```

Full first-pass sweep:

```bash
cd cts_d4rl_experiments
export CUDA_VISIBLE_DEVICES=0,1,2,3   # or 0,1,2,3,4,5,6,7
bash scripts/sweep_phase1_3090.sh
```

For an 8-GPU server, the launch script automatically dispatches one seed per GPU in waves. For 3090 memory pressure, keep `MAX_JOBS_PER_GPU=1`.

## Stages

`--stages` accepts:

- `distance`: train temporal distance ensemble with CTS backup after warmup;
- `bc`: train hindsight goal-conditioned low-level BC;
- `diagnostics`: run offline shortcut diagnostics;
- `rollout`: run optional D4RL environment rollouts;
- `all`: `distance,bc,diagnostics` plus `rollout` only when `rollout.enabled=true`.

Example diagnostics-only run from a checkpoint:

```bash
bash scripts/diagnostics_only.sh \
  configs/cts_d4rl_maze.yaml \
  maze2d-large-v1 \
  0 \
  0 \
  runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/checkpoints/distance_latest.pt
```

## Output

Each run saves:

```text
runs/cts_v0/<env>/seed_<seed>/<run_name>/
  config.yaml
  meta.json
  metrics.jsonl
  dataset_split_and_normalizer.npz
  knn_tubes.npz
  distance_calibration.npz
  shortcut_diagnostics.json
  rollout_eval.json                  # if rollout stage enabled
  checkpoints/
    distance_latest.pt
    bc_latest.pt
```

Important logged metrics:

- `calib/q_dist_mean`, `calib/q_comp`, `calib/b_search`;
- `train/certified_rate`, `train/shortcut_improved_rate`;
- `diag/<variant>/certified_rate`;
- `diag/<variant>/accepted_rate`;
- `diag/<variant>/path_precision_proxy`;
- `diag/<variant>/fpr_proxy`;
- `diag/<variant>/under_mean`.

## Interpreting the offline FPR proxy

`diag/*/fpr_proxy` is intentionally conservative. A selected subgoal is labeled true only if it lies on the same held-out trajectory segment between `s_i` and `g_j`. This misses valid cross-trajectory stitches, so use it as a **relative diagnostic**:

- pointwise FPR proxy high + full CTS lower = the CTS risk controls are doing useful work;
- full CTS accepted rate near zero = calibration/support may be too conservative;
- tube lowers FPR but full CTS lowers it more = arrival mismatch and underestimation/search bias both matter;
- calibration-only helps but fails on narrow passage tasks = arrival tube is necessary.

## Optional rollout evaluation

Set in config:

```yaml
rollout:
  enabled: true
  episodes: 50
  variants: [direct, pointwise, full]
```

The rollout adapter supports common D4RL maze/antmaze goal fields such as `target_goal`, `goal`, `set_target`, and `set_goal`. If your custom env uses a different goal setter, edit `cts/evaluate.py::EnvGoalAdapter.set_goal`.

## Notes for D4RL env names

D4RL env suffixes vary by install. If `maze2d-large-v1` or `antmaze-medium-play-v2` is unavailable, list your envs with:

```python
import gym, d4rl
print([k for k in gym.envs.registry.env_specs.keys() if 'maze' in k.lower()])
```

Then pass the installed name with `--env` or edit the YAML.
