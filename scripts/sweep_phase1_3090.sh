#!/usr/bin/env bash
set -euo pipefail

# Suggested first pass on a 4/8-GPU RTX 3090 Linux server.
# Edit D4RL env names if your installed D4RL uses v0/v1/v2 variants differently.

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export STAGES=${STAGES:-all}

SEEDS="0 1 2"

bash scripts/launch_multigpu.sh configs/cts_d4rl_quick.yaml maze2d-umaze-v1 "${SEEDS}" phase0_umaze_quick
bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-medium-v1 "${SEEDS}" phase1_maze2d_medium
bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 "${SEEDS}" phase1_maze2d_large
bash scripts/launch_multigpu.sh configs/cts_d4rl_antmaze.yaml antmaze-umaze-v2 "${SEEDS}" phase1_antmaze_umaze
bash scripts/launch_multigpu.sh configs/cts_d4rl_antmaze.yaml antmaze-medium-play-v2 "${SEEDS}" phase1_antmaze_medium_play
