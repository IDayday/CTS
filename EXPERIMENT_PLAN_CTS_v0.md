# CTS-D4RL v0 实验计划

## 本轮实验定位

本轮不是最终大规模 benchmark，而是 CTS 的 Phase 0–2 预实验：

1. 代码 sanity check：确认 D4RL 数据读取、同轨迹 temporal distance 监督、kNN arrival tube、one-sided calibration、CTS shortcut cost、BC low-level policy 全部可运行。
2. False-positive shortcut diagnosis：检查 pointwise transitive shortcut 是否真的会接受不可靠 subgoal。
3. Test-time CTS planner / CTS cost ablation：比较 pointwise、tube-only、calibrated-pointwise、full CTS 的 shortcut accepted rate、FPR proxy、underestimation residual 和 certified coverage。
4. 初步 training-time CTS backup：在 warmup 后把 CTS target 放入 distance learning，观察 long-horizon/cross-pair target 是否更稳定，是否降低 value underestimation。

## 需要验证的核心假设

### H1：无约束 pointwise transitive closure 有 false-positive shortcut

如果 `min_z d(s,z)+d(z,g)` 的 accepted shortcut 中，有大量 `z` 不在 held-out same-trajectory path 上，且 cost 明显低于 direct observed path，则说明 pointwise closure 存在 optimistic shortcut 问题。

### H2：Arrival tube 能降低 arrival mismatch，但不能单独解决全部问题

比较：

- `pointwise`: `d(s,z)+d(z,g)`；
- `tube`: `d(s,z)+CVaR_x d(x,g)`。

若 tube 降低 FPR proxy，但仍有明显 underestimation，则说明 arrival-aware 是必要但不充分。

### H3：One-sided calibration + q_comp + b_search 能降低 underestimation 和 winner's curse

比较：

- `tube`；
- `calibrated_pointwise`；
- `full`。

重点看：

- `diag/full/fpr_proxy` 是否低于 `diag/pointwise/fpr_proxy`；
- `diag/full/under_mean` 是否显著下降；
- `diag/full/accepted_rate` 是否不是接近 0。

### H4：CTS 不是“拒绝一切 shortcut”的保守 filter

成功标准不是 FPR 低即可，而是：

- certified/accepted coverage 仍然足够；
- full CTS 的 accepted_rate 不应崩到接近 0；
- 若 rollout 开启，full CTS success 不应因过保守显著低于 direct BC。

## 推荐第一轮任务

### 快速检查

```bash
bash scripts/run_single.sh configs/cts_d4rl_quick.yaml maze2d-umaze-v1 0 0 quick_umaze
```

### 多卡 Phase 1

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-medium-v1 "0 1 2" phase1_maze2d_medium
bash scripts/launch_multigpu.sh configs/cts_d4rl_maze.yaml maze2d-large-v1 "0 1 2" phase1_maze2d_large
bash scripts/launch_multigpu.sh configs/cts_d4rl_antmaze.yaml antmaze-umaze-v2 "0 1 2" phase1_antmaze_umaze
```

## 主要读数

每个 run 看：

```text
shortcut_diagnostics.json
metrics.jsonl
```

优先指标：

- `diag/pointwise/fpr_proxy`
- `diag/tube/fpr_proxy`
- `diag/calibrated_pointwise/fpr_proxy`
- `diag/full/fpr_proxy`
- `diag/full/accepted_rate`
- `diag/full/certified_rate`
- `diag/full/under_mean`
- `calib/q_dist_mean`
- `calib/q_comp`
- `calib/b_search`

## Go / No-Go

Go：

1. pointwise FPR proxy 明显高；
2. full CTS FPR proxy 下降；
3. full CTS accepted_rate/certified_rate 仍非零；
4. q_dist/q_comp/b_search 与 under_mean 变化有解释性；
5. maze2d-large 或 antmaze 上趋势更明显。

No-Go / 需要重构：

1. pointwise FPR proxy 本身不高；
2. support/kNN tube 单独几乎解决全部问题；
3. full CTS accepted_rate 接近 0，说明过保守；
4. q_dist/q_comp/b_search 极大，导致所有 shortcut 被 Hmax mask 掉；
5. rollout 失败主要来自 BC low-level 不会追踪短 subgoal，而不是 shortcut validity。

## 下一步扩展

若 Phase 1 成立：

1. 开启 rollout.enabled=true 做 direct/pointwise/full 的环境成功率；
2. 增加 seeds 到 5；
3. 加入 CTS without q_comp、without b_search、mean continuation 消融；
4. 接入更强 backbone，如 HIQL/TMD/MQE-style representation；
5. 迁移到 OGBench state-based stitching/long-horizon 任务。
