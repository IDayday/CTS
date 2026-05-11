# CTS Phase-2B 下一轮加速实验计划

## 当前依据

上一轮结果给出三个信号：

1. Pointwise min-over-M shortcut 的失败是真实的，M-effect 明显。
2. Full CTS pooled rollout FPR 有弱正向信号，但 accepted shortcut 样本数太少，统计结论不足。
3. Arrival tube violation 旧指标尺度错误，q_comp / b_search 仍未被实证验证。

因此下一轮不重训，目标是快速决定 CTS 是否值得进入 training-time backup。

## 本轮目标

本轮只回答四个问题：

1. 修正 tube metric 后，arrival tube violation 是否与 failure / reached_z 有相关性？
2. Full CTS accepted shortcut 样本数提高后，FPR 是否显著低于 pointwise？
3. Planner-with-fallback 的 overall success 是否不低于 direct / pointwise？
4. Search-correction audit 是否显示 b_search 应该非零，或者 full CTS 的 q_dist 已经完全覆盖 winner's curse？

## 不做什么

本轮不做：

- Phase 3 training-time CTS backup；
- OGBench 大规模 benchmark；
- 修改 backbone；
- 按任务调 delta / M / cvar / support threshold。

## 必跑实验

### A. Search-correction audit

- seeds: 0..6
- M: 16,64,128,256
- variants: pointwise,tube,calibrated_pointwise,full
- num_pairs: 4096

目的：验证 winner's curse 和 empirical b_delta(M)。

### B. Main rollout v2

- seeds: 0..6
- M: 128
- num_pairs: 2048
- target_accepted_per_variant: 128
- planner_pairs: 256
- variants: direct,pointwise,tube,calibrated_pointwise,full
- planner_variants: direct,pointwise,full

目的：估计 accepted shortcut FPR、failure decomposition、planner fallback success。

### C. q_dist sensitivity

- qdist_scale: 0.50, 0.75, 1.00
- seeds: 0..6
- target_accepted_per_variant: 96
- planner_pairs: 128

目的：得到 coverage-vs-FPR curve，判断 full CTS 是否只是 q_dist 过保守。

## Go 条件

进入 Phase 3 的最低条件：

1. pointwise rollout FPR 仍明显高；
2. full CTS accepted shortcut FPR 显著低于 pointwise；
3. full CTS accepted_rate / shortcut_used_rate 不是接近 0；
4. planner-with-fallback overall success 不低于 direct，且 long-horizon bucket 更好；
5. arrival_dist_knn_feature / tube_violation 与 failure 有相关性；
6. search audit 能解释 b_search=0 是否合理。

## No-Go / 重构条件

如果出现以下任一情况，应暂停 CTS 主线：

1. full CTS FPR 没有显著低于 pointwise；
2. full CTS 只能靠极低 coverage 取胜；
3. tube violation 修正后仍与失败无关；
4. low-level miss-z 是主要失败来源，且 CTS 无法降低 miss-z；
5. search residual 明显非零，但当前 b_search 仍为 0 且不能改善 selection；
6. fallback planner overall success 弱于 direct。
