#!/usr/bin/env python3
"""Rollout shortcut-FPR diagnostic for CTS on D4RL-style GCRL environments.

This script is intentionally diagnostic, not a training runner.  It reuses an already-trained
CTS distance ensemble and GCBC low-level policy.  For each validation same-trajectory pair (s, g),
it selects the best candidate z according to each shortcut-cost variant, accepts the shortcut only
if the predicted cost improves over the observed direct path length, and then executes:

    s --pi(.|z)--> arrival x --pi(.|g)--> final state

The main metric is rollout/VARIANT/fpr = P(fail | accepted shortcut).

It attempts to set the simulator state to a dataset observation before each shortcut rollout.  This
works for common D4RL MuJoCo Maze2D/AntMaze wrappers that expose set_state or set_xy.  If state
setting fails and --require_set_state is passed, the script aborts; otherwise it reports the failure
rate and skips those samples.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cts.calibration import CalibrationState
from cts.config import load_config
from cts.core import cts_shortcut_cost
from cts.data import D4RLGCRLDataset
from cts.evaluate import EnvGoalAdapter
from cts.knn import RepresentationKNNIndex, choose_subset
from cts.models import GoalBCPolicy, TemporalDistanceEnsemble
from cts.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("CTS rollout shortcut-FPR diagnostic")
    p.add_argument("--config", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--distance_ckpt", required=True)
    p.add_argument("--bc_ckpt", required=True)
    p.add_argument("--calibration_npz", default=None)
    p.add_argument("--out", required=True)

    p.add_argument("--diag_split", choices=["val", "cal", "train"], default="val")
    p.add_argument("--candidate_pool_split", choices=["train", "val", "all"], default="train")
    p.add_argument("--num_pairs", type=int, default=128, help="Number of validation (s,g) pairs to try per variant.")
    p.add_argument("--max_accepted_per_variant", type=int, default=64, help="Stop a variant once this many accepted shortcuts are rolled out.")
    p.add_argument("--candidate_M", type=int, default=None)
    p.add_argument("--variants", type=str, default="direct,pointwise,tube,calibrated_pointwise,full")
    p.add_argument("--max_pair_horizon", type=int, default=None)

    p.add_argument("--leg1_steps", type=int, default=50, help="Max low-level steps for s->z.")
    p.add_argument("--leg2_steps", type=int, default=250, help="Max low-level steps for arrival->g.")
    p.add_argument("--success_threshold", type=float, default=None)
    p.add_argument("--subgoal_threshold", type=float, default=None)
    p.add_argument("--min_improvement", type=float, default=0.0, help="Require cost + margin < observed direct path length.")
    p.add_argument("--horizon_buckets", type=str, default="0,50,100,200,500,1000000")

    p.add_argument("--require_set_state", action="store_true")
    p.add_argument("--deterministic_pair_order", action="store_true")
    p.add_argument("--arrival_ref_max", type=int, default=None)
    p.add_argument("--candidate_pool_max", type=int, default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def parse_variants(x: str) -> List[str]:
    return [v.strip() for v in x.split(",") if v.strip()]


def parse_buckets(x: str) -> List[float]:
    vals = [float(v.strip()) for v in x.split(",") if v.strip()]
    if len(vals) < 2:
        return [0.0, 50.0, 100.0, 200.0, 500.0, 1e9]
    return vals


def make_distance(cfg: Dict[str, Any], obs_dim: int, device: torch.device | str) -> TemporalDistanceEnsemble:
    return TemporalDistanceEnsemble(
        obs_dim=obs_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        ensemble_size=int(cfg["model"].get("ensemble_size", 3)),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    ).to(device)


def load_distance(path: str | Path, cfg: Dict[str, Any], obs_dim: int, device: torch.device | str) -> Tuple[TemporalDistanceEnsemble, CalibrationState]:
    model = make_distance(cfg, obs_dim, device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("target_model", ckpt.get("model")))
    model.eval()
    cal = ckpt.get("calibration", None)
    if cal is None:
        calib = CalibrationState.zeros(model.ensemble_size, float(cfg["cts"].get("confidence_delta", 0.1)))
    else:
        calib = CalibrationState(
            q_dist=np.asarray(cal["q_dist"], dtype=np.float32),
            q_comp=float(cal["q_comp"]),
            b_search=float(cal["b_search"]),
            delta=float(cal.get("delta", cfg["cts"].get("confidence_delta", 0.1))),
        )
    return model, calib


def load_policy(path: str | Path, cfg: Dict[str, Any], obs_dim: int, action_dim: int, device: torch.device | str) -> GoalBCPolicy:
    policy = GoalBCPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
        tanh_output=True,
    ).to(device)
    ckpt = torch.load(path, map_location=device)
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    return policy


def unwrap_chain(env: Any) -> List[Any]:
    objs: List[Any] = []
    cur = env
    for _ in range(30):
        if any(cur is obj for obj in objs):
            break
        objs.append(cur)
        if hasattr(cur, "env"):
            cur = cur.env
        elif hasattr(cur, "wrapped_env"):
            cur = cur.wrapped_env
        else:
            break
    try:
        unwrapped = env.unwrapped
        if not any(unwrapped is obj for obj in objs):
            objs.append(unwrapped)
    except Exception:
        pass
    return objs


def infer_qpos_qvel_from_env(obj: Any, obs_raw: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    obs_raw = np.asarray(obs_raw, dtype=np.float64)
    sim = getattr(obj, "sim", None)
    model = getattr(sim, "model", None) if sim is not None else getattr(obj, "model", None)
    nq = int(getattr(model, "nq", 0) or 0) if model is not None else 0
    nv = int(getattr(model, "nv", 0) or 0) if model is not None else 0
    if nq > 0 and nv > 0 and obs_raw.size >= nq + nv:
        return obs_raw[:nq].copy(), obs_raw[nq:nq + nv].copy()
    # Maze2D often has obs=[x,y,vx,vy].  Some wrappers expose set_state(qpos, qvel)
    # with qpos=[x,y] and qvel=[vx,vy].
    if obs_raw.size >= 4:
        return obs_raw[:2].copy(), obs_raw[2:4].copy()
    if obs_raw.size >= 2:
        return obs_raw[:2].copy(), np.zeros(2, dtype=np.float64)
    return None


def set_env_to_observation(env: Any, obs_raw: np.ndarray) -> bool:
    obs_raw = np.asarray(obs_raw, dtype=np.float32)
    ok = False
    for obj in unwrap_chain(env):
        # Direct XY setters for maze-like envs.
        for method in ["set_xy", "set_pos", "set_position"]:
            if hasattr(obj, method) and obs_raw.size >= 2:
                try:
                    getattr(obj, method)(obs_raw[:2].copy())
                    ok = True
                except Exception:
                    pass
        # MuJoCo-style state setter.
        if hasattr(obj, "set_state"):
            q = infer_qpos_qvel_from_env(obj, obs_raw)
            if q is not None:
                try:
                    obj.set_state(q[0], q[1])
                    ok = True
                except Exception:
                    pass
        # Common mutable fields.  These do not always exist but are harmless attempts.
        for attr in ["_xy", "xy", "pos", "position"]:
            if hasattr(obj, attr) and obs_raw.size >= 2:
                try:
                    setattr(obj, attr, obs_raw[:2].copy())
                    ok = True
                except Exception:
                    pass
        # Force simulator forward after state mutation.
        sim = getattr(obj, "sim", None)
        if ok and sim is not None and hasattr(sim, "forward"):
            try:
                sim.forward()
            except Exception:
                pass
    return bool(ok)


def get_obs_from_env(env: Any, fallback_raw: np.ndarray) -> np.ndarray:
    for obj in unwrap_chain(env):
        if hasattr(obj, "_get_obs"):
            try:
                return np.asarray(obj._get_obs(), dtype=np.float32)
            except Exception:
                pass
        if hasattr(obj, "get_obs"):
            try:
                return np.asarray(obj.get_obs(), dtype=np.float32)
            except Exception:
                pass
    return np.asarray(fallback_raw, dtype=np.float32)


def goal_distance(obs_raw: np.ndarray, goal_raw: np.ndarray, goal_indices: Sequence[int]) -> float:
    gi = np.asarray(goal_indices, dtype=np.int64)
    return float(np.linalg.norm(np.asarray(obs_raw, dtype=np.float32)[gi] - np.asarray(goal_raw, dtype=np.float32)[gi]))


def feature_distance_norm(a_norm: np.ndarray, b_norm: np.ndarray, feature_indices: Optional[Sequence[int]]) -> float:
    if feature_indices is None:
        return float(np.linalg.norm(a_norm - b_norm))
    idx = np.asarray(feature_indices, dtype=np.int64)
    return float(np.linalg.norm(a_norm[idx] - b_norm[idx]))


@torch.no_grad()
def act_policy(policy: GoalBCPolicy, dataset: D4RLGCRLDataset, obs_raw: np.ndarray, goal_norm: np.ndarray,
               device: torch.device | str) -> np.ndarray:
    obs_norm = dataset.normalizer.transform(np.asarray(obs_raw, dtype=np.float32)[None])[0]
    obs_t = torch.as_tensor(obs_norm[None], dtype=torch.float32, device=device)
    goal_t = torch.as_tensor(goal_norm[None], dtype=torch.float32, device=device)
    action = policy.act(obs_t, goal_t).squeeze(0).detach().cpu().numpy()
    return np.clip(action, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def select_shortcut_variant(variant: str, batch: Dict[str, np.ndarray], row: int, ensemble: TemporalDistanceEnsemble,
                            knn_index: RepresentationKNNIndex, calib: CalibrationState, cfg: Dict[str, Any],
                            device: torch.device | str, rng: np.random.Generator, M: int,
                            min_improvement: float) -> Dict[str, Any]:
    s = batch["states"][row:row + 1]
    g = batch["goals"][row:row + 1]
    target = float(batch["targets"][row])
    if variant == "direct":
        return {
            "variant": variant,
            "accepted": True,
            "accepted_shortcut": False,
            "cost": math.nan,
            "target": target,
            "z_norm": batch["goals"][row].copy(),
            "z_raw": batch.get("goals_raw", None)[row].copy() if "goals_raw" in batch else None,
            "candidate_local": -1,
            "fallback": True,
        }
    cand = knn_index.sample_candidate_local_indices(1, M, rng)
    costs, aux = cts_shortcut_cost(
        s, g, cand, ensemble, knn_index, calib.q_dist, calib.q_comp, calib.b_search,
        cfg, device=device, variant=variant, chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)),
    )
    costs_np = costs.detach().cpu().numpy()[0]
    if not np.isfinite(costs_np).any():
        return {"variant": variant, "accepted": False, "accepted_shortcut": False, "cost": math.inf, "target": target, "fallback": True}
    j = int(np.nanargmin(costs_np))
    cost = float(costs_np[j])
    accepted = bool(cost + float(min_improvement) < target)
    local = int(cand[0, j])
    z_norm = knn_index.get_candidate_states(np.asarray([local], dtype=np.int64))[0]
    z_raw = knn_index.get_candidate_states_raw(np.asarray([local], dtype=np.int64))[0]
    global_idx = int(knn_index.global_indices_from_local(np.asarray([local], dtype=np.int64))[0])
    return {
        "variant": variant,
        "accepted": accepted,
        "accepted_shortcut": accepted,
        "cost": cost,
        "target": target,
        "z_norm": z_norm.astype(np.float32),
        "z_raw": z_raw.astype(np.float32),
        "candidate_local": local,
        "candidate_global": global_idx,
        "candidate_ep": int(getattr(batch.get("dataset", None), "flat_ep", np.asarray([-1]))[global_idx]) if False else -1,
        "fallback": False,
    }


def rollout_two_leg(env: Any, adapter: EnvGoalAdapter, dataset: D4RLGCRLDataset, policy: GoalBCPolicy,
                    s_raw: np.ndarray, z_norm: np.ndarray, z_raw: np.ndarray, g_norm: np.ndarray, g_raw: np.ndarray,
                    device: torch.device | str, leg1_steps: int, leg2_steps: int,
                    success_threshold: float, subgoal_threshold: float, feature_indices: Optional[Sequence[int]],
                    tube_radius: float, require_set_state: bool) -> Dict[str, Any]:
    adapter.reset()
    set_ok = set_env_to_observation(env, s_raw)
    if require_set_state and not set_ok:
        raise RuntimeError("Could not set env to dataset observation. Try without --require_set_state or implement env-specific setter.")
    if not set_ok:
        return {"set_state_ok": False, "skipped": True}
    adapter.set_goal(g_raw)
    obs_raw = get_obs_from_env(env, s_raw)

    # Leg 1: track z.
    reached_z = False
    info: Dict[str, Any] = {}
    reward = 0.0
    for t1 in range(int(leg1_steps)):
        if goal_distance(obs_raw, z_raw, adapter.goal_indices) <= subgoal_threshold:
            reached_z = True
            break
        action = act_policy(policy, dataset, obs_raw, z_norm, device)
        obs_raw, reward, done, info = adapter.step(action)
        obs_raw = np.asarray(obs_raw, dtype=np.float32)
        if goal_distance(obs_raw, z_raw, adapter.goal_indices) <= subgoal_threshold:
            reached_z = True
            break
    arrival_raw = np.asarray(obs_raw, dtype=np.float32).copy()
    arrival_norm = dataset.normalizer.transform(arrival_raw[None])[0]
    arrival_dist_to_z_goal = goal_distance(arrival_raw, z_raw, adapter.goal_indices)
    arrival_dist_feature = feature_distance_norm(arrival_norm, z_norm, feature_indices)
    tube_violation = bool(arrival_dist_feature > float(tube_radius)) if np.isfinite(tube_radius) else False

    # Leg 2: track final g.
    success = bool(adapter.success(obs_raw, g_raw, reward=reward, info=info))
    t2_used = 0
    for t2 in range(int(leg2_steps)):
        if success:
            break
        action = act_policy(policy, dataset, obs_raw, g_norm, device)
        obs_raw, reward, done, info = adapter.step(action)
        obs_raw = np.asarray(obs_raw, dtype=np.float32)
        t2_used = t2 + 1
        success = bool(adapter.success(obs_raw, g_raw, reward=reward, info=info))
        if success:
            break

    final_dist = goal_distance(obs_raw, g_raw, adapter.goal_indices)
    return {
        "set_state_ok": True,
        "skipped": False,
        "success": bool(success),
        "fail": bool(not success),
        "reached_z": bool(reached_z),
        "leg1_steps_used": int(min(leg1_steps, t1 + 1 if 't1' in locals() else 0)),
        "leg2_steps_used": int(t2_used),
        "arrival_dist_to_z_goal": float(arrival_dist_to_z_goal),
        "arrival_dist_feature": float(arrival_dist_feature),
        "tube_violation": bool(tube_violation),
        "final_goal_dist": float(final_dist),
    }


def sample_pair_batch_with_raw(dataset: D4RLGCRLDataset, episode_ids: Sequence[int], batch_size: int, max_horizon: int,
                               rng: np.random.Generator) -> Dict[str, np.ndarray]:
    batch = dataset.sample_mc_pairs(episode_ids, batch_size, max_horizon, rng, with_meta=True)
    ep = batch["ep"].astype(np.int64)
    i = batch["i"].astype(np.int64)
    j = batch["j"].astype(np.int64)
    s_flat = dataset.episode_time_to_flat(ep, i)
    g_flat = dataset.episode_time_to_flat(ep, j)
    batch["states_raw"] = dataset.flat_states_raw[s_flat].astype(np.float32)
    batch["goals_raw"] = dataset.flat_states_raw[g_flat].astype(np.float32)
    return batch


def bucket_name(value: float, buckets: Sequence[float]) -> str:
    for a, b in zip(buckets[:-1], buckets[1:]):
        if value >= a and value < b:
            return f"[{int(a)},{int(b)})"
    return f">={int(buckets[-1])}"


def summarise(records: List[Dict[str, Any]], variants: Sequence[str], buckets: Sequence[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for v in variants:
        vr = [r for r in records if r.get("variant") == v]
        accepted = [r for r in vr if r.get("accepted", False)]
        rolled = [r for r in accepted if not r.get("skipped", False)]
        out[f"rollout/{v}/pairs_considered"] = float(len(vr))
        out[f"rollout/{v}/accepted"] = float(len(accepted))
        out[f"rollout/{v}/rolled"] = float(len(rolled))
        out[f"rollout/{v}/accepted_rate"] = float(len(accepted) / max(1, len(vr)))
        out[f"rollout/{v}/skip_rate_given_accepted"] = float(sum(1 for r in accepted if r.get("skipped", False)) / max(1, len(accepted)))
        if rolled:
            success = np.asarray([float(r.get("success", False)) for r in rolled], dtype=np.float32)
            fail = 1.0 - success
            out[f"rollout/{v}/success_given_accepted"] = float(success.mean())
            out[f"rollout/{v}/fpr"] = float(fail.mean())
            out[f"rollout/{v}/reached_z_rate"] = float(np.mean([float(r.get("reached_z", False)) for r in rolled]))
            out[f"rollout/{v}/tube_violation_rate"] = float(np.mean([float(r.get("tube_violation", False)) for r in rolled]))
            out[f"rollout/{v}/arrival_dist_to_z_goal_mean"] = float(np.mean([r.get("arrival_dist_to_z_goal", math.nan) for r in rolled]))
            out[f"rollout/{v}/arrival_dist_feature_mean"] = float(np.mean([r.get("arrival_dist_feature", math.nan) for r in rolled]))
            out[f"rollout/{v}/final_goal_dist_mean"] = float(np.mean([r.get("final_goal_dist", math.nan) for r in rolled]))
        else:
            for key in ["success_given_accepted", "fpr", "reached_z_rate", "tube_violation_rate", "arrival_dist_to_z_goal_mean", "arrival_dist_feature_mean", "final_goal_dist_mean"]:
                out[f"rollout/{v}/{key}"] = math.nan
        for a, b in zip(buckets[:-1], buckets[1:]):
            name = f"[{int(a)},{int(b)})"
            br = [r for r in rolled if r.get("target", -1) >= a and r.get("target", -1) < b]
            out[f"rollout/{v}/bucket_{name}/rolled"] = float(len(br))
            if br:
                out[f"rollout/{v}/bucket_{name}/fpr"] = float(np.mean([1.0 - float(r.get("success", False)) for r in br]))
                out[f"rollout/{v}/bucket_{name}/success"] = float(np.mean([float(r.get("success", False)) for r in br]))
            else:
                out[f"rollout/{v}/bucket_{name}/fpr"] = math.nan
                out[f"rollout/{v}/bucket_{name}/success"] = math.nan
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg["env_name"] = args.env
    cfg["seed"] = int(args.seed)
    set_seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(int(args.seed) + 70707)
    variants = parse_variants(args.variants)
    buckets = parse_buckets(args.horizon_buckets)

    dataset, env = D4RLGCRLDataset.from_d4rl(
        args.env,
        normalize_obs=bool(cfg["data"].get("normalize_obs", True)),
        max_trajectories=cfg["data"].get("max_trajectories", None),
    )
    train_ids, cal_ids, val_ids = dataset.split_trajectory_ids(
        float(cfg["data"].get("calibration_split", 0.1)),
        float(cfg["data"].get("validation_split", 0.1)),
        int(args.seed),
    )
    diag_ids = {"train": train_ids, "cal": cal_ids, "val": val_ids}[args.diag_split]
    pool_ids = np.arange(len(dataset.trajectories), dtype=np.int32) if args.candidate_pool_split == "all" else {"train": train_ids, "val": val_ids}[args.candidate_pool_split]

    model, calib = load_distance(args.distance_ckpt, cfg, dataset.obs_dim, device)
    if args.calibration_npz:
        calib = CalibrationState.load(args.calibration_npz)
    policy = load_policy(args.bc_ckpt, cfg, dataset.obs_dim, dataset.action_dim, device)

    pool_flat = dataset.flat_indices_for_episodes(pool_ids)
    if args.candidate_pool_max is not None and len(pool_flat) > args.candidate_pool_max:
        pool_flat = choose_subset(pool_flat, int(args.candidate_pool_max), rng)
    ref_max = args.arrival_ref_max if args.arrival_ref_max is not None else int(cfg["knn"].get("arrival_ref_size", 200000))
    ref_idx = choose_subset(pool_flat, ref_max, rng)
    knn_index = RepresentationKNNIndex(
        states=dataset.flat_states,
        states_raw=dataset.flat_states_raw,
        candidate_indices=pool_flat,
        ref_indices=ref_idx,
        feature_indices=cfg["knn"].get("feature_indices", None),
        arrival_neighbor_k=int(cfg["knn"].get("arrival_neighbor_k", 32)),
        arrival_min_support=int(cfg["knn"].get("arrival_min_support", 8)),
        arrival_radius_quantile=float(cfg["knn"].get("arrival_radius_quantile", 0.95)),
        backend=str(cfg["knn"].get("backend", "auto")),
        chunk_size=int(cfg["knn"].get("chunk_size", 4096)),
        cache_path=None,
    )

    M = int(args.candidate_M or cfg["cts"].get("candidate_num_M_eval", 128))
    max_h = int(args.max_pair_horizon or cfg["distance_train"].get("max_pair_horizon", 1000))
    success_threshold = float(args.success_threshold if args.success_threshold is not None else cfg.get("rollout", {}).get("success_threshold", 0.5))
    subgoal_threshold = float(args.subgoal_threshold if args.subgoal_threshold is not None else success_threshold)
    adapter = EnvGoalAdapter(env, cfg["data"].get("goal_indices", [0, 1]), success_threshold)

    records: List[Dict[str, Any]] = []
    accepted_counts = {v: 0 for v in variants}
    considered_counts = {v: 0 for v in variants}
    start_time = time.time()

    # Use small batches for selection, then roll out one accepted item at a time.
    while min(considered_counts.values()) < int(args.num_pairs):
        batch = sample_pair_batch_with_raw(dataset, diag_ids, batch_size=1, max_horizon=max_h, rng=rng)
        for v in variants:
            if considered_counts[v] >= int(args.num_pairs):
                continue
            if accepted_counts[v] >= int(args.max_accepted_per_variant):
                considered_counts[v] += 1
                continue
            considered_counts[v] += 1
            selection = select_shortcut_variant(
                v, batch, 0, model, knn_index, calib, cfg, device, rng, M, float(args.min_improvement),
            )
            rec: Dict[str, Any] = {
                "variant": v,
                "seed": int(args.seed),
                "env_name": args.env,
                "ep": int(batch["ep"][0]),
                "i": int(batch["i"][0]),
                "j": int(batch["j"][0]),
                "target": float(batch["targets"][0]),
                "bucket": bucket_name(float(batch["targets"][0]), buckets),
                "accepted": bool(selection.get("accepted", False)),
                "accepted_shortcut": bool(selection.get("accepted_shortcut", False)),
                "predicted_cost": float(selection.get("cost", math.nan)),
                "fallback": bool(selection.get("fallback", False)),
            }
            if not selection.get("accepted", False):
                records.append(rec)
                continue
            accepted_counts[v] += 1
            if v == "direct":
                z_norm = batch["goals"][0]
                z_raw = batch["goals_raw"][0]
            else:
                z_norm = np.asarray(selection["z_norm"], dtype=np.float32)
                z_raw = np.asarray(selection["z_raw"], dtype=np.float32)
            try:
                roll = rollout_two_leg(
                    env=env,
                    adapter=adapter,
                    dataset=dataset,
                    policy=policy,
                    s_raw=batch["states_raw"][0],
                    z_norm=z_norm,
                    z_raw=z_raw,
                    g_norm=batch["goals"][0],
                    g_raw=batch["goals_raw"][0],
                    device=device,
                    leg1_steps=int(args.leg1_steps) if v != "direct" else 0,
                    leg2_steps=int(args.leg2_steps),
                    success_threshold=success_threshold,
                    subgoal_threshold=subgoal_threshold,
                    feature_indices=cfg["knn"].get("feature_indices", None),
                    tube_radius=float(knn_index.radius),
                    require_set_state=bool(args.require_set_state),
                )
                rec.update(roll)
            except Exception as e:
                rec.update({"skipped": True, "set_state_ok": False, "error": repr(e)})
                if args.require_set_state:
                    raise
            records.append(rec)
            if args.verbose:
                print(json.dumps(rec, sort_keys=True), flush=True)
        if all(considered_counts[v] >= int(args.num_pairs) or accepted_counts[v] >= int(args.max_accepted_per_variant) for v in variants):
            break

    summary = summarise(records, variants, buckets)
    summary.update({
        "env_name": args.env,
        "seed": int(args.seed),
        "device": str(device),
        "diag_split": args.diag_split,
        "candidate_pool_split": args.candidate_pool_split,
        "num_records": int(len(records)),
        "num_candidate_states": int(len(pool_flat)),
        "num_ref_states": int(len(ref_idx)),
        "candidate_M": int(M),
        "leg1_steps": int(args.leg1_steps),
        "leg2_steps": int(args.leg2_steps),
        "success_threshold": float(success_threshold),
        "subgoal_threshold": float(subgoal_threshold),
        "tube_radius": float(knn_index.radius),
        "q_dist_mean": float(np.mean(calib.q_dist)),
        "q_dist": [float(x) for x in calib.q_dist],
        "q_comp": float(calib.q_comp),
        "b_search": float(calib.b_search),
        "elapsed_sec": float(time.time() - start_time),
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
