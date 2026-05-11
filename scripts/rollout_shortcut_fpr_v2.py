#!/usr/bin/env python3
"""CTS Phase-2B rollout diagnostics.

What this fixes compared with the previous rollout_shortcut_fpr.py:

1. Arrival-tube violation is measured in the SAME standardized feature space used by
   RepresentationKNNIndex.  The old diagnostic compared normalized-state distance against a
   standardized kNN radius, which made tube_violation_rate meaningless.
2. Accepted-shortcut FPR and planner-with-fallback success are separated.
   - accepted-only: estimates P(fail | shortcut accepted)
   - planner-fallback: estimates practical planner utility when rejected pairs use direct goal BC
3. Failure decomposition is logged: reached_z_success, reached_z_final_fail,
   missed_z_success, missed_z_final_fail.
4. Calibration-scale sensitivity is supported without retraining.  This is a diagnostic knob, not
   a per-task tuned hyperparameter.

The script intentionally reuses the existing CTS package produced in the first code drop.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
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


# ------------------------------- CLI ---------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("CTS Phase-2B rollout shortcut-FPR + fallback planner diagnostic")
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
    p.add_argument("--candidate_pool_max", type=int, default=None)
    p.add_argument("--arrival_ref_max", type=int, default=None)

    p.add_argument("--variants", type=str, default="direct,pointwise,tube,calibrated_pointwise,full")
    p.add_argument("--planner_variants", type=str, default="direct,pointwise,full")
    p.add_argument("--candidate_M", type=int, default=None)
    p.add_argument("--num_pairs", type=int, default=2048,
                   help="Max considered pairs per variant for accepted-shortcut diagnostic.")
    p.add_argument("--target_accepted_per_variant", type=int, default=128,
                   help="Stop accepted-only rollout for a variant after this many accepted rollouts.")
    p.add_argument("--planner_pairs", type=int, default=256,
                   help="Fixed pairs per variant for planner-with-fallback evaluation. 0 disables it.")
    p.add_argument("--max_pair_horizon", type=int, default=None)

    p.add_argument("--leg1_steps", type=int, default=50)
    p.add_argument("--leg2_steps", type=int, default=250)
    p.add_argument("--success_threshold", type=float, default=None)
    p.add_argument("--subgoal_threshold", type=float, default=None)
    p.add_argument("--min_improvement", type=float, default=0.0,
                   help="Accept shortcut if predicted_cost + margin < observed same-trajectory target.")
    p.add_argument("--horizon_buckets", type=str, default="0,50,100,200,500,1000000")

    # Diagnostic sensitivity.  Do not treat these as tuned final hyperparameters.
    p.add_argument("--qdist_scale", type=float, default=1.0)
    p.add_argument("--qcomp_scale", type=float, default=1.0)
    p.add_argument("--bsearch_scale", type=float, default=1.0)

    p.add_argument("--require_set_state", action="store_true")
    p.add_argument("--deterministic_pair_order", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def parse_csv(x: str) -> List[str]:
    return [v.strip() for v in str(x).split(",") if v.strip()]


def parse_buckets(x: str) -> List[float]:
    vals = [float(v.strip()) for v in str(x).split(",") if v.strip()]
    if len(vals) < 2:
        return [0.0, 50.0, 100.0, 200.0, 500.0, 1e9]
    return vals


# ------------------------------- Loading -----------------------------------


def make_distance(cfg: Dict[str, Any], obs_dim: int, device: torch.device | str) -> TemporalDistanceEnsemble:
    return TemporalDistanceEnsemble(
        obs_dim=obs_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        ensemble_size=int(cfg["model"].get("ensemble_size", 3)),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    ).to(device)


def load_distance(path: str | Path, cfg: Dict[str, Any], obs_dim: int,
                  device: torch.device | str) -> Tuple[TemporalDistanceEnsemble, CalibrationState]:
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


def scale_calibration(cal: CalibrationState, qdist_scale: float, qcomp_scale: float, bsearch_scale: float) -> CalibrationState:
    return CalibrationState(
        q_dist=np.asarray(cal.q_dist, dtype=np.float32) * float(qdist_scale),
        q_comp=float(cal.q_comp) * float(qcomp_scale),
        b_search=float(cal.b_search) * float(bsearch_scale),
        delta=float(cal.delta),
    )


def load_policy(path: str | Path, cfg: Dict[str, Any], obs_dim: int, action_dim: int,
                device: torch.device | str) -> GoalBCPolicy:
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


# ------------------------------- Env setters --------------------------------


def unwrap_chain(env: Any) -> List[Any]:
    objs: List[Any] = []
    cur = env
    for _ in range(40):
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
    # Maze2D commonly exposes obs=[x,y,vx,vy].
    if obs_raw.size >= 4:
        return obs_raw[:2].copy(), obs_raw[2:4].copy()
    if obs_raw.size >= 2:
        return obs_raw[:2].copy(), np.zeros(2, dtype=np.float64)
    return None


def set_env_to_observation(env: Any, obs_raw: np.ndarray) -> bool:
    obs_raw = np.asarray(obs_raw, dtype=np.float32)
    ok = False
    for obj in unwrap_chain(env):
        for method in ["set_xy", "set_pos", "set_position"]:
            if hasattr(obj, method) and obs_raw.size >= 2:
                try:
                    getattr(obj, method)(obs_raw[:2].copy())
                    ok = True
                except Exception:
                    pass
        if hasattr(obj, "set_state"):
            q = infer_qpos_qvel_from_env(obj, obs_raw)
            if q is not None:
                try:
                    obj.set_state(q[0], q[1])
                    ok = True
                except Exception:
                    pass
        for attr in ["_xy", "xy", "pos", "position"]:
            if hasattr(obj, attr) and obs_raw.size >= 2:
                try:
                    setattr(obj, attr, obs_raw[:2].copy())
                    ok = True
                except Exception:
                    pass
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


# ------------------------------- Metrics ------------------------------------


def goal_distance(obs_raw: np.ndarray, goal_raw: np.ndarray, goal_indices: Sequence[int]) -> float:
    gi = np.asarray(goal_indices, dtype=np.int64)
    return float(np.linalg.norm(np.asarray(obs_raw, dtype=np.float32)[gi] - np.asarray(goal_raw, dtype=np.float32)[gi]))


def standardized_knn_feature_distance(knn_index: RepresentationKNNIndex, a_norm: np.ndarray, b_norm: np.ndarray) -> float:
    """Distance in the exact feature space used to compute knn_index.radius.

    RepresentationKNNIndex fits feat_mean/feat_std on _features(states[ref_indices]) and then
    computes Euclidean distances after standardization.  Tube violation must use the same mapping.
    """
    a = np.asarray(a_norm, dtype=np.float32).reshape(1, -1)
    b = np.asarray(b_norm, dtype=np.float32).reshape(1, -1)
    try:
        feat = knn_index._features(np.concatenate([a, b], axis=0))  # pylint: disable=protected-access
        feat_std = knn_index._standardize(feat)  # pylint: disable=protected-access
    except Exception:
        idx = getattr(knn_index, "feature_indices", None)
        if idx is not None:
            idx = np.asarray(idx, dtype=np.int64)
            a = a[:, idx]
            b = b[:, idx]
        mean = getattr(knn_index, "feat_mean", np.zeros_like(a))
        std = getattr(knn_index, "feat_std", np.ones_like(a))
        feat_std = np.concatenate([(a - mean) / std, (b - mean) / std], axis=0).astype(np.float32)
    return float(np.linalg.norm(feat_std[0] - feat_std[1]))


def normalized_feature_distance(knn_index: RepresentationKNNIndex, a_norm: np.ndarray, b_norm: np.ndarray) -> float:
    idx = getattr(knn_index, "feature_indices", None)
    a = np.asarray(a_norm, dtype=np.float32)
    b = np.asarray(b_norm, dtype=np.float32)
    if idx is not None:
        idx = np.asarray(idx, dtype=np.int64)
        a = a[idx]
        b = b[idx]
    return float(np.linalg.norm(a - b))


def candidate_support_distance(knn_index: RepresentationKNNIndex, local_idx: int) -> float:
    if local_idx < 0:
        return math.nan
    support_col = max(0, min(int(knn_index.arrival_min_support) - 1, int(knn_index.arrival_neighbor_k) - 1))
    return float(knn_index.tube_distances[int(local_idx), support_col])


def failure_type(success: bool, reached_z: bool, accepted_shortcut: bool) -> str:
    if not accepted_shortcut:
        return "direct_success" if success else "direct_fail"
    if reached_z and success:
        return "reached_z_success"
    if reached_z and not success:
        return "reached_z_final_fail"
    if (not reached_z) and success:
        return "missed_z_success"
    return "missed_z_final_fail"


def bucket_name(value: float, buckets: Sequence[float]) -> str:
    for a, b in zip(buckets[:-1], buckets[1:]):
        if value >= a and value < b:
            return f"[{int(a)},{int(b)})"
    return f">={int(buckets[-1])}"


# ------------------------------- Policy / selection -------------------------


@torch.no_grad()
def act_policy(policy: GoalBCPolicy, dataset: D4RLGCRLDataset, obs_raw: np.ndarray, goal_norm: np.ndarray,
               device: torch.device | str) -> np.ndarray:
    obs_norm = dataset.normalizer.transform(np.asarray(obs_raw, dtype=np.float32)[None])[0]
    obs_t = torch.as_tensor(obs_norm[None], dtype=torch.float32, device=device)
    goal_t = torch.as_tensor(goal_norm[None], dtype=torch.float32, device=device)
    action = policy.act(obs_t, goal_t).squeeze(0).detach().cpu().numpy()
    return np.clip(action, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def select_shortcut_variant(variant: str, batch: Dict[str, np.ndarray], row: int,
                            ensemble: TemporalDistanceEnsemble, knn_index: RepresentationKNNIndex,
                            calib: CalibrationState, cfg: Dict[str, Any], device: torch.device | str,
                            rng: np.random.Generator, M: int, min_improvement: float) -> Dict[str, Any]:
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
            "z_raw": batch["goals_raw"][row].copy(),
            "candidate_local": -1,
            "candidate_global": -1,
            "fallback": True,
            "finite_candidate_fraction": 1.0,
            "min_cost": math.nan,
        }
    cand = knn_index.sample_candidate_local_indices(1, M, rng)
    costs, aux = cts_shortcut_cost(
        s, g, cand, ensemble, knn_index, calib.q_dist, calib.q_comp, calib.b_search,
        cfg, device=device, variant=variant, chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)),
    )
    costs_np = costs.detach().cpu().numpy()[0]
    finite = np.isfinite(costs_np)
    if not finite.any():
        return {
            "variant": variant,
            "accepted": False,
            "accepted_shortcut": False,
            "cost": math.inf,
            "target": target,
            "fallback": True,
            "candidate_local": -1,
            "candidate_global": -1,
            "finite_candidate_fraction": 0.0,
            "support_fraction": float(aux["support_mask"].detach().float().mean().cpu().item()),
        }
    j = int(np.nanargmin(costs_np))
    cost = float(costs_np[j])
    accepted = bool(cost + float(min_improvement) < target)
    local = int(cand[0, j])
    z_norm = knn_index.get_candidate_states(np.asarray([local], dtype=np.int64))[0]
    z_raw = knn_index.get_candidate_states_raw(np.asarray([local], dtype=np.int64))[0]
    global_idx = int(knn_index.global_indices_from_local(np.asarray([local], dtype=np.int64))[0])
    U_s_z_np = aux["U_s_z"].detach().cpu().numpy()[0]
    cont_np = aux["cont"].detach().cpu().numpy()[0]
    support_np = aux["support_mask"].detach().cpu().numpy()[0]
    return {
        "variant": variant,
        "accepted": accepted,
        "accepted_shortcut": accepted,
        "cost": cost,
        "target": target,
        "cost_margin_target_minus_pred": float(target - cost),
        "z_norm": z_norm.astype(np.float32),
        "z_raw": z_raw.astype(np.float32),
        "candidate_local": local,
        "candidate_global": global_idx,
        "candidate_ep": int(getattr(knn_index, "flat_ep", np.asarray([-1]))[global_idx]) if False else -1,
        "fallback": False,
        "finite_candidate_fraction": float(finite.mean()),
        "support_fraction": float(np.asarray(support_np, dtype=np.float32).mean()),
        "selected_U_s_z": float(U_s_z_np[j]),
        "selected_cont": float(cont_np[j]),
        "selected_support": bool(support_np[j]),
        "candidate_support_distance": candidate_support_distance(knn_index, local),
    }


def rollout_two_leg(env: Any, adapter: EnvGoalAdapter, dataset: D4RLGCRLDataset, policy: GoalBCPolicy,
                    knn_index: RepresentationKNNIndex, s_raw: np.ndarray, z_norm: np.ndarray, z_raw: np.ndarray,
                    g_norm: np.ndarray, g_raw: np.ndarray, device: torch.device | str, leg1_steps: int,
                    leg2_steps: int, subgoal_threshold: float, require_set_state: bool,
                    accepted_shortcut: bool) -> Dict[str, Any]:
    adapter.reset()
    set_ok = set_env_to_observation(env, s_raw)
    if require_set_state and not set_ok:
        raise RuntimeError("Could not set env to dataset observation. Implement an env-specific setter or omit --require_set_state.")
    if not set_ok:
        return {"set_state_ok": False, "skipped": True}
    adapter.set_goal(g_raw)
    obs_raw = get_obs_from_env(env, s_raw)

    reached_z = False
    info: Dict[str, Any] = {}
    reward = 0.0
    t1_used = 0

    if int(leg1_steps) <= 0:
        reached_z = True
    else:
        for t1 in range(int(leg1_steps)):
            if goal_distance(obs_raw, z_raw, adapter.goal_indices) <= subgoal_threshold:
                reached_z = True
                break
            action = act_policy(policy, dataset, obs_raw, z_norm, device)
            obs_raw, reward, done, info = adapter.step(action)
            obs_raw = np.asarray(obs_raw, dtype=np.float32)
            t1_used = t1 + 1
            if goal_distance(obs_raw, z_raw, adapter.goal_indices) <= subgoal_threshold:
                reached_z = True
                break

    arrival_raw = np.asarray(obs_raw, dtype=np.float32).copy()
    arrival_norm = dataset.normalizer.transform(arrival_raw[None])[0]
    arrival_dist_to_z_goal = goal_distance(arrival_raw, z_raw, adapter.goal_indices)
    arrival_dist_knn_feature = standardized_knn_feature_distance(knn_index, arrival_norm, z_norm)
    arrival_dist_norm_feature = normalized_feature_distance(knn_index, arrival_norm, z_norm)
    tube_radius = float(getattr(knn_index, "radius", math.nan))
    tube_violation = bool(arrival_dist_knn_feature > tube_radius) if np.isfinite(tube_radius) and accepted_shortcut else False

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
    ft = failure_type(bool(success), bool(reached_z), bool(accepted_shortcut))
    exec_steps = int(t1_used + t2_used)
    return {
        "set_state_ok": True,
        "skipped": False,
        "success": bool(success),
        "fail": bool(not success),
        "reached_z": bool(reached_z),
        "failure_type": ft,
        "leg1_steps_used": int(t1_used),
        "leg2_steps_used": int(t2_used),
        "exec_steps_used": int(exec_steps),
        "arrival_dist_to_z_goal": float(arrival_dist_to_z_goal),
        "arrival_dist_knn_feature": float(arrival_dist_knn_feature),
        "arrival_dist_norm_feature": float(arrival_dist_norm_feature),
        "tube_radius": float(tube_radius),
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


# ------------------------------- Summaries ----------------------------------


def _mean(records: Sequence[Dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in records if key in r and r[key] is not None and np.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else math.nan


def _rate(records: Sequence[Dict[str, Any]], key: str) -> float:
    return float(np.mean([float(bool(r.get(key, False))) for r in records])) if records else math.nan


def summarize_accepted(records: List[Dict[str, Any]], variants: Sequence[str], buckets: Sequence[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for v in variants:
        vr = [r for r in records if r.get("variant") == v and r.get("phase") == "accepted_only"]
        accepted = [r for r in vr if r.get("accepted", False)]
        rolled = [r for r in accepted if not r.get("skipped", False)]
        shortcut_rolled = [r for r in rolled if r.get("accepted_shortcut", False)]
        out[f"accepted/{v}/pairs_considered"] = float(len(vr))
        out[f"accepted/{v}/accepted"] = float(len(accepted))
        out[f"accepted/{v}/rolled"] = float(len(rolled))
        out[f"accepted/{v}/accepted_rate"] = float(len(accepted) / max(1, len(vr)))
        out[f"accepted/{v}/skip_rate_given_accepted"] = float(sum(1 for r in accepted if r.get("skipped", False)) / max(1, len(accepted)))
        out[f"accepted/{v}/finite_candidate_fraction_mean"] = _mean(vr, "finite_candidate_fraction")
        out[f"accepted/{v}/support_fraction_mean"] = _mean(vr, "support_fraction")
        out[f"accepted/{v}/cost_margin_mean"] = _mean(accepted, "cost_margin_target_minus_pred")
        out[f"accepted/{v}/predicted_cost_mean"] = _mean(accepted, "predicted_cost")
        out[f"accepted/{v}/target_mean"] = _mean(accepted, "target")
        if rolled:
            out[f"accepted/{v}/success_given_accepted"] = _rate(rolled, "success")
            out[f"accepted/{v}/fpr"] = 1.0 - out[f"accepted/{v}/success_given_accepted"]
            out[f"accepted/{v}/reached_z_rate"] = _rate(rolled, "reached_z")
            out[f"accepted/{v}/tube_violation_rate"] = _rate(shortcut_rolled, "tube_violation") if shortcut_rolled else math.nan
            out[f"accepted/{v}/arrival_dist_to_z_goal_mean"] = _mean(rolled, "arrival_dist_to_z_goal")
            out[f"accepted/{v}/arrival_dist_knn_feature_mean"] = _mean(rolled, "arrival_dist_knn_feature")
            out[f"accepted/{v}/arrival_dist_norm_feature_mean"] = _mean(rolled, "arrival_dist_norm_feature")
            out[f"accepted/{v}/final_goal_dist_mean"] = _mean(rolled, "final_goal_dist")
            out[f"accepted/{v}/exec_steps_mean"] = _mean(rolled, "exec_steps_used")
            # Conservative shortcut calibration proxy.  For failed samples this uses exhausted budget.
            cal_err = []
            for r in shortcut_rolled:
                pc = float(r.get("predicted_cost", math.nan))
                ex = float(r.get("exec_steps_used", math.nan))
                if np.isfinite(pc) and np.isfinite(ex):
                    cal_err.append(max(0.0, ex - pc))
            out[f"accepted/{v}/shortcut_calibration_error_exec_steps_mean"] = float(np.mean(cal_err)) if cal_err else math.nan
            for ft in ["reached_z_success", "reached_z_final_fail", "missed_z_success", "missed_z_final_fail", "direct_success", "direct_fail"]:
                out[f"accepted/{v}/failure_type/{ft}"] = float(sum(1 for r in rolled if r.get("failure_type") == ft) / max(1, len(rolled)))
            for rz in [False, True]:
                rz_records = [r for r in shortcut_rolled if bool(r.get("reached_z", False)) == rz]
                out[f"accepted/{v}/success_given_reached_z_{int(rz)}"] = _rate(rz_records, "success") if rz_records else math.nan
            for tv in [False, True]:
                tv_records = [r for r in shortcut_rolled if bool(r.get("tube_violation", False)) == tv]
                out[f"accepted/{v}/success_given_tube_violation_{int(tv)}"] = _rate(tv_records, "success") if tv_records else math.nan
        else:
            for key in ["success_given_accepted", "fpr", "reached_z_rate", "tube_violation_rate", "arrival_dist_to_z_goal_mean",
                        "arrival_dist_knn_feature_mean", "arrival_dist_norm_feature_mean", "final_goal_dist_mean", "exec_steps_mean",
                        "shortcut_calibration_error_exec_steps_mean"]:
                out[f"accepted/{v}/{key}"] = math.nan
        for a, b in zip(buckets[:-1], buckets[1:]):
            name = f"[{int(a)},{int(b)})"
            br = [r for r in rolled if r.get("target", -1) >= a and r.get("target", -1) < b]
            out[f"accepted/{v}/bucket_{name}/rolled"] = float(len(br))
            out[f"accepted/{v}/bucket_{name}/success"] = _rate(br, "success") if br else math.nan
            out[f"accepted/{v}/bucket_{name}/fpr"] = 1.0 - out[f"accepted/{v}/bucket_{name}/success"] if br else math.nan
    return out


def summarize_planner(records: List[Dict[str, Any]], variants: Sequence[str], buckets: Sequence[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for v in variants:
        vr = [r for r in records if r.get("variant") == v and r.get("phase") == "planner_fallback"]
        rolled = [r for r in vr if not r.get("skipped", False)]
        used = [r for r in rolled if r.get("used_shortcut", False)]
        fallback = [r for r in rolled if not r.get("used_shortcut", False)]
        out[f"planner/{v}/pairs"] = float(len(vr))
        out[f"planner/{v}/rolled"] = float(len(rolled))
        out[f"planner/{v}/shortcut_used"] = float(len(used))
        out[f"planner/{v}/shortcut_used_rate"] = float(len(used) / max(1, len(rolled)))
        out[f"planner/{v}/overall_success"] = _rate(rolled, "success") if rolled else math.nan
        out[f"planner/{v}/overall_fpr"] = 1.0 - out[f"planner/{v}/overall_success"] if rolled else math.nan
        out[f"planner/{v}/success_shortcut_used"] = _rate(used, "success") if used else math.nan
        out[f"planner/{v}/fpr_shortcut_used"] = 1.0 - out[f"planner/{v}/success_shortcut_used"] if used else math.nan
        out[f"planner/{v}/success_fallback"] = _rate(fallback, "success") if fallback else math.nan
        out[f"planner/{v}/fallback_rate"] = float(len(fallback) / max(1, len(rolled)))
        out[f"planner/{v}/reached_z_rate_shortcut_used"] = _rate(used, "reached_z") if used else math.nan
        out[f"planner/{v}/tube_violation_rate_shortcut_used"] = _rate(used, "tube_violation") if used else math.nan
        out[f"planner/{v}/target_mean"] = _mean(rolled, "target")
        out[f"planner/{v}/final_goal_dist_mean"] = _mean(rolled, "final_goal_dist")
        for a, b in zip(buckets[:-1], buckets[1:]):
            name = f"[{int(a)},{int(b)})"
            br = [r for r in rolled if r.get("target", -1) >= a and r.get("target", -1) < b]
            out[f"planner/{v}/bucket_{name}/rolled"] = float(len(br))
            out[f"planner/{v}/bucket_{name}/success"] = _rate(br, "success") if br else math.nan
    return out


# ------------------------------- Main phases --------------------------------


def build_context(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    cfg["env_name"] = args.env
    cfg["seed"] = int(args.seed)
    set_seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(int(args.seed) + 170707)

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
    raw_calib = deepcopy(calib)
    calib = scale_calibration(calib, args.qdist_scale, args.qcomp_scale, args.bsearch_scale)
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
    success_threshold = float(args.success_threshold if args.success_threshold is not None else cfg.get("rollout", {}).get("success_threshold", 0.5))
    subgoal_threshold = float(args.subgoal_threshold if args.subgoal_threshold is not None else success_threshold)
    adapter = EnvGoalAdapter(env, cfg["data"].get("goal_indices", [0, 1]), success_threshold)
    return {
        "cfg": cfg,
        "device": device,
        "rng": rng,
        "dataset": dataset,
        "env": env,
        "diag_ids": diag_ids,
        "pool_flat": pool_flat,
        "ref_idx": ref_idx,
        "model": model,
        "policy": policy,
        "calib": calib,
        "raw_calib": raw_calib,
        "knn_index": knn_index,
        "adapter": adapter,
        "success_threshold": success_threshold,
        "subgoal_threshold": subgoal_threshold,
    }


def run_accepted_only(args: argparse.Namespace, ctx: Dict[str, Any], variants: Sequence[str], buckets: Sequence[float]) -> List[Dict[str, Any]]:
    dataset = ctx["dataset"]
    rng = ctx["rng"]
    cfg = ctx["cfg"]
    M = int(args.candidate_M or cfg["cts"].get("candidate_num_M_eval", 128))
    max_h = int(args.max_pair_horizon or cfg["distance_train"].get("max_pair_horizon", 1000))
    records: List[Dict[str, Any]] = []
    accepted_counts = {v: 0 for v in variants}
    considered_counts = {v: 0 for v in variants}
    target_acc = int(args.target_accepted_per_variant)
    max_pairs = int(args.num_pairs)

    while True:
        if all(considered_counts[v] >= max_pairs or accepted_counts[v] >= target_acc for v in variants):
            break
        batch = sample_pair_batch_with_raw(dataset, ctx["diag_ids"], batch_size=1, max_horizon=max_h, rng=rng)
        for v in variants:
            if considered_counts[v] >= max_pairs or accepted_counts[v] >= target_acc:
                continue
            considered_counts[v] += 1
            selection = select_shortcut_variant(
                v, batch, 0, ctx["model"], ctx["knn_index"], ctx["calib"], cfg, ctx["device"], rng, M, float(args.min_improvement)
            )
            rec: Dict[str, Any] = {
                "phase": "accepted_only",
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
                "used_shortcut": bool(selection.get("accepted_shortcut", False)),
                "predicted_cost": float(selection.get("cost", math.nan)),
                "fallback": bool(selection.get("fallback", False)),
                "candidate_local": int(selection.get("candidate_local", -1)),
                "candidate_global": int(selection.get("candidate_global", -1)),
                "finite_candidate_fraction": float(selection.get("finite_candidate_fraction", math.nan)),
                "support_fraction": float(selection.get("support_fraction", math.nan)),
                "cost_margin_target_minus_pred": float(selection.get("cost_margin_target_minus_pred", math.nan)),
                "selected_U_s_z": float(selection.get("selected_U_s_z", math.nan)),
                "selected_cont": float(selection.get("selected_cont", math.nan)),
                "candidate_support_distance": float(selection.get("candidate_support_distance", math.nan)),
            }
            if not selection.get("accepted", False):
                records.append(rec)
                continue
            accepted_counts[v] += 1
            z_norm = np.asarray(selection["z_norm"], dtype=np.float32)
            z_raw = np.asarray(selection["z_raw"], dtype=np.float32)
            try:
                roll = rollout_two_leg(
                    env=ctx["env"],
                    adapter=ctx["adapter"],
                    dataset=dataset,
                    policy=ctx["policy"],
                    knn_index=ctx["knn_index"],
                    s_raw=batch["states_raw"][0],
                    z_norm=z_norm,
                    z_raw=z_raw,
                    g_norm=batch["goals"][0],
                    g_raw=batch["goals_raw"][0],
                    device=ctx["device"],
                    leg1_steps=int(args.leg1_steps) if v != "direct" else 0,
                    leg2_steps=int(args.leg2_steps),
                    subgoal_threshold=float(ctx["subgoal_threshold"]),
                    require_set_state=bool(args.require_set_state),
                    accepted_shortcut=bool(selection.get("accepted_shortcut", False)),
                )
                rec.update(roll)
            except Exception as e:
                rec.update({"skipped": True, "set_state_ok": False, "error": repr(e)})
                if args.require_set_state:
                    raise
            records.append(rec)
            if args.verbose:
                print(json.dumps(rec, sort_keys=True), flush=True)
    return records


def run_planner_fallback(args: argparse.Namespace, ctx: Dict[str, Any], variants: Sequence[str], buckets: Sequence[float]) -> List[Dict[str, Any]]:
    if int(args.planner_pairs) <= 0:
        return []
    dataset = ctx["dataset"]
    rng = ctx["rng"]
    cfg = ctx["cfg"]
    M = int(args.candidate_M or cfg["cts"].get("candidate_num_M_eval", 128))
    max_h = int(args.max_pair_horizon or cfg["distance_train"].get("max_pair_horizon", 1000))
    records: List[Dict[str, Any]] = []
    for v in variants:
        for _ in range(int(args.planner_pairs)):
            batch = sample_pair_batch_with_raw(dataset, ctx["diag_ids"], batch_size=1, max_horizon=max_h, rng=rng)
            selection = select_shortcut_variant(
                v, batch, 0, ctx["model"], ctx["knn_index"], ctx["calib"], cfg, ctx["device"], rng, M, float(args.min_improvement)
            )
            use_shortcut = bool(selection.get("accepted_shortcut", False)) and v != "direct"
            if use_shortcut:
                z_norm = np.asarray(selection["z_norm"], dtype=np.float32)
                z_raw = np.asarray(selection["z_raw"], dtype=np.float32)
                leg1 = int(args.leg1_steps)
            else:
                z_norm = batch["goals"][0]
                z_raw = batch["goals_raw"][0]
                leg1 = 0
            rec: Dict[str, Any] = {
                "phase": "planner_fallback",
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
                "used_shortcut": bool(use_shortcut),
                "fallback": bool(not use_shortcut),
                "predicted_cost": float(selection.get("cost", math.nan)),
                "candidate_local": int(selection.get("candidate_local", -1)),
                "candidate_global": int(selection.get("candidate_global", -1)),
                "finite_candidate_fraction": float(selection.get("finite_candidate_fraction", math.nan)),
                "support_fraction": float(selection.get("support_fraction", math.nan)),
                "cost_margin_target_minus_pred": float(selection.get("cost_margin_target_minus_pred", math.nan)),
            }
            try:
                roll = rollout_two_leg(
                    env=ctx["env"],
                    adapter=ctx["adapter"],
                    dataset=dataset,
                    policy=ctx["policy"],
                    knn_index=ctx["knn_index"],
                    s_raw=batch["states_raw"][0],
                    z_norm=z_norm,
                    z_raw=z_raw,
                    g_norm=batch["goals"][0],
                    g_raw=batch["goals_raw"][0],
                    device=ctx["device"],
                    leg1_steps=leg1,
                    leg2_steps=int(args.leg2_steps),
                    subgoal_threshold=float(ctx["subgoal_threshold"]),
                    require_set_state=bool(args.require_set_state),
                    accepted_shortcut=bool(use_shortcut),
                )
                rec.update(roll)
            except Exception as e:
                rec.update({"skipped": True, "set_state_ok": False, "error": repr(e)})
                if args.require_set_state:
                    raise
            records.append(rec)
            if args.verbose:
                print(json.dumps(rec, sort_keys=True), flush=True)
    return records


def main() -> None:
    args = parse_args()
    start_time = time.time()
    variants = parse_csv(args.variants)
    planner_variants = parse_csv(args.planner_variants)
    buckets = parse_buckets(args.horizon_buckets)
    ctx = build_context(args)

    accepted_records = run_accepted_only(args, ctx, variants, buckets)
    planner_records = run_planner_fallback(args, ctx, planner_variants, buckets)
    records = accepted_records + planner_records

    summary: Dict[str, Any] = {}
    summary.update(summarize_accepted(records, variants, buckets))
    summary.update(summarize_planner(records, planner_variants, buckets))
    raw_calib = ctx["raw_calib"]
    calib = ctx["calib"]
    summary.update({
        "env_name": args.env,
        "seed": int(args.seed),
        "device": str(ctx["device"]),
        "diag_split": args.diag_split,
        "candidate_pool_split": args.candidate_pool_split,
        "num_records": int(len(records)),
        "num_accepted_records": int(len(accepted_records)),
        "num_planner_records": int(len(planner_records)),
        "num_candidate_states": int(len(ctx["pool_flat"])),
        "num_ref_states": int(len(ctx["ref_idx"])),
        "candidate_M": int(args.candidate_M or ctx["cfg"]["cts"].get("candidate_num_M_eval", 128)),
        "num_pairs": int(args.num_pairs),
        "target_accepted_per_variant": int(args.target_accepted_per_variant),
        "planner_pairs": int(args.planner_pairs),
        "leg1_steps": int(args.leg1_steps),
        "leg2_steps": int(args.leg2_steps),
        "success_threshold": float(ctx["success_threshold"]),
        "subgoal_threshold": float(ctx["subgoal_threshold"]),
        "tube_radius_knn_standardized": float(getattr(ctx["knn_index"], "radius", math.nan)),
        "qdist_scale": float(args.qdist_scale),
        "qcomp_scale": float(args.qcomp_scale),
        "bsearch_scale": float(args.bsearch_scale),
        "q_dist_raw_mean": float(np.mean(raw_calib.q_dist)),
        "q_dist_scaled_mean": float(np.mean(calib.q_dist)),
        "q_dist_raw": [float(x) for x in raw_calib.q_dist],
        "q_dist_scaled": [float(x) for x in calib.q_dist],
        "q_comp_raw": float(raw_calib.q_comp),
        "q_comp_scaled": float(calib.q_comp),
        "b_search_raw": float(raw_calib.b_search),
        "b_search_scaled": float(calib.b_search),
        "elapsed_sec": float(time.time() - start_time),
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
