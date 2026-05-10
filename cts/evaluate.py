from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .calibration import CalibrationState
from .core import cts_shortcut_cost
from .models import GoalBCPolicy, TemporalDistanceEnsemble


def _unwrap_chain(env) -> List[object]:
    objs = []
    cur = env
    for _ in range(20):
        if cur in objs:
            break
        objs.append(cur)
        if hasattr(cur, "env"):
            cur = cur.env
        elif hasattr(cur, "wrapped_env"):
            cur = cur.wrapped_env
        else:
            break
    if hasattr(env, "unwrapped") and env.unwrapped not in objs:
        objs.append(env.unwrapped)
    return objs


class EnvGoalAdapter:
    def __init__(self, env, goal_indices: Sequence[int], success_threshold: float = 0.5):
        self.env = env
        self.goal_indices = np.asarray(goal_indices, dtype=np.int64)
        self.success_threshold = float(success_threshold)

    def reset(self):
        out = self.env.reset()
        if isinstance(out, tuple):
            return out[0]
        return out

    def step(self, action):
        out = self.env.step(action)
        if len(out) == 5:
            obs, reward, terminated, truncated, info = out
            return obs, reward, bool(terminated or truncated), info
        obs, reward, done, info = out
        return obs, reward, bool(done), info

    def set_goal(self, goal_obs_raw: np.ndarray) -> bool:
        target = np.asarray(goal_obs_raw, dtype=np.float32)[self.goal_indices]
        ok = False
        for obj in _unwrap_chain(self.env):
            # Common D4RL maze/antmaze fields/methods.
            for method in ["set_target", "set_goal", "set_target_goal"]:
                if hasattr(obj, method):
                    try:
                        getattr(obj, method)(target.copy())
                        ok = True
                    except Exception:
                        pass
            for attr in ["target_goal", "_target_goal", "goal", "_goal", "desired_goal", "_desired_goal"]:
                if hasattr(obj, attr):
                    try:
                        setattr(obj, attr, target.copy())
                        ok = True
                    except Exception:
                        pass
        return ok

    def success(self, obs_raw: np.ndarray, goal_obs_raw: np.ndarray, reward: Optional[float] = None, info: Optional[Dict] = None) -> bool:
        if info is not None:
            for key in ["success", "is_success"]:
                if key in info:
                    try:
                        if float(info[key]) > 0:
                            return True
                    except Exception:
                        pass
        if reward is not None:
            try:
                # AntMaze style rewards are often 0/1. Do not rely exclusively on reward.
                if float(reward) > 0.5:
                    return True
            except Exception:
                pass
        obs_xy = np.asarray(obs_raw, dtype=np.float32)[self.goal_indices]
        goal_xy = np.asarray(goal_obs_raw, dtype=np.float32)[self.goal_indices]
        return bool(np.linalg.norm(obs_xy - goal_xy) <= self.success_threshold)


class CTSPlanner:
    def __init__(self, ensemble: TemporalDistanceEnsemble, knn_index, calib: CalibrationState, cfg: Dict,
                 device: torch.device | str):
        self.ensemble = ensemble
        self.knn = knn_index
        self.calib = calib
        self.cfg = cfg
        self.device = device
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)) + 12345)

    @torch.no_grad()
    def select_subgoal(self, state_norm: np.ndarray, final_goal_norm: np.ndarray, variant: str = "full") -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        if variant == "direct":
            return final_goal_norm.astype(np.float32), final_goal_norm.astype(np.float32), {"planner/fallback": 1.0, "planner/cost": float("nan")}
        M = int(self.cfg["cts"].get("candidate_num_M_eval", 128))
        cand = self.knn.sample_candidate_local_indices(1, M, self.rng)
        costs, _ = cts_shortcut_cost(state_norm[None], final_goal_norm[None], cand, self.ensemble, self.knn,
                                     self.calib.q_dist, self.calib.q_comp, self.calib.b_search, self.cfg,
                                     device=self.device, variant=variant,
                                     chunk_size=int(self.cfg["distance_train"].get("chunk_size", 65536)))
        costs_np = costs.detach().cpu().numpy()[0]
        if not np.isfinite(costs_np).any():
            return final_goal_norm.astype(np.float32), final_goal_norm.astype(np.float32), {"planner/fallback": 1.0, "planner/cost": float("inf")}
        j = int(np.nanargmin(costs_np))
        local_idx = cand[0, j]
        z_norm = self.knn.get_candidate_states(np.asarray([local_idx]))[0]
        z_raw = self.knn.get_candidate_states_raw(np.asarray([local_idx]))[0]
        return z_norm.astype(np.float32), z_raw.astype(np.float32), {"planner/fallback": 0.0, "planner/cost": float(costs_np[j])}


@torch.no_grad()
def rollout_eval(env, dataset, policy: GoalBCPolicy, planner: CTSPlanner, cfg: Dict, device: torch.device | str,
                 variants: Optional[Sequence[str]] = None) -> Dict[str, float]:
    if variants is None:
        variants = cfg.get("rollout", {}).get("variants", ["direct", "pointwise", "full"])
    adapter = EnvGoalAdapter(env, cfg["data"].get("goal_indices", [0, 1]), cfg["rollout"].get("success_threshold", 0.5))
    episodes = int(cfg["rollout"].get("episodes", 20))
    max_steps = int(cfg["rollout"].get("max_episode_steps", 1000))
    replan_interval = int(cfg["rollout"].get("replan_interval", 10))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 54321)
    policy.eval()
    out: Dict[str, float] = {}

    candidate_raw = dataset.flat_states_raw[planner.knn.candidate_indices]
    for variant in variants:
        successes = []
        steps_taken = []
        fallbacks = []
        for _ in range(episodes):
            obs_raw = np.asarray(adapter.reset(), dtype=np.float32)
            # Pick a dataset goal not too close in xy when possible.
            goal_raw = candidate_raw[int(rng.integers(0, len(candidate_raw)))].copy()
            for _try in range(20):
                cand_goal = candidate_raw[int(rng.integers(0, len(candidate_raw)))].copy()
                gi = np.asarray(cfg["data"].get("goal_indices", [0, 1]), dtype=np.int64)
                if np.linalg.norm(cand_goal[gi] - obs_raw[gi]) > cfg["rollout"].get("success_threshold", 0.5) * 2:
                    goal_raw = cand_goal
                    break
            adapter.set_goal(goal_raw)
            goal_norm = dataset.normalizer.transform(goal_raw[None])[0]
            subgoal_norm = goal_norm
            cur_fallback = 0.0
            success = False
            last_reward = 0.0
            for t in range(max_steps):
                if t % replan_interval == 0:
                    obs_norm = dataset.normalizer.transform(obs_raw[None])[0]
                    subgoal_norm, _subgoal_raw, stats = planner.select_subgoal(obs_norm, goal_norm, variant=variant)
                    cur_fallback += float(stats.get("planner/fallback", 0.0))
                obs_t = torch.as_tensor(dataset.normalizer.transform(obs_raw[None]), device=device, dtype=torch.float32)
                goal_t = torch.as_tensor(subgoal_norm[None], device=device, dtype=torch.float32)
                action = policy.act(obs_t, goal_t).squeeze(0).detach().cpu().numpy()
                action = np.clip(action, -1.0, 1.0)
                obs_raw, reward, done, info = adapter.step(action)
                obs_raw = np.asarray(obs_raw, dtype=np.float32)
                last_reward = float(reward)
                if adapter.success(obs_raw, goal_raw, reward=reward, info=info):
                    success = True
                    steps_taken.append(t + 1)
                    break
                if done:
                    # Some D4RL envs end episodes before reaching the sampled goal.
                    pass
            successes.append(float(success))
            if not success:
                steps_taken.append(max_steps)
            fallbacks.append(cur_fallback / max(1, max_steps // replan_interval))
        out[f"rollout/{variant}/success"] = float(np.mean(successes))
        out[f"rollout/{variant}/steps"] = float(np.mean(steps_taken))
        out[f"rollout/{variant}/fallback_rate"] = float(np.mean(fallbacks))
    return out
