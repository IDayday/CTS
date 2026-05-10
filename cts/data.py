from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ObservationNormalizer:
    mean: np.ndarray
    std: np.ndarray
    enabled: bool = True

    @classmethod
    def fit(cls, x: np.ndarray, enabled: bool = True, eps: float = 1e-6) -> "ObservationNormalizer":
        if not enabled:
            return cls(np.zeros(x.shape[-1], dtype=np.float32), np.ones(x.shape[-1], dtype=np.float32), False)
        mean = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0).astype(np.float32) + eps
        return cls(mean, std, True)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if not self.enabled:
            return x
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if not self.enabled:
            return x
        return x * self.std + self.mean

    def state_dict(self) -> Dict[str, np.ndarray | bool]:
        return {"mean": self.mean, "std": self.std, "enabled": self.enabled}

    @classmethod
    def from_state_dict(cls, state: Dict[str, np.ndarray | bool]) -> "ObservationNormalizer":
        return cls(np.asarray(state["mean"], dtype=np.float32), np.asarray(state["std"], dtype=np.float32), bool(state["enabled"]))


@dataclass
class Trajectory:
    states: np.ndarray       # normalized, [T+1, obs_dim]
    states_raw: np.ndarray   # raw, [T+1, obs_dim]
    actions: np.ndarray      # [T, act_dim]

    @property
    def num_states(self) -> int:
        return int(self.states.shape[0])

    @property
    def num_actions(self) -> int:
        return int(self.actions.shape[0])


class D4RLGCRLDataset:
    """D4RL trajectory wrapper for hindsight goal-conditioned training.

    The code uses future states in the same trajectory as goals/subgoals.  Observations are
    optionally normalized for neural networks and kNN, while raw observations are kept for
    environment goal setting and success computation.
    """

    def __init__(self, trajectories: List[Trajectory], normalizer: ObservationNormalizer):
        if len(trajectories) == 0:
            raise ValueError("No valid trajectories were built from the D4RL dataset.")
        self.trajectories = trajectories
        self.normalizer = normalizer
        self.obs_dim = int(trajectories[0].states.shape[-1])
        self.action_dim = int(trajectories[0].actions.shape[-1])
        self._build_flat_index()

    @classmethod
    def from_d4rl(cls, env_name: str, normalize_obs: bool = True, max_trajectories: Optional[int] = None) -> Tuple["D4RLGCRLDataset", object]:
        import gym
        import d4rl  # noqa: F401  # registers envs

        env = gym.make(env_name)
        try:
            import d4rl as _d4rl
            raw = _d4rl.qlearning_dataset(env)
        except Exception:
            raw = env.get_dataset()

        obs = np.asarray(raw["observations"], dtype=np.float32)
        actions = np.asarray(raw["actions"], dtype=np.float32)
        next_obs = np.asarray(raw.get("next_observations"), dtype=np.float32) if "next_observations" in raw else None
        terminals = np.asarray(raw.get("terminals", np.zeros(len(actions), dtype=bool))).astype(bool)
        timeouts = np.asarray(raw.get("timeouts", np.zeros(len(actions), dtype=bool))).astype(bool)
        if next_obs is None:
            # Fallback for old datasets: shift observations.  Last next observation is repeated.
            next_obs = np.concatenate([obs[1:], obs[-1:]], axis=0).astype(np.float32)

        # Fit normalizer before trajectory construction to include all dataset states.
        all_states_for_norm = np.concatenate([obs, next_obs[-1:]], axis=0)
        normalizer = ObservationNormalizer.fit(all_states_for_norm, enabled=normalize_obs)

        trajectories: List[Trajectory] = []
        start = 0
        n = len(actions)
        for i in range(n):
            end_here = bool(terminals[i] or timeouts[i] or i == n - 1)
            if not end_here:
                continue
            end = i
            if end >= start:
                state_seq_raw = np.concatenate([obs[start:end + 1], next_obs[end:end + 1]], axis=0).astype(np.float32)
                action_seq = actions[start:end + 1].astype(np.float32)
                if state_seq_raw.shape[0] >= 2 and action_seq.shape[0] >= 1:
                    trajectories.append(Trajectory(
                        states=normalizer.transform(state_seq_raw).astype(np.float32),
                        states_raw=state_seq_raw,
                        actions=action_seq,
                    ))
            start = i + 1
            if max_trajectories is not None and len(trajectories) >= max_trajectories:
                break

        ds = cls(trajectories, normalizer)
        return ds, env

    def _build_flat_index(self) -> None:
        states = []
        states_raw = []
        ep = []
        t = []
        trans_states = []
        trans_states_raw = []
        trans_actions = []
        trans_ep = []
        trans_t = []
        for e, traj in enumerate(self.trajectories):
            Ls = traj.num_states
            states.append(traj.states)
            states_raw.append(traj.states_raw)
            ep.append(np.full(Ls, e, dtype=np.int32))
            t.append(np.arange(Ls, dtype=np.int32))
            trans_states.append(traj.states[:-1])
            trans_states_raw.append(traj.states_raw[:-1])
            trans_actions.append(traj.actions)
            trans_ep.append(np.full(traj.num_actions, e, dtype=np.int32))
            trans_t.append(np.arange(traj.num_actions, dtype=np.int32))
        self.flat_states = np.concatenate(states, axis=0).astype(np.float32)
        self.flat_states_raw = np.concatenate(states_raw, axis=0).astype(np.float32)
        self.flat_ep = np.concatenate(ep, axis=0)
        self.flat_t = np.concatenate(t, axis=0)
        self.transition_states = np.concatenate(trans_states, axis=0).astype(np.float32)
        self.transition_states_raw = np.concatenate(trans_states_raw, axis=0).astype(np.float32)
        self.transition_actions = np.concatenate(trans_actions, axis=0).astype(np.float32)
        self.transition_ep = np.concatenate(trans_ep, axis=0)
        self.transition_t = np.concatenate(trans_t, axis=0)

        # Global flat start offset for each episode, useful for converting episode/time to flat index.
        offsets = []
        cur = 0
        for traj in self.trajectories:
            offsets.append(cur)
            cur += traj.num_states
        self.ep_offsets = np.asarray(offsets, dtype=np.int64)

    def split_trajectory_ids(self, calibration_split: float, validation_split: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        ids = np.arange(len(self.trajectories), dtype=np.int32)
        rng.shuffle(ids)
        n = len(ids)
        n_cal = max(1, int(round(calibration_split * n))) if calibration_split > 0 else 0
        n_val = max(1, int(round(validation_split * n))) if validation_split > 0 else 0
        cal_ids = ids[:n_cal]
        val_ids = ids[n_cal:n_cal + n_val]
        train_ids = ids[n_cal + n_val:]
        if len(train_ids) == 0:
            raise ValueError("No train trajectories after split; reduce calibration/validation split.")
        return train_ids, cal_ids, val_ids

    def flat_indices_for_episodes(self, episode_ids: Sequence[int]) -> np.ndarray:
        out = []
        keep = set(int(x) for x in episode_ids)
        for e in keep:
            off = self.ep_offsets[e]
            out.append(np.arange(off, off + self.trajectories[e].num_states, dtype=np.int64))
        return np.concatenate(out, axis=0) if out else np.zeros(0, dtype=np.int64)

    def transition_indices_for_episodes(self, episode_ids: Sequence[int]) -> np.ndarray:
        keep = set(int(x) for x in episode_ids)
        mask = np.isin(self.transition_ep, list(keep))
        return np.nonzero(mask)[0].astype(np.int64)

    def sample_mc_pairs(self, episode_ids: Sequence[int], batch_size: int, max_horizon: int, rng: np.random.Generator,
                        with_meta: bool = False) -> Dict[str, np.ndarray]:
        eps = np.asarray(episode_ids, dtype=np.int64)
        states = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        goals = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        targets = np.empty((batch_size,), dtype=np.float32)
        meta_ep = np.empty((batch_size,), dtype=np.int32)
        meta_i = np.empty((batch_size,), dtype=np.int32)
        meta_j = np.empty((batch_size,), dtype=np.int32)
        for b in range(batch_size):
            # Try a few times to avoid tiny episodes.
            for _ in range(20):
                e = int(rng.choice(eps))
                traj = self.trajectories[e]
                if traj.num_states >= 2:
                    break
            L = traj.num_states
            i = int(rng.integers(0, L - 1))
            j_max = min(L - 1, i + max_horizon)
            if j_max <= i:
                j = i + 1
            else:
                j = int(rng.integers(i + 1, j_max + 1))
            states[b] = traj.states[i]
            goals[b] = traj.states[j]
            targets[b] = float(j - i)
            meta_ep[b] = e
            meta_i[b] = i
            meta_j[b] = j
        out = {"states": states, "goals": goals, "targets": targets}
        if with_meta:
            out.update({"ep": meta_ep, "i": meta_i, "j": meta_j})
        return out

    def sample_triplets(self, episode_ids: Sequence[int], batch_size: int, max_horizon: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        eps = np.asarray(episode_ids, dtype=np.int64)
        s = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        z = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        g = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        targets = np.empty((batch_size,), dtype=np.float32)
        for b in range(batch_size):
            for _ in range(20):
                e = int(rng.choice(eps))
                traj = self.trajectories[e]
                if traj.num_states >= 3:
                    break
            L = traj.num_states
            i = int(rng.integers(0, L - 2))
            j_max = min(L - 1, i + max_horizon)
            if j_max <= i + 1:
                j = i + 2
            else:
                j = int(rng.integers(i + 2, j_max + 1))
            m = int(rng.integers(i + 1, j))
            s[b] = traj.states[i]
            z[b] = traj.states[m]
            g[b] = traj.states[j]
            targets[b] = float(j - i)
        return {"states": s, "middles": z, "goals": g, "targets": targets}

    def sample_bc_batch(self, episode_ids: Sequence[int], batch_size: int, max_subgoal_horizon: int,
                        rng: np.random.Generator) -> Dict[str, np.ndarray]:
        eps = np.asarray(episode_ids, dtype=np.int64)
        states = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        goals = np.empty((batch_size, self.obs_dim), dtype=np.float32)
        actions = np.empty((batch_size, self.action_dim), dtype=np.float32)
        for b in range(batch_size):
            for _ in range(20):
                e = int(rng.choice(eps))
                traj = self.trajectories[e]
                if traj.num_actions >= 1:
                    break
            L = traj.num_states
            i = int(rng.integers(0, L - 1))
            j_max = min(L - 1, i + max_subgoal_horizon)
            j = int(rng.integers(i + 1, j_max + 1)) if j_max > i else min(L - 1, i + 1)
            states[b] = traj.states[i]
            goals[b] = traj.states[j]
            actions[b] = traj.actions[i]
        return {"states": states, "goals": goals, "actions": actions}

    def sample_random_flat_states(self, flat_indices: np.ndarray, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(flat_indices, size=batch_size, replace=True)
        return self.flat_states[idx].astype(np.float32)

    def sample_cross_pairs(self, flat_indices: np.ndarray, batch_size: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idx_s = rng.choice(flat_indices, size=batch_size, replace=True)
        idx_g = rng.choice(flat_indices, size=batch_size, replace=True)
        return {"states": self.flat_states[idx_s].astype(np.float32), "goals": self.flat_states[idx_g].astype(np.float32)}

    def episode_time_to_flat(self, ep: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.ep_offsets[ep.astype(np.int64)] + t.astype(np.int64)
