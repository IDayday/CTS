from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


DEFAULT_CONFIG: Dict[str, Any] = {
    "algorithm": "CTS-D4RL-v0",
    "env_name": "maze2d-medium-v1",
    "seed": 0,
    "device": "cuda:0",
    "output_root": "runs/cts_v0",
    "data": {
        "calibration_split": 0.10,
        "validation_split": 0.10,
        "max_trajectories": None,
        "goal_indices": [0, 1],
        "normalize_obs": True,
    },
    "model": {
        "hidden_dims": [512, 512, 512],
        "ensemble_size": 3,
        "activation": "relu",
        "dropout": 0.0,
    },
    "distance_train": {
        "total_steps": 200000,
        "warmup_steps_before_cts_backup": 50000,
        "batch_size": 256,
        "cts_batch_size": 256,
        "lr": 3e-4,
        "weight_decay": 1e-5,
        "grad_clip_norm": 10.0,
        "max_pair_horizon": 1000,
        "horizon_clip": 1000.0,
        "cts_backup_weight": 1.0,
        "target_tau": 0.005,
        "calibration_interval": 20000,
        "log_interval": 1000,
        "checkpoint_interval": 50000,
        "chunk_size": 65536,
        "loss": "huber",
    },
    "bc_train": {
        "enabled": True,
        "total_steps": 100000,
        "batch_size": 512,
        "lr": 3e-4,
        "weight_decay": 1e-6,
        "max_subgoal_horizon": 20,
        "grad_clip_norm": 10.0,
        "log_interval": 1000,
        "checkpoint_interval": 50000,
    },
    "knn": {
        "candidate_pool_size": 100000,
        "arrival_ref_size": 200000,
        "arrival_neighbor_k": 32,
        "arrival_min_support": 8,
        "arrival_radius_quantile": 0.95,
        "feature_indices": None,
        "backend": "auto",
        "chunk_size": 4096,
        "cache": True,
    },
    "cts": {
        "confidence_delta": 0.10,
        "candidate_num_M_train": 32,
        "candidate_num_M_eval": 128,
        "arrival_risk": "cvar",
        "cvar_quantile": 0.80,
        "composition_calibration": True,
        "search_correction": "empirical",
        "hmax_certification": True,
        "fallback_to_goal": True,
    },
    "calibration": {
        "num_pairs": 50000,
        "num_triplets": 50000,
        "num_search_pairs": 20000,
        "search_candidate_M": 32,
    },
    "diagnostics": {
        "enabled": True,
        "num_batches": 32,
        "batch_size": 256,
        "variants": ["pointwise", "tube", "calibrated_pointwise", "full"],
    },
    "rollout": {
        "enabled": False,
        "episodes": 20,
        "max_episode_steps": 1000,
        "replan_interval": 10,
        "success_threshold": 0.5,
        "variants": ["direct", "pointwise", "full"],
    },
}


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is None:
        return cfg
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r") as f:
        if path.suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise RuntimeError("PyYAML is required to read YAML configs. Install pyyaml or use JSON.")
            user = yaml.safe_load(f) or {}
        else:
            user = json.load(f)
    return deep_update(cfg, user)


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        if path.suffix in {".yaml", ".yml"} and yaml is not None:
            yaml.safe_dump(cfg, f, sort_keys=False)
        else:
            json.dump(cfg, f, indent=2)
