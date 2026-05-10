from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .calibration import CalibrationState
from .config import load_config, save_config
from .data import D4RLGCRLDataset
from .diagnostics import run_shortcut_diagnostics
from .evaluate import CTSPlanner, rollout_eval
from .knn import RepresentationKNNIndex, choose_subset
from .models import GoalBCPolicy, TemporalDistanceEnsemble
from .train import train_bc_policy, train_distance_ensemble
from .utils import JsonlLogger, ensure_dir, get_git_commit, now_str, set_seed


def parse_args():
    p = argparse.ArgumentParser("CTS D4RL experiment runner")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--env", type=str, default=None, help="D4RL env name override")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--stages", type=str, default="all", help="Comma-separated: distance,bc,diagnostics,rollout or all")
    p.add_argument("--distance_ckpt", type=str, default=None)
    p.add_argument("--bc_ckpt", type=str, default=None)
    p.add_argument("--quick", action="store_true", help="Tiny smoke-size run on a real D4RL env")
    return p.parse_args()


def apply_overrides(cfg: Dict, args) -> Dict:
    if args.env is not None:
        cfg["env_name"] = args.env
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["device"] = args.device
    if args.output_root is not None:
        cfg["output_root"] = args.output_root
    if args.quick:
        cfg["distance_train"]["total_steps"] = 2000
        cfg["distance_train"]["warmup_steps_before_cts_backup"] = 500
        cfg["distance_train"]["calibration_interval"] = 500
        cfg["distance_train"]["checkpoint_interval"] = 1000
        cfg["distance_train"]["batch_size"] = 64
        cfg["distance_train"]["cts_batch_size"] = 64
        cfg["bc_train"]["total_steps"] = 1000
        cfg["bc_train"]["batch_size"] = 128
        cfg["knn"]["candidate_pool_size"] = 5000
        cfg["knn"]["arrival_ref_size"] = 10000
        cfg["calibration"]["num_pairs"] = 2048
        cfg["calibration"]["num_triplets"] = 2048
        cfg["calibration"]["num_search_pairs"] = 1024
        cfg["diagnostics"]["num_batches"] = 4
    return cfg


def load_distance_from_ckpt(path: str, cfg: Dict, obs_dim: int, device: torch.device | str):
    model = TemporalDistanceEnsemble(obs_dim, cfg["model"].get("hidden_dims", [512, 512, 512]),
                                     int(cfg["model"].get("ensemble_size", 3)),
                                     cfg["model"].get("activation", "relu"),
                                     float(cfg["model"].get("dropout", 0.0))).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("target_model", ckpt.get("model")))
    cal = ckpt.get("calibration", None)
    if cal is not None:
        calib = CalibrationState(q_dist=np.asarray(cal["q_dist"], dtype=np.float32), q_comp=float(cal["q_comp"]),
                                 b_search=float(cal["b_search"]), delta=float(cal.get("delta", cfg["cts"].get("confidence_delta", 0.1))))
    else:
        calib = CalibrationState.zeros(model.ensemble_size, float(cfg["cts"].get("confidence_delta", 0.1)))
    return model, calib


def load_bc_from_ckpt(path: str, cfg: Dict, obs_dim: int, action_dim: int, device: torch.device | str):
    model = GoalBCPolicy(obs_dim, action_dim, cfg["model"].get("hidden_dims", [512, 512, 512]),
                         cfg["model"].get("activation", "relu"), float(cfg["model"].get("dropout", 0.0)), True).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    return model


def main():
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    set_seed(int(cfg.get("seed", 0)))
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or now_str()
    run_dir = ensure_dir(Path(cfg["output_root"]) / cfg["env_name"] / f"seed_{cfg['seed']}" / run_name)
    save_config(cfg, run_dir / "config.yaml")

    meta = {"git_commit": get_git_commit(), "env_name": cfg["env_name"], "seed": cfg["seed"], "device": str(device)}
    with (run_dir / "meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"[run] env={cfg['env_name']} seed={cfg['seed']} device={device} run_dir={run_dir}", flush=True)
    dataset, env = D4RLGCRLDataset.from_d4rl(
        cfg["env_name"],
        normalize_obs=bool(cfg["data"].get("normalize_obs", True)),
        max_trajectories=cfg["data"].get("max_trajectories", None),
    )
    train_ids, cal_ids, val_ids = dataset.split_trajectory_ids(
        float(cfg["data"].get("calibration_split", 0.1)),
        float(cfg["data"].get("validation_split", 0.1)),
        int(cfg.get("seed", 0)),
    )
    np.savez_compressed(run_dir / "dataset_split_and_normalizer.npz",
                        train_ids=train_ids, cal_ids=cal_ids, val_ids=val_ids,
                        normalizer_mean=dataset.normalizer.mean, normalizer_std=dataset.normalizer.std,
                        normalizer_enabled=np.asarray(dataset.normalizer.enabled))
    print(f"[data] trajectories={len(dataset.trajectories)} states={len(dataset.flat_states)} obs_dim={dataset.obs_dim} act_dim={dataset.action_dim} train/cal/val={len(train_ids)}/{len(cal_ids)}/{len(val_ids)}", flush=True)

    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 303)
    train_flat = dataset.flat_indices_for_episodes(train_ids)
    cand_idx = choose_subset(train_flat, cfg["knn"].get("candidate_pool_size", 100000), rng)
    ref_idx = choose_subset(train_flat, cfg["knn"].get("arrival_ref_size", 200000), rng)
    cache_path = run_dir / "knn_tubes.npz" if cfg["knn"].get("cache", True) else None
    print(f"[knn] candidates={len(cand_idx)} refs={len(ref_idx)} k={cfg['knn'].get('arrival_neighbor_k', 32)}", flush=True)
    knn_index = RepresentationKNNIndex(
        states=dataset.flat_states,
        states_raw=dataset.flat_states_raw,
        candidate_indices=cand_idx,
        ref_indices=ref_idx,
        feature_indices=cfg["knn"].get("feature_indices", None),
        arrival_neighbor_k=int(cfg["knn"].get("arrival_neighbor_k", 32)),
        arrival_min_support=int(cfg["knn"].get("arrival_min_support", 8)),
        arrival_radius_quantile=float(cfg["knn"].get("arrival_radius_quantile", 0.95)),
        backend=str(cfg["knn"].get("backend", "auto")),
        chunk_size=int(cfg["knn"].get("chunk_size", 4096)),
        cache_path=cache_path,
    )
    print(f"[knn] support_valid_rate={float(knn_index.tube_valid.mean()):.3f} radius={knn_index.radius:.4f}", flush=True)

    stages = [x.strip() for x in args.stages.split(",")]
    if "all" in stages:
        stages = ["distance", "bc", "diagnostics"] + (["rollout"] if cfg.get("rollout", {}).get("enabled", False) else [])

    with JsonlLogger(run_dir / "metrics.jsonl") as logger:
        distance_model = None
        calib = None
        if "distance" in stages:
            distance_model, calib = train_distance_ensemble(cfg, dataset, train_ids, cal_ids, val_ids, knn_index, run_dir, device, logger)
        elif args.distance_ckpt is not None:
            distance_model, calib = load_distance_from_ckpt(args.distance_ckpt, cfg, dataset.obs_dim, device)
        else:
            latest = run_dir / "checkpoints" / "distance_latest.pt"
            if latest.exists():
                distance_model, calib = load_distance_from_ckpt(str(latest), cfg, dataset.obs_dim, device)

        policy = None
        if "bc" in stages and cfg.get("bc_train", {}).get("enabled", True):
            policy = train_bc_policy(cfg, dataset, train_ids, run_dir, device, logger)
        elif args.bc_ckpt is not None:
            policy = load_bc_from_ckpt(args.bc_ckpt, cfg, dataset.obs_dim, dataset.action_dim, device)
        else:
            latest_bc = run_dir / "checkpoints" / "bc_latest.pt"
            if latest_bc.exists():
                policy = load_bc_from_ckpt(str(latest_bc), cfg, dataset.obs_dim, dataset.action_dim, device)

        if "diagnostics" in stages:
            if distance_model is None or calib is None:
                raise RuntimeError("Diagnostics require a trained or loaded distance model.")
            distance_model.eval()
            diag = run_shortcut_diagnostics(dataset, val_ids, distance_model, knn_index, calib, cfg, device, rng, step=-1)
            logger.write(diag)
            with (run_dir / "shortcut_diagnostics.json").open("w") as f:
                json.dump(diag, f, indent=2)
            print("[diagnostics] " + json.dumps(diag, indent=2), flush=True)

        if "rollout" in stages:
            if distance_model is None or calib is None or policy is None:
                raise RuntimeError("Rollout requires distance model, calibration, and BC policy.")
            planner = CTSPlanner(distance_model, knn_index, calib, cfg, device)
            roll = rollout_eval(env, dataset, policy, planner, cfg, device)
            logger.write(roll)
            with (run_dir / "rollout_eval.json").open("w") as f:
                json.dump(roll, f, indent=2)
            print("[rollout] " + json.dumps(roll, indent=2), flush=True)

    print(f"[done] run_dir={run_dir}", flush=True)


if __name__ == "__main__":
    main()
