from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from .calibration import CalibrationState, run_full_calibration
from .core import cts_backup_target, huber_or_mse
from .diagnostics import run_shortcut_diagnostics
from .models import GoalBCPolicy, TemporalDistanceEnsemble
from .utils import JsonlLogger, atomic_torch_save, ensure_dir, hard_update, polyak_update, to_device


def _make_ensemble(cfg: Dict, obs_dim: int) -> TemporalDistanceEnsemble:
    return TemporalDistanceEnsemble(
        obs_dim=obs_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        ensemble_size=int(cfg["model"].get("ensemble_size", 3)),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    )


def train_distance_ensemble(cfg: Dict, dataset, train_ids: Sequence[int], cal_ids: Sequence[int], val_ids: Sequence[int],
                            knn_index, run_dir: str | Path, device: torch.device | str,
                            logger: JsonlLogger | None = None) -> Tuple[TemporalDistanceEnsemble, CalibrationState]:
    run_dir = ensure_dir(run_dir)
    ckpt_dir = ensure_dir(Path(run_dir) / "checkpoints")
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 101)
    ensemble = _make_ensemble(cfg, dataset.obs_dim).to(device)
    target_ensemble = copy.deepcopy(ensemble).to(device)
    hard_update(ensemble, target_ensemble)
    opt = torch.optim.AdamW(
        ensemble.parameters(),
        lr=float(cfg["distance_train"].get("lr", 3e-4)),
        weight_decay=float(cfg["distance_train"].get("weight_decay", 1e-5)),
    )
    total_steps = int(cfg["distance_train"].get("total_steps", 200000))
    warmup = int(cfg["distance_train"].get("warmup_steps_before_cts_backup", 50000))
    batch_size = int(cfg["distance_train"].get("batch_size", 256))
    cts_bs = int(cfg["distance_train"].get("cts_batch_size", batch_size))
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    horizon_clip = float(cfg["distance_train"].get("horizon_clip", 1000.0))
    cts_weight = float(cfg["distance_train"].get("cts_backup_weight", 1.0))
    tau = float(cfg["distance_train"].get("target_tau", 0.005))
    log_interval = int(cfg["distance_train"].get("log_interval", 1000))
    ckpt_interval = int(cfg["distance_train"].get("checkpoint_interval", 50000))
    cal_interval = int(cfg["distance_train"].get("calibration_interval", 20000))
    grad_clip = float(cfg["distance_train"].get("grad_clip_norm", 10.0))
    chunk_size = int(cfg["distance_train"].get("chunk_size", 65536))
    loss_type = str(cfg["distance_train"].get("loss", "huber"))
    M_train = int(cfg["cts"].get("candidate_num_M_train", 32))
    train_flat = dataset.flat_indices_for_episodes(train_ids)
    calib = CalibrationState.zeros(ensemble.ensemble_size, float(cfg["cts"].get("confidence_delta", 0.1)))
    start_time = time.time()

    for step in range(1, total_steps + 1):
        ensemble.train()
        batch = dataset.sample_mc_pairs(train_ids, batch_size, max_h, rng)
        states = to_device(batch["states"], device, torch.float32)
        goals = to_device(batch["goals"], device, torch.float32)
        targets = torch.clamp(to_device(batch["targets"], device, torch.float32), max=horizon_clip)
        pred = ensemble(states, goals)  # [K,B]
        loss_mc = huber_or_mse(pred, targets[None, :], loss_type=loss_type)
        loss = loss_mc
        cts_stats = {}
        loss_cts_val = 0.0

        if step >= warmup and cts_weight > 0:
            # Ensure calibration is available before using CTS backup.
            if step == warmup or ((step - warmup) % cal_interval == 0 and step > warmup):
                target_ensemble.eval()
                calib = run_full_calibration(target_ensemble, dataset, cal_ids, knn_index, cfg, device, rng)
                calib.save(Path(run_dir) / "distance_calibration.npz")
                if logger is not None:
                    logger.write({"step": step, "event": "calibration", **{f"calib/{k}": v for k, v in calib.as_dict().items()}})

            cross = dataset.sample_cross_pairs(train_flat, cts_bs, rng)
            y_data = np.full((cts_bs,), horizon_clip, dtype=np.float32)
            cand = knn_index.sample_candidate_local_indices(cts_bs, M_train, rng)
            with torch.no_grad():
                y_cts, cts_stats, _, _ = cts_backup_target(
                    cross["states"], cross["goals"], y_data, cand, target_ensemble, knn_index,
                    calib.q_dist, calib.q_comp, calib.b_search, cfg, device=device,
                    variant="full", chunk_size=chunk_size,
                )
                y_cts = torch.clamp(y_cts, max=horizon_clip)
            pred_cts = ensemble(to_device(cross["states"], device, torch.float32),
                                to_device(cross["goals"], device, torch.float32))
            loss_cts = huber_or_mse(pred_cts, y_cts[None, :], loss_type=loss_type)
            loss = loss + cts_weight * loss_cts
            loss_cts_val = float(loss_cts.detach().cpu())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(ensemble.parameters(), grad_clip)
        opt.step()
        polyak_update(ensemble, target_ensemble, tau)

        if logger is not None and (step % log_interval == 0 or step == 1):
            row = {
                "step": step,
                "time_sec": time.time() - start_time,
                "train/distance_loss": float(loss.detach().cpu()),
                "train/mc_loss": float(loss_mc.detach().cpu()),
                "train/cts_loss": loss_cts_val,
                "train/lr": float(opt.param_groups[0]["lr"]),
                "calib/q_comp": float(calib.q_comp),
                "calib/b_search": float(calib.b_search),
                "calib/q_dist_mean": float(np.mean(calib.q_dist)),
            }
            for k, v in cts_stats.items():
                row[f"train/{k}"] = v
            logger.write(row)
            print(f"[distance] step={step} loss={row['train/distance_loss']:.4f} mc={row['train/mc_loss']:.4f} cts={loss_cts_val:.4f} cert={row.get('train/certified_rate', float('nan')):.3f}", flush=True)

        if cfg.get("diagnostics", {}).get("enabled", True) and step >= warmup and step % max(cal_interval, log_interval) == 0 and len(val_ids) > 0:
            ensemble.eval()
            diag = run_shortcut_diagnostics(dataset, val_ids, target_ensemble, knn_index, calib, cfg, device, rng, step=step)
            if logger is not None:
                logger.write(diag)

        if step % ckpt_interval == 0 or step == total_steps:
            atomic_torch_save({
                "step": step,
                "model": ensemble.state_dict(),
                "target_model": target_ensemble.state_dict(),
                "optimizer": opt.state_dict(),
                "calibration": calib.as_dict(),
                "cfg": cfg,
            }, ckpt_dir / f"distance_step_{step}.pt")
            atomic_torch_save({
                "step": step,
                "model": ensemble.state_dict(),
                "target_model": target_ensemble.state_dict(),
                "calibration": calib.as_dict(),
                "cfg": cfg,
            }, ckpt_dir / "distance_latest.pt")

    # Final calibration after training.
    target_ensemble.eval()
    calib = run_full_calibration(target_ensemble, dataset, cal_ids, knn_index, cfg, device, rng)
    calib.save(Path(run_dir) / "distance_calibration.npz")
    ensemble.load_state_dict(target_ensemble.state_dict())
    return ensemble, calib


def train_bc_policy(cfg: Dict, dataset, train_ids: Sequence[int], run_dir: str | Path, device: torch.device | str,
                    logger: JsonlLogger | None = None) -> GoalBCPolicy:
    run_dir = ensure_dir(run_dir)
    ckpt_dir = ensure_dir(Path(run_dir) / "checkpoints")
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 202)
    policy = GoalBCPolicy(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
        tanh_output=True,
    ).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=float(cfg["bc_train"].get("lr", 3e-4)),
                            weight_decay=float(cfg["bc_train"].get("weight_decay", 1e-6)))
    total_steps = int(cfg["bc_train"].get("total_steps", 100000))
    batch_size = int(cfg["bc_train"].get("batch_size", 512))
    max_subgoal_h = int(cfg["bc_train"].get("max_subgoal_horizon", 20))
    log_interval = int(cfg["bc_train"].get("log_interval", 1000))
    ckpt_interval = int(cfg["bc_train"].get("checkpoint_interval", 50000))
    grad_clip = float(cfg["bc_train"].get("grad_clip_norm", 10.0))
    start_time = time.time()
    for step in range(1, total_steps + 1):
        policy.train()
        batch = dataset.sample_bc_batch(train_ids, batch_size, max_subgoal_h, rng)
        states = to_device(batch["states"], device, torch.float32)
        goals = to_device(batch["goals"], device, torch.float32)
        actions = to_device(batch["actions"], device, torch.float32)
        pred = policy(states, goals)
        loss = torch.nn.functional.mse_loss(pred, actions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        opt.step()
        if logger is not None and (step % log_interval == 0 or step == 1):
            row = {"step": step, "time_sec": time.time() - start_time, "train/bc_loss": float(loss.detach().cpu())}
            logger.write(row)
            print(f"[bc] step={step} loss={row['train/bc_loss']:.6f}", flush=True)
        if step % ckpt_interval == 0 or step == total_steps:
            atomic_torch_save({"step": step, "model": policy.state_dict(), "optimizer": opt.state_dict(), "cfg": cfg},
                              ckpt_dir / f"bc_step_{step}.pt")
            atomic_torch_save({"step": step, "model": policy.state_dict(), "cfg": cfg}, ckpt_dir / "bc_latest.pt")
    return policy
