#!/usr/bin/env python3
"""Corrected CTS Phase-1 shortcut diagnostics.

Why this exists:
  The original diagnostics can report path_precision_proxy=0 and fpr_proxy=1 by construction when
  (s,g) are sampled from validation trajectories but candidate z states are sampled only from train
  trajectories. This script builds a diagnostic candidate pool from the same split used for the
  diagnostic pairs and injects known same-trajectory positive subgoals into the candidate set.

Usage example:
  PYTHONPATH=$PWD python scripts/diagnostics_corrected_same_traj.py \
    --config configs/cts_d4rl_maze.yaml \
    --env maze2d-large-v1 \
    --seed 0 \
    --device cuda:0 \
    --distance_ckpt runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/checkpoints/distance_latest.pt \
    --calibration_npz runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/distance_calibration.npz \
    --out runs/cts_v0/maze2d-large-v1/seed_0/phase1_maze2d_large_seed0/corrected_shortcut_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

from cts.calibration import CalibrationState
from cts.config import load_config
from cts.core import cts_shortcut_cost
from cts.data import D4RLGCRLDataset
from cts.knn import RepresentationKNNIndex
from cts.models import TemporalDistanceEnsemble
from cts.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Corrected same-trajectory CTS shortcut diagnostics")
    p.add_argument("--config", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--distance_ckpt", required=True)
    p.add_argument("--calibration_npz", default=None, help="Use final distance_calibration.npz. If omitted, use ckpt calibration.")
    p.add_argument("--out", required=True)
    p.add_argument("--diag_split", choices=["val", "cal", "train"], default="val")
    p.add_argument("--num_batches", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--candidate_M", type=int, default=None)
    p.add_argument("--positive_per_pair", type=int, default=8)
    p.add_argument("--arrival_ref_max", type=int, default=None, help="Limit arrival reference states; default uses config arrival_ref_size.")
    return p.parse_args()


def make_model(cfg: Dict, obs_dim: int, device: torch.device | str) -> TemporalDistanceEnsemble:
    model = TemporalDistanceEnsemble(
        obs_dim=obs_dim,
        hidden_dims=cfg["model"].get("hidden_dims", [512, 512, 512]),
        ensemble_size=int(cfg["model"].get("ensemble_size", 3)),
        activation=str(cfg["model"].get("activation", "relu")),
        dropout=float(cfg["model"].get("dropout", 0.0)),
    ).to(device)
    return model


def load_distance(path: str | Path, cfg: Dict, obs_dim: int, device: torch.device | str):
    model = make_model(cfg, obs_dim, device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("target_model", ckpt.get("model"))
    model.load_state_dict(state)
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


def local_map_from_index(knn_index: RepresentationKNNIndex) -> Dict[int, int]:
    return {int(g): int(i) for i, g in enumerate(knn_index.candidate_indices)}


def inject_same_traj_positives(dataset, cand: np.ndarray, batch: Dict[str, np.ndarray], global_to_local: Dict[int, int],
                               rng: np.random.Generator, positive_per_pair: int) -> Dict[str, float]:
    """Overwrite the first columns of cand with known in-path z from the same episode."""
    if positive_per_pair <= 0:
        return {"diag/oracle_positive_present_rate": 0.0, "diag/positive_slots_mean": 0.0}
    B, M = cand.shape
    pos_present = np.zeros(B, dtype=bool)
    slots = np.zeros(B, dtype=np.float32)
    for b in range(B):
        ep = int(batch["ep"][b])
        i = int(batch["i"][b])
        j = int(batch["j"][b])
        if j <= i + 1:
            continue
        p = min(positive_per_pair, M, j - i - 1)
        if p <= 0:
            continue
        ts = rng.choice(np.arange(i + 1, j, dtype=np.int64), size=p, replace=(j - i - 1 < p))
        gs = dataset.episode_time_to_flat(np.full(p, ep, dtype=np.int64), ts)
        locals_ = [global_to_local.get(int(g)) for g in gs]
        locals_ = [x for x in locals_ if x is not None]
        if not locals_:
            continue
        cand[b, :len(locals_)] = np.asarray(locals_, dtype=np.int64)
        pos_present[b] = True
        slots[b] = float(len(locals_))
    return {
        "diag/oracle_positive_present_rate": float(pos_present.mean()),
        "diag/positive_slots_mean": float(slots.mean()),
    }


@torch.no_grad()
def run_corrected_diagnostics(dataset, diag_ids: Sequence[int], ensemble: TemporalDistanceEnsemble, knn_index: RepresentationKNNIndex,
                              calib: CalibrationState, cfg: Dict, device: torch.device | str,
                              rng: np.random.Generator, num_batches: int, batch_size: int, M: int,
                              positive_per_pair: int) -> Dict[str, float]:
    variants = list(cfg.get("diagnostics", {}).get("variants", ["pointwise", "tube", "calibrated_pointwise", "full"]))
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    chunk_size = int(cfg["distance_train"].get("chunk_size", 65536))
    g2l = local_map_from_index(knn_index)

    acc = {v: {"accepted": [], "path_true": [], "under": [], "min_cost": [], "finite": [], "improved": []} for v in variants}
    positive_meta = []
    for _ in range(num_batches):
        batch = dataset.sample_mc_pairs(diag_ids, batch_size, max_h, rng, with_meta=True)
        cand = knn_index.sample_candidate_local_indices(batch_size, M, rng)
        positive_meta.append(inject_same_traj_positives(dataset, cand, batch, g2l, rng, positive_per_pair))

        cand_global = knn_index.global_indices_from_local(cand)
        cand_ep = dataset.flat_ep[cand_global]
        cand_t = dataset.flat_t[cand_global]
        ep = batch["ep"][:, None]
        i = batch["i"][:, None]
        j = batch["j"][:, None]
        path_true_all = (cand_ep == ep) & (cand_t > i) & (cand_t < j)
        targets = batch["targets"]

        for v in variants:
            costs, _ = cts_shortcut_cost(
                batch["states"], batch["goals"], cand, ensemble, knn_index,
                calib.q_dist, calib.q_comp, calib.b_search, cfg, device=device,
                variant=v, chunk_size=chunk_size,
            )
            min_cost, argmin = costs.min(dim=1)
            min_cost_np = min_cost.detach().cpu().numpy()
            argmin_np = argmin.detach().cpu().numpy()
            finite = np.isfinite(min_cost_np)
            accepted = finite & (min_cost_np < targets)
            chosen_true = path_true_all[np.arange(batch_size), argmin_np]
            under = np.zeros(batch_size, dtype=np.float32)
            under[finite] = np.maximum(targets[finite] - min_cost_np[finite], 0.0)
            acc[v]["accepted"].append(accepted.astype(np.float32))
            acc[v]["path_true"].append((accepted & chosen_true).astype(np.float32))
            acc[v]["under"].append(under)
            acc[v]["min_cost"].append(np.where(finite, min_cost_np, np.nan).astype(np.float32))
            acc[v]["finite"].append(finite.astype(np.float32))
            acc[v]["improved"].append((finite & (min_cost_np < targets)).astype(np.float32))

    out: Dict[str, float] = {"diag/available": 1.0}
    out["diag/oracle_positive_present_rate"] = float(np.mean([x["diag/oracle_positive_present_rate"] for x in positive_meta]))
    out["diag/positive_slots_mean"] = float(np.mean([x["diag/positive_slots_mean"] for x in positive_meta]))
    out["diag/positive_per_pair_requested"] = float(positive_per_pair)
    for v in variants:
        accepted = np.concatenate(acc[v]["accepted"])
        path_true = np.concatenate(acc[v]["path_true"])
        finite = np.concatenate(acc[v]["finite"])
        improved = np.concatenate(acc[v]["improved"])
        under = np.concatenate(acc[v]["under"])
        min_cost = np.concatenate(acc[v]["min_cost"])
        n_acc = float(accepted.sum())
        precision = float(path_true.sum() / max(n_acc, 1.0))
        fpr_proxy = float(1.0 - precision) if n_acc > 0 else float("nan")
        out[f"diag/{v}/certified_rate"] = float(finite.mean())
        out[f"diag/{v}/accepted_rate"] = float(accepted.mean())
        out[f"diag/{v}/shortcut_improved_rate"] = float(improved.mean())
        out[f"diag/{v}/path_precision_proxy"] = precision
        out[f"diag/{v}/fpr_proxy"] = fpr_proxy
        out[f"diag/{v}/under_mean"] = float(np.nanmean(under))
        out[f"diag/{v}/min_cost_mean"] = float(np.nanmean(min_cost))
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg["env_name"] = args.env
    cfg["seed"] = int(args.seed)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dataset, _ = D4RLGCRLDataset.from_d4rl(
        args.env,
        normalize_obs=bool(cfg["data"].get("normalize_obs", True)),
        max_trajectories=cfg["data"].get("max_trajectories", None),
    )
    train_ids, cal_ids, val_ids = dataset.split_trajectory_ids(
        float(cfg["data"].get("calibration_split", 0.1)),
        float(cfg["data"].get("validation_split", 0.1)),
        int(args.seed),
    )
    split_ids = {"train": train_ids, "cal": cal_ids, "val": val_ids}[args.diag_split]
    split_flat = dataset.flat_indices_for_episodes(split_ids)
    rng = np.random.default_rng(args.seed + 909)

    ref_max = args.arrival_ref_max
    if ref_max is None:
        ref_max = int(cfg["knn"].get("arrival_ref_size", 200000))
    ref_idx = split_flat if len(split_flat) <= ref_max else rng.choice(split_flat, size=ref_max, replace=False).astype(np.int64)

    knn_index = RepresentationKNNIndex(
        states=dataset.flat_states,
        states_raw=dataset.flat_states_raw,
        candidate_indices=split_flat,  # keep all diagnostic split states so injected positives are present
        ref_indices=ref_idx,
        feature_indices=cfg["knn"].get("feature_indices", None),
        arrival_neighbor_k=int(cfg["knn"].get("arrival_neighbor_k", 32)),
        arrival_min_support=int(cfg["knn"].get("arrival_min_support", 8)),
        arrival_radius_quantile=float(cfg["knn"].get("arrival_radius_quantile", 0.95)),
        backend=str(cfg["knn"].get("backend", "auto")),
        chunk_size=int(cfg["knn"].get("chunk_size", 4096)),
        cache_path=None,
    )

    model, calib = load_distance(args.distance_ckpt, cfg, dataset.obs_dim, device)
    if args.calibration_npz:
        calib = CalibrationState.load(args.calibration_npz)

    out = run_corrected_diagnostics(
        dataset=dataset,
        diag_ids=split_ids,
        ensemble=model,
        knn_index=knn_index,
        calib=calib,
        cfg=cfg,
        device=device,
        rng=rng,
        num_batches=int(args.num_batches or cfg.get("diagnostics", {}).get("num_batches", 32)),
        batch_size=int(args.batch_size or cfg.get("diagnostics", {}).get("batch_size", 256)),
        M=int(args.candidate_M or cfg["cts"].get("candidate_num_M_eval", 128)),
        positive_per_pair=int(args.positive_per_pair),
    )
    out.update({
        "env_name": args.env,
        "seed": int(args.seed),
        "diag_split": args.diag_split,
        "num_diag_episodes": int(len(split_ids)),
        "num_candidate_states": int(len(split_flat)),
        "num_ref_states": int(len(ref_idx)),
        "q_dist_mean": float(np.mean(calib.q_dist)),
        "q_dist": [float(x) for x in calib.q_dist],
        "q_comp": float(calib.q_comp),
        "b_search": float(calib.b_search),
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
