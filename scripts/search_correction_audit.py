#!/usr/bin/env python3
"""Audit empirical selection-bias / b_search residuals for CTS.

The previous experiments showed a strong min-over-M effect, while the trained calibration files had
b_search=0.  This script does not change training.  It recomputes residuals on held-out pairs:

    residual = [observed_same_trajectory_cost - min_z C_variant(s,z,g)]_+

for multiple M and variants.  It reports quantiles that should be compared against the stored
b_search.  If pointwise/tube residual quantiles increase with M, winner's curse is present even if
full CTS b_search remains zero.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from cts.calibration import CalibrationState
from cts.config import load_config
from cts.core import cts_shortcut_cost
from cts.data import D4RLGCRLDataset
from cts.knn import RepresentationKNNIndex, choose_subset
from cts.models import TemporalDistanceEnsemble
from cts.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("CTS search-correction / winner's-curse audit")
    p.add_argument("--config", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--distance_ckpt", required=True)
    p.add_argument("--calibration_npz", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--diag_split", choices=["val", "cal", "train"], default="val")
    p.add_argument("--candidate_pool_split", choices=["train", "val", "all"], default="train")
    p.add_argument("--candidate_pool_max", type=int, default=None)
    p.add_argument("--arrival_ref_max", type=int, default=None)
    p.add_argument("--variants", type=str, default="pointwise,tube,calibrated_pointwise,full")
    p.add_argument("--M_list", type=str, default="16,64,128,256")
    p.add_argument("--num_pairs", type=int, default=4096)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_pair_horizon", type=int, default=None)
    p.add_argument("--min_improvement", type=float, default=0.0)
    p.add_argument("--qdist_scale", type=float, default=1.0)
    p.add_argument("--qcomp_scale", type=float, default=1.0)
    p.add_argument("--bsearch_scale", type=float, default=1.0)
    return p.parse_args()


def parse_csv(x: str) -> List[str]:
    return [v.strip() for v in str(x).split(",") if v.strip()]


def parse_ints(x: str) -> List[int]:
    return [int(v.strip()) for v in str(x).split(",") if v.strip()]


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


def build_context(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    cfg["env_name"] = args.env
    cfg["seed"] = int(args.seed)
    set_seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(int(args.seed) + 240707)
    dataset, _env = D4RLGCRLDataset.from_d4rl(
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
    return {
        "cfg": cfg,
        "device": device,
        "rng": rng,
        "dataset": dataset,
        "diag_ids": diag_ids,
        "model": model,
        "calib": calib,
        "raw_calib": raw_calib,
        "knn_index": knn_index,
        "pool_flat": pool_flat,
        "ref_idx": ref_idx,
    }


def finite_quantiles(x: np.ndarray, qs: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"q{int(q * 100):02d}": math.nan for q in qs}
    return {f"q{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs}


@torch.no_grad()
def audit_variant_M(ctx: Dict[str, Any], variant: str, M: int, args: argparse.Namespace) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cfg = ctx["cfg"]
    dataset = ctx["dataset"]
    rng = ctx["rng"]
    device = ctx["device"]
    max_h = int(args.max_pair_horizon or cfg["distance_train"].get("max_pair_horizon", 1000))
    n = int(args.num_pairs)
    bs = max(1, int(args.batch_size))
    residuals: List[np.ndarray] = []
    margins: List[np.ndarray] = []
    min_costs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    finite_rates: List[float] = []
    accepted_rates: List[float] = []
    support_rates: List[float] = []
    selected_U: List[np.ndarray] = []
    selected_cont: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []
    remaining = n
    while remaining > 0:
        cur = min(bs, remaining)
        batch = dataset.sample_mc_pairs(ctx["diag_ids"], cur, max_h, rng, with_meta=True)
        cand = ctx["knn_index"].sample_candidate_local_indices(cur, int(M), rng)
        costs, aux = cts_shortcut_cost(
            batch["states"], batch["goals"], cand, ctx["model"], ctx["knn_index"],
            ctx["calib"].q_dist, ctx["calib"].q_comp, ctx["calib"].b_search,
            cfg, device=device, variant=variant, chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)),
        )
        costs_np = costs.detach().cpu().numpy()
        finite = np.isfinite(costs_np)
        any_finite = finite.any(axis=1)
        # Use nanargmin safely by replacing inf with large number.
        safe = np.where(finite, costs_np, np.inf)
        min_cost = np.min(safe, axis=1)
        min_cost[~any_finite] = np.inf
        target = batch["targets"].astype(np.float32)
        res = np.zeros_like(target, dtype=np.float32)
        res[any_finite] = np.maximum(0.0, target[any_finite] - min_cost[any_finite])
        margin = target - min_cost
        accepted = any_finite & ((min_cost + float(args.min_improvement)) < target)
        residuals.append(res)
        margins.append(margin)
        min_costs.append(min_cost)
        targets.append(target)
        finite_rates.append(float(any_finite.mean()))
        accepted_rates.append(float(accepted.mean()))
        support_mask = aux.get("support_mask", None)
        if support_mask is not None:
            support_rates.append(float(support_mask.detach().float().mean().cpu().item()))
        U = aux.get("U_s_z", None)
        C = aux.get("cont", None)
        if U is not None and C is not None:
            U_np = U.detach().cpu().numpy()
            C_np = C.detach().cpu().numpy()
            # selected component values
            j = np.argmin(safe, axis=1)
            selected_U.append(U_np[np.arange(cur), j])
            selected_cont.append(C_np[np.arange(cur), j])
        # Store a lightweight sample of records for debugging; avoid huge JSON.
        sample_lim = min(16, cur)
        for r in range(sample_lim):
            records.append({
                "variant": variant,
                "M": int(M),
                "target": float(target[r]),
                "min_cost": float(min_cost[r]) if np.isfinite(min_cost[r]) else math.inf,
                "residual": float(res[r]),
                "margin": float(margin[r]) if np.isfinite(margin[r]) else -math.inf,
                "accepted": bool(accepted[r]),
                "any_finite": bool(any_finite[r]),
            })
        remaining -= cur

    residual_np = np.concatenate(residuals, axis=0)
    margin_np = np.concatenate(margins, axis=0)
    min_cost_np = np.concatenate(min_costs, axis=0)
    target_np = np.concatenate(targets, axis=0)
    accepted_np = np.isfinite(min_cost_np) & ((min_cost_np + float(args.min_improvement)) < target_np)
    q = finite_quantiles(residual_np, [0.5, 0.8, 0.9, 0.95, 0.99])
    mq = finite_quantiles(margin_np, [0.5, 0.8, 0.9, 0.95, 0.99])
    summary: Dict[str, Any] = {
        "variant": variant,
        "M": int(M),
        "num_pairs": int(n),
        "finite_rate": float(np.mean(finite_rates)),
        "accepted_rate": float(accepted_np.mean()),
        "support_fraction_mean": float(np.mean(support_rates)) if support_rates else math.nan,
        "residual_mean": float(np.mean(residual_np)),
        "residual_positive_rate": float(np.mean(residual_np > 0)),
        "residual_q50": q["q50"],
        "residual_q80": q["q80"],
        "residual_q90": q["q90"],
        "residual_q95": q["q95"],
        "residual_q99": q["q99"],
        "target_mean": float(np.mean(target_np)),
        "min_cost_mean_finite": float(np.mean(min_cost_np[np.isfinite(min_cost_np)])) if np.isfinite(min_cost_np).any() else math.nan,
        "margin_mean_finite": float(np.mean(margin_np[np.isfinite(margin_np)])) if np.isfinite(margin_np).any() else math.nan,
        "margin_q50": mq["q50"],
        "margin_q80": mq["q80"],
        "margin_q90": mq["q90"],
        "margin_q95": mq["q95"],
        "margin_q99": mq["q99"],
        "selected_U_s_z_mean": float(np.mean(np.concatenate(selected_U))) if selected_U else math.nan,
        "selected_cont_mean": float(np.mean(np.concatenate(selected_cont))) if selected_cont else math.nan,
    }
    return summary, records


def main() -> None:
    args = parse_args()
    t0 = time.time()
    variants = parse_csv(args.variants)
    M_list = parse_ints(args.M_list)
    ctx = build_context(args)
    summaries: List[Dict[str, Any]] = []
    debug_records: List[Dict[str, Any]] = []
    for M in M_list:
        for variant in variants:
            summary, records = audit_variant_M(ctx, variant, int(M), args)
            summary.update({
                "env_name": args.env,
                "seed": int(args.seed),
                "diag_split": args.diag_split,
                "candidate_pool_split": args.candidate_pool_split,
                "qdist_scale": float(args.qdist_scale),
                "qcomp_scale": float(args.qcomp_scale),
                "bsearch_scale": float(args.bsearch_scale),
                "q_dist_raw_mean": float(np.mean(ctx["raw_calib"].q_dist)),
                "q_dist_scaled_mean": float(np.mean(ctx["calib"].q_dist)),
                "q_comp_raw": float(ctx["raw_calib"].q_comp),
                "q_comp_scaled": float(ctx["calib"].q_comp),
                "b_search_raw": float(ctx["raw_calib"].b_search),
                "b_search_scaled": float(ctx["calib"].b_search),
                "tube_radius_knn_standardized": float(getattr(ctx["knn_index"], "radius", math.nan)),
            })
            summaries.append(summary)
            debug_records.extend(records)
            print(json.dumps(summary, sort_keys=True), flush=True)
    meta = {
        "env_name": args.env,
        "seed": int(args.seed),
        "device": str(ctx["device"]),
        "variants": variants,
        "M_list": M_list,
        "num_candidate_states": int(len(ctx["pool_flat"])),
        "num_ref_states": int(len(ctx["ref_idx"])),
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({"meta": meta, "summary_rows": summaries, "debug_records": debug_records[:1000]}, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
