from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .models import TemporalDistanceEnsemble
from .utils import to_device


def huber_or_mse(pred: torch.Tensor, target: torch.Tensor, loss_type: str = "huber") -> torch.Tensor:
    if target.shape != pred.shape:
        target = target.expand_as(pred)
    if loss_type == "mse":
        return F.mse_loss(pred, target)
    if loss_type == "l1":
        return F.l1_loss(pred, target)
    return F.smooth_l1_loss(pred, target)


def upper_cvar(values: torch.Tensor, q: float, dim: int = -1) -> torch.Tensor:
    """Mean of the largest (1-q) fraction. q=0.8 => top 20% mean."""
    if not 0 <= q < 1:
        raise ValueError(f"cvar q must be in [0,1), got {q}")
    n = values.shape[dim]
    k = max(1, int(np.ceil((1.0 - q) * n)))
    top = torch.topk(values, k=k, dim=dim, largest=True, sorted=False).values
    return top.mean(dim=dim)


@torch.no_grad()
def ensemble_predict_heads(ensemble: TemporalDistanceEnsemble, states, goals, device: torch.device | str,
                           chunk_size: int = 65536) -> torch.Tensor:
    states_t = to_device(states, device, torch.float32)
    goals_t = to_device(goals, device, torch.float32)
    lead_shape = states_t.shape[:-1]
    s_flat = states_t.reshape(-1, states_t.shape[-1])
    g_flat = goals_t.reshape(-1, goals_t.shape[-1])
    outs = []
    for start in range(0, s_flat.shape[0], chunk_size):
        end = min(start + chunk_size, s_flat.shape[0])
        outs.append(ensemble(s_flat[start:end], g_flat[start:end]).detach())
    pred = torch.cat(outs, dim=1)
    return pred.reshape(ensemble.ensemble_size, *lead_shape)


@torch.no_grad()
def conservative_distance(ensemble: TemporalDistanceEnsemble, states, goals, q_dist, device: torch.device | str,
                          chunk_size: int = 65536, use_calibration: bool = True) -> torch.Tensor:
    pred = ensemble_predict_heads(ensemble, states, goals, device=device, chunk_size=chunk_size)
    if use_calibration:
        q = to_device(q_dist, pred.device, torch.float32).reshape(-1, *([1] * (pred.ndim - 1)))
        pred = pred + q
    return pred.max(dim=0).values


@torch.no_grad()
def mean_distance(ensemble: TemporalDistanceEnsemble, states, goals, device: torch.device | str,
                  chunk_size: int = 65536) -> torch.Tensor:
    pred = ensemble_predict_heads(ensemble, states, goals, device=device, chunk_size=chunk_size)
    return pred.mean(dim=0)


def variant_flags(variant: str) -> Dict[str, bool | str]:
    variant = variant.lower()
    if variant == "pointwise":
        return {"use_calibration": False, "use_arrival": False, "use_q_comp": False, "use_b_search": False}
    if variant == "tube":
        return {"use_calibration": False, "use_arrival": True, "use_q_comp": False, "use_b_search": False}
    if variant == "calibrated_pointwise":
        return {"use_calibration": True, "use_arrival": False, "use_q_comp": True, "use_b_search": True}
    if variant == "full" or variant == "cts":
        return {"use_calibration": True, "use_arrival": True, "use_q_comp": True, "use_b_search": True}
    if variant == "full_no_search":
        return {"use_calibration": True, "use_arrival": True, "use_q_comp": True, "use_b_search": False}
    if variant == "full_no_comp":
        return {"use_calibration": True, "use_arrival": True, "use_q_comp": False, "use_b_search": True}
    if variant == "mean_tube":
        return {"use_calibration": True, "use_arrival": True, "use_q_comp": True, "use_b_search": True, "risk": "mean"}
    raise ValueError(f"Unknown CTS variant: {variant}")


@torch.no_grad()
def cts_shortcut_cost(states, goals, candidate_local_indices: np.ndarray, ensemble: TemporalDistanceEnsemble,
                      knn_index, q_dist, q_comp: float, b_search: float, cfg: Dict,
                      device: torch.device | str, variant: str = "full", chunk_size: int = 65536) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute C_CTS^+(s,z,g) for a batch.

    Args:
        states: [B, obs_dim] normalized states.
        goals: [B, obs_dim] normalized final goals.
        candidate_local_indices: [B, M] local rows in knn_index candidate pool.
    Returns:
        costs: [B, M] tensor on device.
        aux: tensors including support mask and components.
    """
    flags = variant_flags(variant)
    use_cal = bool(flags.get("use_calibration", True))
    use_arrival = bool(flags.get("use_arrival", True))
    use_q_comp = bool(flags.get("use_q_comp", True))
    use_b_search = bool(flags.get("use_b_search", True))
    risk = str(flags.get("risk", cfg.get("cts", {}).get("arrival_risk", "cvar"))).lower()

    states_t = to_device(states, device, torch.float32)
    goals_t = to_device(goals, device, torch.float32)
    B = states_t.shape[0]
    cand_idx = np.asarray(candidate_local_indices, dtype=np.int64)
    if cand_idx.ndim != 2 or cand_idx.shape[0] != B:
        raise ValueError(f"candidate_local_indices must be [B,M], got {cand_idx.shape}, B={B}")
    M = cand_idx.shape[1]

    cand_states_np = knn_index.get_candidate_states(cand_idx)  # [B,M,D]
    cand_states_t = to_device(cand_states_np, device, torch.float32)

    s_rep = states_t[:, None, :].expand(B, M, states_t.shape[-1])
    g_rep = goals_t[:, None, :].expand(B, M, goals_t.shape[-1])

    U_s_z = conservative_distance(ensemble, s_rep, cand_states_t, q_dist, device=device,
                                  chunk_size=chunk_size, use_calibration=use_cal)

    if use_arrival:
        tube_states_np, tube_valid_np = knn_index.get_tube(cand_idx)
        # tube_states: [B,M,k,D]; goals expanded to [B,M,k,D]
        tube_states_t = to_device(tube_states_np, device, torch.float32)
        k = tube_states_t.shape[2]
        goals_tube = goals_t[:, None, None, :].expand(B, M, k, goals_t.shape[-1])
        U_x_g = conservative_distance(ensemble, tube_states_t, goals_tube, q_dist, device=device,
                                      chunk_size=chunk_size, use_calibration=use_cal)
        if risk == "mean":
            cont = U_x_g.mean(dim=-1)
        elif risk == "max":
            cont = U_x_g.max(dim=-1).values
        else:
            cont = upper_cvar(U_x_g, q=float(cfg.get("cts", {}).get("cvar_quantile", 0.8)), dim=-1)
        support_mask = to_device(tube_valid_np, device, torch.bool)
    else:
        cont = conservative_distance(ensemble, cand_states_t, g_rep, q_dist, device=device,
                                     chunk_size=chunk_size, use_calibration=use_cal)
        support_mask = torch.ones((B, M), dtype=torch.bool, device=states_t.device)

    add = 0.0
    if use_q_comp:
        add += float(q_comp)
    if use_b_search:
        add += float(b_search)
    costs = U_s_z + cont + add

    hmax = float(cfg.get("distance_train", {}).get("horizon_clip", np.inf))
    if cfg.get("cts", {}).get("hmax_certification", True) and np.isfinite(hmax):
        support_mask = support_mask & (U_s_z < hmax) & (cont < hmax)
    inf = torch.full_like(costs, float("inf"))
    costs = torch.where(support_mask, costs, inf)
    aux = {"support_mask": support_mask, "U_s_z": U_s_z, "cont": cont}
    return costs, aux


@torch.no_grad()
def cts_backup_target(states, goals, y_data, candidate_local_indices: np.ndarray,
                      ensemble: TemporalDistanceEnsemble, knn_index, q_dist, q_comp: float, b_search: float,
                      cfg: Dict, device: torch.device | str, variant: str = "full", chunk_size: int = 65536):
    costs, aux = cts_shortcut_cost(states, goals, candidate_local_indices, ensemble, knn_index, q_dist, q_comp,
                                   b_search, cfg, device, variant=variant, chunk_size=chunk_size)
    y_short = costs.min(dim=1).values
    y_data_t = to_device(y_data, device, torch.float32)
    y = torch.minimum(y_data_t, y_short)
    finite = torch.isfinite(y_short)
    stats = {
        "certified_rate": finite.float().mean().item(),
        "mean_shortcut_cost": y_short[finite].mean().item() if finite.any() else float("nan"),
        "mean_target": y.mean().item(),
        "shortcut_improved_rate": (finite & (y_short < y_data_t)).float().mean().item(),
    }
    return y, stats, costs, aux
