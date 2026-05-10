from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from .calibration import CalibrationState
from .core import cts_shortcut_cost
from .models import TemporalDistanceEnsemble


@torch.no_grad()
def run_shortcut_diagnostics(dataset, val_ids: Sequence[int], ensemble: TemporalDistanceEnsemble, knn_index,
                             calib: CalibrationState, cfg: Dict, device: torch.device | str,
                             rng: np.random.Generator, step: int = 0) -> Dict[str, float]:
    """Offline shortcut diagnostics.

    The path-consistency precision proxy labels a selected subgoal z as executable only when z is
    literally on the same held-out trajectory between s_i and g_j. This undercounts viable
    cross-trajectory stitches, so it should be interpreted as a conservative offline proxy rather
    than the final rollout FPR.
    """
    if len(val_ids) == 0:
        return {"diag/available": 0.0}
    variants: List[str] = list(cfg.get("diagnostics", {}).get("variants", ["pointwise", "tube", "calibrated_pointwise", "full"]))
    num_batches = int(cfg.get("diagnostics", {}).get("num_batches", 32))
    batch_size = int(cfg.get("diagnostics", {}).get("batch_size", 256))
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    M = int(cfg["cts"].get("candidate_num_M_eval", 128))
    chunk_size = int(cfg["distance_train"].get("chunk_size", 65536))

    acc = {v: {"accepted": [], "path_true": [], "under": [], "min_cost": [], "finite": [], "improved": []} for v in variants}
    for _ in range(num_batches):
        batch = dataset.sample_mc_pairs(val_ids, batch_size, max_h, rng, with_meta=True)
        cand = knn_index.sample_candidate_local_indices(batch_size, M, rng)
        cand_global = knn_index.global_indices_from_local(cand)
        cand_ep = dataset.flat_ep[cand_global]
        cand_t = dataset.flat_t[cand_global]
        ep = batch["ep"][:, None]
        i = batch["i"][:, None]
        j = batch["j"][:, None]
        path_true_all = (cand_ep == ep) & (cand_t > i) & (cand_t < j)
        targets = batch["targets"]
        for v in variants:
            costs, _ = cts_shortcut_cost(batch["states"], batch["goals"], cand, ensemble, knn_index,
                                         calib.q_dist, calib.q_comp, calib.b_search, cfg, device=device,
                                         variant=v, chunk_size=chunk_size)
            min_cost, argmin = costs.min(dim=1)
            min_cost_np = min_cost.detach().cpu().numpy()
            argmin_np = argmin.detach().cpu().numpy()
            finite = np.isfinite(min_cost_np)
            # Accepted = certified finite and cheaper than direct observed path. This matches the shortcut use case.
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

    out: Dict[str, float] = {"diag/available": 1.0, "step": float(step)}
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
