from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

from .core import conservative_distance, cts_shortcut_cost, ensemble_predict_heads
from .models import TemporalDistanceEnsemble


@dataclass
class CalibrationState:
    q_dist: np.ndarray
    q_comp: float
    b_search: float
    delta: float

    @classmethod
    def zeros(cls, ensemble_size: int, delta: float) -> "CalibrationState":
        return cls(q_dist=np.zeros(ensemble_size, dtype=np.float32), q_comp=0.0, b_search=0.0, delta=float(delta))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, q_dist=self.q_dist, q_comp=np.asarray(self.q_comp, dtype=np.float32),
                            b_search=np.asarray(self.b_search, dtype=np.float32), delta=np.asarray(self.delta, dtype=np.float32))

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationState":
        data = np.load(path)
        return cls(q_dist=data["q_dist"].astype(np.float32), q_comp=float(data["q_comp"]),
                   b_search=float(data["b_search"]), delta=float(data["delta"]))

    def as_dict(self) -> Dict[str, float | list]:
        return {"q_dist": self.q_dist.tolist(), "q_comp": float(self.q_comp), "b_search": float(self.b_search), "delta": float(self.delta)}


def _quantile_high(x: np.ndarray, level: float) -> float:
    if x.size == 0:
        return 0.0
    level = float(np.clip(level, 0.0, 1.0))
    return float(np.quantile(x, level))


@torch.no_grad()
def calibrate_underestimation(ensemble: TemporalDistanceEnsemble, dataset, cal_ids: Sequence[int], cfg: Dict,
                              device: torch.device | str, rng: np.random.Generator) -> np.ndarray:
    n = int(cfg["calibration"].get("num_pairs", 50000))
    bs = min(4096, n)
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    delta = float(cfg["cts"].get("confidence_delta", 0.1))
    residuals = []
    remaining = n
    while remaining > 0:
        cur = min(bs, remaining)
        batch = dataset.sample_mc_pairs(cal_ids, cur, max_h, rng)
        pred = ensemble_predict_heads(ensemble, batch["states"], batch["goals"], device=device,
                                      chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)))
        target = torch.as_tensor(batch["targets"], device=pred.device, dtype=torch.float32)[None, :]
        res = torch.clamp(target - pred, min=0.0).detach().cpu().numpy()
        residuals.append(res)
        remaining -= cur
    residuals_np = np.concatenate(residuals, axis=1)
    q = np.quantile(residuals_np, 1.0 - delta, axis=1).astype(np.float32)
    return q


@torch.no_grad()
def calibrate_composition(ensemble: TemporalDistanceEnsemble, dataset, cal_ids: Sequence[int], q_dist: np.ndarray,
                          cfg: Dict, device: torch.device | str, rng: np.random.Generator) -> float:
    if not cfg["cts"].get("composition_calibration", True):
        return 0.0
    n = int(cfg["calibration"].get("num_triplets", 50000))
    bs = min(4096, n)
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    delta = float(cfg["cts"].get("confidence_delta", 0.1))
    residuals = []
    remaining = n
    while remaining > 0:
        cur = min(bs, remaining)
        batch = dataset.sample_triplets(cal_ids, cur, max_h, rng)
        U_s_m = conservative_distance(ensemble, batch["states"], batch["middles"], q_dist, device=device,
                                      chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)),
                                      use_calibration=True)
        U_m_g = conservative_distance(ensemble, batch["middles"], batch["goals"], q_dist, device=device,
                                      chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)),
                                      use_calibration=True)
        target = torch.as_tensor(batch["targets"], device=U_s_m.device, dtype=torch.float32)
        res = torch.clamp(target - (U_s_m + U_m_g), min=0.0).detach().cpu().numpy()
        residuals.append(res)
        remaining -= cur
    residuals_np = np.concatenate(residuals, axis=0)
    return _quantile_high(residuals_np, 1.0 - delta)


@torch.no_grad()
def calibrate_search_bias(ensemble: TemporalDistanceEnsemble, dataset, cal_ids: Sequence[int], knn_index, q_dist: np.ndarray,
                          q_comp: float, cfg: Dict, device: torch.device | str, rng: np.random.Generator) -> float:
    mode = str(cfg["cts"].get("search_correction", "empirical")).lower()
    if mode in {"none", "false", "0"}:
        return 0.0
    n = int(cfg["calibration"].get("num_search_pairs", 20000))
    M = int(cfg["calibration"].get("search_candidate_M", cfg["cts"].get("candidate_num_M_train", 32)))
    bs = min(1024, n)
    max_h = int(cfg["distance_train"].get("max_pair_horizon", 1000))
    delta = float(cfg["cts"].get("confidence_delta", 0.1))
    residuals = []
    remaining = n
    while remaining > 0:
        cur = min(bs, remaining)
        batch = dataset.sample_mc_pairs(cal_ids, cur, max_h, rng)
        cand = knn_index.sample_candidate_local_indices(cur, M, rng)
        costs, _ = cts_shortcut_cost(batch["states"], batch["goals"], cand, ensemble, knn_index, q_dist,
                                     q_comp, 0.0, cfg, device=device, variant="full",
                                     chunk_size=int(cfg["distance_train"].get("chunk_size", 65536)))
        min_cost = costs.min(dim=1).values
        target = torch.as_tensor(batch["targets"], device=min_cost.device, dtype=torch.float32)
        finite = torch.isfinite(min_cost)
        # If no shortcut is certified, residual is zero: no optimistic selected shortcut exists.
        res = torch.zeros_like(target)
        res[finite] = torch.clamp(target[finite] - min_cost[finite], min=0.0)
        residuals.append(res.detach().cpu().numpy())
        remaining -= cur
    residuals_np = np.concatenate(residuals, axis=0)
    return _quantile_high(residuals_np, 1.0 - delta)


@torch.no_grad()
def run_full_calibration(ensemble: TemporalDistanceEnsemble, dataset, cal_ids: Sequence[int], knn_index,
                         cfg: Dict, device: torch.device | str, rng: np.random.Generator) -> CalibrationState:
    if len(cal_ids) == 0:
        return CalibrationState.zeros(ensemble.ensemble_size, float(cfg["cts"].get("confidence_delta", 0.1)))
    q_dist = calibrate_underestimation(ensemble, dataset, cal_ids, cfg, device, rng)
    q_comp = calibrate_composition(ensemble, dataset, cal_ids, q_dist, cfg, device, rng)
    b_search = calibrate_search_bias(ensemble, dataset, cal_ids, knn_index, q_dist, q_comp, cfg, device, rng)
    return CalibrationState(q_dist=q_dist, q_comp=float(q_comp), b_search=float(b_search),
                            delta=float(cfg["cts"].get("confidence_delta", 0.1)))
