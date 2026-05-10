from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from cts.calibration import run_full_calibration
from cts.config import DEFAULT_CONFIG
from cts.core import cts_backup_target
from cts.data import D4RLGCRLDataset, ObservationNormalizer, Trajectory
from cts.knn import RepresentationKNNIndex
from cts.models import TemporalDistanceEnsemble
from cts.train import train_bc_policy, train_distance_ensemble
from cts.utils import JsonlLogger, set_seed


def make_synthetic_dataset(n_traj=8, T=32, obs_dim=4, act_dim=2):
    rng = np.random.default_rng(0)
    raws = []
    acts = []
    for _ in range(n_traj):
        s = rng.normal(size=(1, obs_dim)).astype(np.float32)
        states = [s[0]]
        actions = []
        for _t in range(T):
            a = rng.normal(scale=0.1, size=(act_dim,)).astype(np.float32)
            delta = np.zeros(obs_dim, dtype=np.float32)
            delta[:act_dim] = a
            s = s + delta[None] + rng.normal(scale=0.01, size=(1, obs_dim)).astype(np.float32)
            actions.append(a)
            states.append(s[0].copy())
        raws.append(np.asarray(states, dtype=np.float32))
        acts.append(np.asarray(actions, dtype=np.float32))
    all_states = np.concatenate(raws, axis=0)
    norm = ObservationNormalizer.fit(all_states, enabled=True)
    trajs = [Trajectory(states=norm.transform(raws[i]), states_raw=raws[i], actions=acts[i]) for i in range(n_traj)]
    return D4RLGCRLDataset(trajs, norm)


def main():
    set_seed(0)
    cfg = DEFAULT_CONFIG.copy()
    cfg = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    cfg["seed"] = 0
    cfg["model"]["hidden_dims"] = [64, 64]
    cfg["model"]["ensemble_size"] = 2
    cfg["distance_train"]["total_steps"] = 5
    cfg["distance_train"]["warmup_steps_before_cts_backup"] = 3
    cfg["distance_train"]["batch_size"] = 8
    cfg["distance_train"]["cts_batch_size"] = 8
    cfg["distance_train"]["calibration_interval"] = 3
    cfg["distance_train"]["checkpoint_interval"] = 5
    cfg["distance_train"]["log_interval"] = 1
    cfg["bc_train"]["total_steps"] = 5
    cfg["bc_train"]["batch_size"] = 8
    cfg["bc_train"]["log_interval"] = 1
    cfg["knn"]["candidate_pool_size"] = 64
    cfg["knn"]["arrival_ref_size"] = 128
    cfg["knn"]["arrival_neighbor_k"] = 4
    cfg["knn"]["arrival_min_support"] = 2
    cfg["knn"]["backend"] = "numpy"
    cfg["calibration"]["num_pairs"] = 16
    cfg["calibration"]["num_triplets"] = 16
    cfg["calibration"]["num_search_pairs"] = 8
    cfg["diagnostics"]["num_batches"] = 1
    cfg["diagnostics"]["batch_size"] = 4
    cfg["cts"]["candidate_num_M_train"] = 4
    cfg["cts"]["candidate_num_M_eval"] = 4
    ds = make_synthetic_dataset()
    train_ids, cal_ids, val_ids = ds.split_trajectory_ids(0.25, 0.25, 0)
    rng = np.random.default_rng(0)
    train_flat = ds.flat_indices_for_episodes(train_ids)
    cand = train_flat[:64]
    ref = train_flat[:128] if len(train_flat) >= 128 else train_flat
    with tempfile.TemporaryDirectory() as td:
        knn = RepresentationKNNIndex(ds.flat_states, ds.flat_states_raw, cand, ref, arrival_neighbor_k=4,
                                     arrival_min_support=2, backend="numpy", cache_path=Path(td) / "knn.npz")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        with JsonlLogger(Path(td) / "metrics.jsonl") as logger:
            ens, calib = train_distance_ensemble(cfg, ds, train_ids, cal_ids, val_ids, knn, td, device, logger)
            pol = train_bc_policy(cfg, ds, train_ids, td, device, logger)
        batch = ds.sample_cross_pairs(train_flat, 4, rng)
        candidates = knn.sample_candidate_local_indices(4, 4, rng)
        y, stats, costs, aux = cts_backup_target(batch["states"], batch["goals"], np.full(4, 100.0, dtype=np.float32),
                                                 candidates, ens, knn, calib.q_dist, calib.q_comp, calib.b_search,
                                                 cfg, device, variant="full")
        assert y.shape[0] == 4
        assert costs.shape == (4, 4)
    print("smoke_synthetic passed")


if __name__ == "__main__":
    main()
