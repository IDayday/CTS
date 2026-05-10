from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


class RepresentationKNNIndex:
    """Precomputed arrival tubes for replay-state candidate subgoals.

    Candidate subgoals are sampled from candidate_indices. For each candidate, the tube is the
    k nearest reference replay states in normalized feature space. The support mask is determined
    by the distance to the arrival_min_support-th neighbor relative to a global quantile threshold.
    """

    def __init__(self, states: np.ndarray, states_raw: Optional[np.ndarray], candidate_indices: np.ndarray,
                 ref_indices: np.ndarray, feature_indices=None, arrival_neighbor_k: int = 32,
                 arrival_min_support: int = 8, arrival_radius_quantile: float = 0.95,
                 backend: str = "auto", chunk_size: int = 4096, cache_path: Optional[str | Path] = None):
        self.states = np.asarray(states, dtype=np.float32)
        self.states_raw = np.asarray(states_raw, dtype=np.float32) if states_raw is not None else None
        self.candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
        self.ref_indices = np.asarray(ref_indices, dtype=np.int64)
        self.feature_indices = feature_indices
        self.arrival_neighbor_k = int(arrival_neighbor_k)
        self.arrival_min_support = int(arrival_min_support)
        self.arrival_radius_quantile = float(arrival_radius_quantile)
        self.backend = backend
        self.chunk_size = int(chunk_size)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._fit_or_load()

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_indices.shape[0])

    def _features(self, x: np.ndarray) -> np.ndarray:
        if self.feature_indices is not None:
            x = x[:, np.asarray(self.feature_indices, dtype=np.int64)]
        return x.astype(np.float32)

    def _standardize_fit(self, ref_feat: np.ndarray) -> None:
        self.feat_mean = ref_feat.mean(axis=0, keepdims=True).astype(np.float32)
        self.feat_std = (ref_feat.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)

    def _standardize(self, feat: np.ndarray) -> np.ndarray:
        return ((feat - self.feat_mean) / self.feat_std).astype(np.float32)

    def _fit_or_load(self) -> None:
        if self.cache_path is not None and self.cache_path.exists():
            data = np.load(self.cache_path, allow_pickle=True)
            if (data["candidate_indices"].shape == self.candidate_indices.shape and
                    np.all(data["candidate_indices"] == self.candidate_indices) and
                    int(data["arrival_neighbor_k"]) == self.arrival_neighbor_k):
                self.tube_indices = data["tube_indices"].astype(np.int64)
                self.tube_distances = data["tube_distances"].astype(np.float32)
                self.tube_valid = data["tube_valid"].astype(bool)
                self.radius = float(data["radius"])
                self.feat_mean = data["feat_mean"].astype(np.float32)
                self.feat_std = data["feat_std"].astype(np.float32)
                return

        ref_feat = self._features(self.states[self.ref_indices])
        cand_feat = self._features(self.states[self.candidate_indices])
        self._standardize_fit(ref_feat)
        ref_feat = self._standardize(ref_feat)
        cand_feat = self._standardize(cand_feat)
        dists, local_ref = self._compute_knn(cand_feat, ref_feat, self.arrival_neighbor_k)
        self.tube_indices = self.ref_indices[local_ref].astype(np.int64)
        self.tube_distances = dists.astype(np.float32)
        support_col = max(0, min(self.arrival_min_support - 1, self.arrival_neighbor_k - 1))
        if self.arrival_radius_quantile >= 1.0:
            self.radius = float("inf")
        else:
            self.radius = float(np.quantile(self.tube_distances[:, support_col], self.arrival_radius_quantile))
        self.tube_valid = self.tube_distances[:, support_col] <= self.radius
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.cache_path,
                candidate_indices=self.candidate_indices,
                ref_indices=self.ref_indices,
                tube_indices=self.tube_indices,
                tube_distances=self.tube_distances,
                tube_valid=self.tube_valid,
                radius=np.asarray(self.radius, dtype=np.float32),
                feat_mean=self.feat_mean,
                feat_std=self.feat_std,
                arrival_neighbor_k=np.asarray(self.arrival_neighbor_k, dtype=np.int32),
            )

    def _compute_knn(self, queries: np.ndarray, refs: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        backend = self.backend.lower()
        if backend in {"auto", "faiss"}:
            try:
                import faiss  # type: ignore
                index = faiss.IndexFlatL2(refs.shape[1])
                index.add(refs.astype(np.float32))
                d2, idx = index.search(queries.astype(np.float32), k)
                return np.sqrt(np.maximum(d2, 0.0)).astype(np.float32), idx.astype(np.int64)
            except Exception:
                if backend == "faiss":
                    raise
        if backend in {"auto", "sklearn"}:
            try:
                from sklearn.neighbors import NearestNeighbors  # type: ignore
                nn = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean", n_jobs=-1)
                nn.fit(refs)
                dists, idx = nn.kneighbors(queries, return_distance=True)
                return dists.astype(np.float32), idx.astype(np.int64)
            except Exception:
                if backend == "sklearn":
                    raise
        # Pure NumPy fallback. It is slower but dependency-free.
        dists_out = np.empty((queries.shape[0], k), dtype=np.float32)
        idx_out = np.empty((queries.shape[0], k), dtype=np.int64)
        ref_norm = np.sum(refs * refs, axis=1)[None, :]
        for start in range(0, queries.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, queries.shape[0])
            q = queries[start:end]
            q_norm = np.sum(q * q, axis=1)[:, None]
            d2 = q_norm + ref_norm - 2.0 * q @ refs.T
            d2 = np.maximum(d2, 0.0)
            part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            part_d = np.take_along_axis(d2, part, axis=1)
            order = np.argsort(part_d, axis=1)
            idx = np.take_along_axis(part, order, axis=1)
            dist = np.sqrt(np.take_along_axis(part_d, order, axis=1))
            idx_out[start:end] = idx
            dists_out[start:end] = dist.astype(np.float32)
        return dists_out, idx_out

    def sample_candidate_local_indices(self, batch_size: int, M: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.num_candidates, size=(batch_size, M), endpoint=False, dtype=np.int64)

    def get_candidate_states(self, local_indices: np.ndarray) -> np.ndarray:
        local_indices = np.asarray(local_indices, dtype=np.int64)
        return self.states[self.candidate_indices[local_indices]].astype(np.float32)

    def get_candidate_states_raw(self, local_indices: np.ndarray) -> np.ndarray:
        if self.states_raw is None:
            return self.get_candidate_states(local_indices)
        local_indices = np.asarray(local_indices, dtype=np.int64)
        return self.states_raw[self.candidate_indices[local_indices]].astype(np.float32)

    def get_tube(self, local_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        local_indices = np.asarray(local_indices, dtype=np.int64)
        tube_idx = self.tube_indices[local_indices]
        valid = self.tube_valid[local_indices]
        return self.states[tube_idx].astype(np.float32), valid.astype(bool)

    def global_indices_from_local(self, local_indices: np.ndarray) -> np.ndarray:
        local_indices = np.asarray(local_indices, dtype=np.int64)
        return self.candidate_indices[local_indices]


def choose_subset(indices: np.ndarray, max_size: Optional[int], rng: np.random.Generator) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if max_size is None or max_size <= 0 or len(indices) <= max_size:
        return indices.copy()
    return rng.choice(indices, size=int(max_size), replace=False).astype(np.int64)
