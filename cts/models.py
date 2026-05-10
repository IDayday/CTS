from __future__ import annotations

from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int], activation: str = "relu",
                 dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, int(h)))
            layers.append(_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = int(h)
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalDistanceModel(nn.Module):
    """Asymmetric goal-conditioned temporal distance network."""

    def __init__(self, obs_dim: int, hidden_dims: Sequence[int], activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        in_dim = obs_dim * 4  # [s, g, g-s, s*g]
        self.mlp = MLP(in_dim, 1, hidden_dims, activation=activation, dropout=dropout)

    def forward(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        lead_shape = states.shape[:-1]
        s = states.reshape(-1, states.shape[-1])
        g = goals.reshape(-1, goals.shape[-1])
        x = torch.cat([s, g, g - s, s * g], dim=-1)
        y = F.softplus(self.mlp(x).squeeze(-1)) + 1e-4
        return y.reshape(lead_shape)


class TemporalDistanceEnsemble(nn.Module):
    def __init__(self, obs_dim: int, hidden_dims: Sequence[int], ensemble_size: int = 3,
                 activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.models = nn.ModuleList([
            TemporalDistanceModel(obs_dim, hidden_dims, activation=activation, dropout=dropout)
            for _ in range(self.ensemble_size)
        ])

    def forward(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        # Returns [K, *leading].
        return torch.stack([m(states, goals) for m in self.models], dim=0)

    def predict_mean(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        return self.forward(states, goals).mean(dim=0)


class GoalBCPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int], activation: str = "relu",
                 dropout: float = 0.0, tanh_output: bool = True):
        super().__init__()
        self.tanh_output = tanh_output
        in_dim = obs_dim * 4
        self.mlp = MLP(in_dim, action_dim, hidden_dims, activation=activation, dropout=dropout)

    def forward(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        lead_shape = states.shape[:-1]
        s = states.reshape(-1, states.shape[-1])
        g = goals.reshape(-1, goals.shape[-1])
        x = torch.cat([s, g, g - s, s * g], dim=-1)
        a = self.mlp(x)
        if self.tanh_output:
            a = torch.tanh(a)
        return a.reshape(*lead_shape, -1)

    def act(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.forward(state, goal)
