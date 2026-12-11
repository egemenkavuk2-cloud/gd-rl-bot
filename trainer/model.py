"""Sinir ağları: ızgara (CNN) + vektör (MLP) kodlayıcı, PPO aktör-kritik ve Dueling Q ağı."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

N_BITS = 8  # solid, hazard, orb, pad, portal, slope, floor, dash-orb


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, bias)
    return layer


def unpack_grid(grid_u8: torch.Tensor) -> torch.Tensor:
    """[B, H, W] uint8 bit maskesi -> [B, N_BITS, H, W] float."""
    shifts = torch.arange(N_BITS, device=grid_u8.device, dtype=torch.int32).view(1, -1, 1, 1)
    return ((grid_u8.to(torch.int32).unsqueeze(1) >> shifts) & 1).float()


class Encoder(nn.Module):
    def __init__(self, vec_dim: int, gh: int, gw: int, ch: int = 32, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(N_BITS, ch, 3, 1, 1)), nn.ReLU(),
            layer_init(nn.Conv2d(ch, ch * 2, 3, 2, 1)), nn.ReLU(),
            layer_init(nn.Conv2d(ch * 2, ch * 2, 3, 2, 1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, N_BITS, gh, gw)).shape[1]
        self.grid_fc = nn.Sequential(layer_init(nn.Linear(flat, hidden)), nn.ReLU())
        self.vec_fc = nn.Sequential(
            layer_init(nn.Linear(vec_dim, hidden)), nn.ReLU(),
            layer_init(nn.Linear(hidden, hidden)), nn.ReLU(),
        )
        self.fuse = nn.Sequential(layer_init(nn.Linear(hidden * 2, hidden)), nn.ReLU())
        self.out_dim = hidden

    def forward(self, vec: torch.Tensor, grid_u8: torch.Tensor) -> torch.Tensor:
        g = self.grid_fc(self.conv(unpack_grid(grid_u8)))
        v = self.vec_fc(vec)
        return self.fuse(torch.cat([g, v], dim=1))


class ActorCritic(nn.Module):
    def __init__(self, vec_dim: int, gh: int, gw: int, ch: int, hidden: int, n_actions: int = 2):
        super().__init__()
        self.enc = Encoder(vec_dim, gh, gw, ch, hidden)
        self.actor = layer_init(nn.Linear(hidden, n_actions), std=0.01)
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)

    def forward(self, vec, grid):
        h = self.enc(vec, grid)
        return self.actor(h), self.critic(h).squeeze(-1)


class DuelingQ(nn.Module):
    def __init__(self, vec_dim: int, gh: int, gw: int, ch: int, hidden: int, n_actions: int = 2):
        super().__init__()
        self.enc = Encoder(vec_dim, gh, gw, ch, hidden)
        self.val = nn.Sequential(layer_init(nn.Linear(hidden, hidden // 2)), nn.ReLU(), layer_init(nn.Linear(hidden // 2, 1), std=1.0))
        self.adv = nn.Sequential(layer_init(nn.Linear(hidden, hidden // 2)), nn.ReLU(), layer_init(nn.Linear(hidden // 2, n_actions), std=0.01))

    def forward(self, vec, grid):
        h = self.enc(vec, grid)
        v, a = self.val(h), self.adv(h)
        return v + a - a.mean(dim=1, keepdim=True)


class RunningMeanStd:
    """Gözlem normalizasyonu için akan ortalama/varyans (Welford, batch)."""

    def __init__(self, dim: int, eps: float = 1e-4):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = eps
        self.frozen = False

    def update(self, x: np.ndarray):
        if self.frozen:
            return
        x = np.asarray(x, np.float64).reshape(-1, self.mean.shape[0])
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "var": self.var, "count": self.count, "frozen": self.frozen}

    def load(self, s):
        self.mean, self.var, self.count = np.asarray(s["mean"]), np.asarray(s["var"]), float(s["count"])
        self.frozen = bool(s.get("frozen", False))
