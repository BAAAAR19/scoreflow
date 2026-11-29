# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Time-conditioned score networks.

The network predicts the standardised noise ``eps_theta(x_t, t)`` and the score is
``s_theta(x, t) = -eps_theta(x, t) / s(t)``. This *noise-prediction parameterisation*
keeps the regression target at unit scale for every ``t``, whereas the raw score scales
like ``1/s(t)`` and blows up as ``t -> 0``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .sde import LinearSDE, broadcast_to

__all__ = ["FourierTimeEmbedding", "ResidualMLP", "ScoreModel"]


class FourierTimeEmbedding(nn.Module):
    """Random Fourier features ``[sin(2 pi W t), cos(2 pi W t)]`` with fixed ``W ~ N(0, scale^2)``.

    Following Tancik et al. (2020), a fixed high-frequency basis lets an MLP represent the
    sharp ``t``-dependence of the score near ``t = 0``.
    """

    weight: Tensor

    def __init__(self, dim: int, scale: float = 16.0, seed: int = 0) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("embedding dim must be even")
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("weight", torch.randn(dim // 2, generator=g) * scale)

    def forward(self, t: Tensor) -> Tensor:
        proj = 2 * math.pi * t[:, None] * self.weight[None].to(t.dtype)
        return torch.cat([proj.sin(), proj.cos()], dim=-1)


class _Block(nn.Module):
    def __init__(self, width: int, t_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(t_dim, 2 * width)  # FiLM: per-feature scale and shift from t
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)
        nn.init.zeros_(self.fc2.weight)  # each residual block starts as the identity
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, temb: Tensor) -> Tensor:
        scale, shift = self.film(temb).chunk(2, dim=-1)
        u = self.norm(h) * (1 + scale) + shift
        out: Tensor = h + self.fc2(self.drop(nn.functional.silu(self.fc1(u))))
        return out


class ResidualMLP(nn.Module):
    """Pre-norm residual MLP with FiLM time conditioning: ``(x, t) -> eps_hat``."""

    def __init__(
        self,
        dim: int,
        width: int = 256,
        depth: int = 4,
        t_dim: int = 128,
        fourier_scale: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed = FourierTimeEmbedding(t_dim, fourier_scale)
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inp = nn.Linear(dim, width)
        self.blocks = nn.ModuleList(_Block(width, t_dim, dropout) for _ in range(depth))
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, dim)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        temb = self.t_mlp(self.embed(t))
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h, temb)
        out: Tensor = self.out(self.out_norm(h))
        return out


class ScoreModel(nn.Module):
    """Wraps a noise-prediction network into a score function ``(x, t) -> grad log p_t``.

    Inputs are rescaled by the marginal standard deviation of ``x_t`` (``sqrt(m^2 sigma_data^2
    + s^2)``) so the network always sees unit-variance inputs (input preconditioning, cf.
    Karras et al., 2022).
    """

    def __init__(self, net: nn.Module, sde: LinearSDE, sigma_data: float = 1.0) -> None:
        super().__init__()
        self.net, self.sde, self.sigma_data = net, sde, sigma_data

    def eps(self, x: Tensor, t: Tensor) -> Tensor:
        m, s = self.sde.mean_coef(t), self.sde.std(t)
        c_in = broadcast_to(torch.rsqrt(m**2 * self.sigma_data**2 + s**2), x)
        out: Tensor = self.net(c_in * x, t)
        return out

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Score at ``(x, t)``; ``t`` must have shape ``(B,)`` with ``t > 0`` (``s(0) = 0``)."""
        if t.ndim != 1:
            raise ValueError("t must be a 1-D tensor of per-sample times, shape (B,)")
        return -self.eps(x, t) / broadcast_to(self.sde.std(t), x)
