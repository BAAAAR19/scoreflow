# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Denoising score matching (DSM).

For a weighting ``lambda(t)`` the continuous-time objective is

.. math:: J(\\theta) = \\mathbb E_{t, x_0, z}\\Big[\\lambda(t)\\,
          \\big\\| s_\\theta(m x_0 + s z, t) + z / s \\big\\|^2\\Big],

which differs from the intractable explicit score-matching loss
``E ||s_theta - grad log p_t||^2`` only by a ``theta``-independent constant (Vincent, 2011).
With ``s_theta = -eps_theta / s`` it becomes ``E[(lambda/s^2) ||eps_theta - z||^2]``.

Weightings:

* ``"sigma2"``: ``lambda = s^2``  -> plain noise regression ("simple" DDPM loss).
* ``"likelihood"``: ``lambda = g^2`` -> the objective upper-bounds the KL divergence
  ``KL(p_0 || p_theta^{SDE})`` (Song, Durkan, Murray & Ermon, 2021, Thm. 1), i.e. it is a
  maximum-likelihood objective. Its weight ``g^2/s^2`` diverges as ``t -> 0``; with
  ``importance_sampling=True`` we sample ``t`` from the density proportional to that
  weight, which leaves the estimator unbiased and removes the variance it would cause.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

from .nets import ScoreModel
from .sde import VPSDE, LinearSDE

__all__ = ["Weighting", "dsm_loss", "sample_time", "sample_time_importance"]

Weighting = Literal["sigma2", "likelihood"]


def sample_time(n: int, eps: float, T: float, *, generator: torch.Generator | None = None) -> Tensor:
    """Stratified uniform times in ``[eps, T]``: one draw per sub-interval, shuffled.

    The estimate stays unbiased and has lower variance than i.i.d. uniform draws.
    """
    u0 = torch.rand((), generator=generator)
    u = (u0 + torch.arange(n) / n) % 1.0
    u = u[torch.randperm(n, generator=generator)]
    return eps + (T - eps) * u


def sample_time_importance(
    n: int, sde: VPSDE, eps: float, *, generator: torch.Generator | None = None, grid: int = 4096
) -> tuple[Tensor, Tensor]:
    """Draw ``t ~ q(t) ∝ g^2(t)/s^2(t)`` on ``[eps, T]`` by inverse-CDF on a fine grid.

    Returns the times and the importance weights ``w = (g^2/s^2)(t) / q(t)``, so that
    ``E_q[w * loss] = E_uniform[(g^2/s^2) * loss] * (T - eps)``.
    """
    # The density behaves like 1/t near 0, so a geometric grid resolves it uniformly.
    tg = torch.logspace(math.log10(eps), math.log10(sde.T), grid, dtype=torch.float64)
    dens = sde.g2(tg) / sde.std(tg) ** 2
    # trapezoidal cumulative integral
    cell = (dens[1:] + dens[:-1]) / 2 * tg.diff()
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(cell, 0)])
    z = float(cdf[-1])
    u = sample_time(n, 0.0, 1.0, generator=generator).to(torch.float64) * z
    idx = torch.searchsorted(cdf, u).clamp(1, grid - 1)
    c0, c1 = cdf[idx - 1], cdf[idx]
    frac = (u - c0) / (c1 - c0).clamp_min(1e-300)
    t = tg[idx - 1] + frac * (tg[idx] - tg[idx - 1])
    weight = torch.full_like(t, z)  # w = dens(t) / (dens(t)/Z) = Z
    return t, weight  # float64; the caller casts to the data dtype


def dsm_loss(
    model: ScoreModel,
    x0: Tensor,
    *,
    weighting: Weighting = "sigma2",
    eps: float = 1e-5,
    importance_sampling: bool = False,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Monte-Carlo estimate of the DSM objective for a mini-batch ``x0``.

    The value is normalised per data dimension so learning rates transfer across ``d``.
    """
    sde: LinearSDE = model.sde
    n = x0.shape[0]
    dev, dt = x0.device, x0.dtype
    if importance_sampling:
        if weighting != "likelihood" or not isinstance(sde, VPSDE):
            raise ValueError("importance sampling is implemented for the likelihood weighting of VP-type SDEs")
        t, w = sample_time_importance(n, sde, eps, generator=generator)
        t, w = t.to(dev, dt), w.to(dev, dt) / (sde.T - eps)
    else:
        t = sample_time(n, eps, sde.T, generator=generator).to(dev, dt)
        w = None
    z = torch.randn(x0.shape, generator=generator, dtype=dt).to(dev)
    xt = sde.perturb(x0, t, z)
    per_sample = (model.eps(xt, t) - z).flatten(1).pow(2).mean(1)
    if w is None:
        lam = torch.ones_like(t) if weighting == "sigma2" else sde.g2(t) / sde.std(t) ** 2
        w = lam
    return (w * per_sample).mean()
