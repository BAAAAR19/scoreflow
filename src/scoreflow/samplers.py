# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Samplers for the reverse-time process.

* :func:`euler_maruyama` - reverse SDE, strong order 1/2, weak order 1.
* :func:`predictor_corrector` - Euler-Maruyama predictor + annealed Langevin corrector
  (Song et al., 2021, Alg. 1), step size set by a target signal-to-noise ratio.
* :func:`probability_flow` - the deterministic probability-flow ODE solved with any
  integrator from :mod:`scoreflow.ode`.
* :func:`dpm_solver` - exponential integrator for the probability-flow ODE (DDIM at
  order 1, DPM-Solver++(2M) at order 2), one score evaluation per step.
* :func:`tweedie_denoise` - posterior-mean denoising ``E[x_0 | x_t]`` via Tweedie's formula.

A *score function* is any callable ``score_fn(x, t) -> grad_x log p_t(x)`` with ``t`` of
shape ``(B,)``; both :class:`scoreflow.gmm.DiffusedGMM` and the networks of
:mod:`scoreflow.nets` satisfy this protocol.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from .ode import ODEStats, dopri5, fixed_step
from .sde import LinearSDE, broadcast_to

__all__ = [
    "ScoreFn",
    "dpm_solver",
    "euler_maruyama",
    "predictor_corrector",
    "probability_flow",
    "solver_grid",
    "tweedie_denoise",
]

ScoreFn = Callable[[Tensor, Tensor], Tensor]


def _grid(sde: LinearSDE, n_steps: int, eps: float, like: Tensor) -> Tensor:
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    return torch.linspace(sde.T, eps, n_steps + 1, dtype=torch.float64).to(like.device, like.dtype)


@torch.no_grad()
def euler_maruyama(
    sde: LinearSDE,
    score_fn: ScoreFn,
    x_T: Tensor,
    n_steps: int,
    *,
    eps: float = 1e-3,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Integrate the reverse SDE ``dx = [f x - g^2 score] dt + g dW-bar`` from ``T`` to ``eps``.

    The returned sample targets ``p_eps`` exactly as ``n_steps -> infinity`` (no final
    denoising step is applied; see :func:`tweedie_denoise`).
    """
    ts = _grid(sde, n_steps, eps, x_T)
    x = x_T
    for i in range(n_steps):
        t, dt = ts[i], ts[i] - ts[i + 1]  # dt > 0, time runs backwards
        tb = t.expand(x.shape[0])
        drift = sde.reverse_drift(x, tb, score_fn(x, tb), prob_flow=False)
        z = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
        x = x - drift * dt + broadcast_to(sde.g2(tb).sqrt(), x) * dt.sqrt() * z
    return x


@torch.no_grad()
def predictor_corrector(
    sde: LinearSDE,
    score_fn: ScoreFn,
    x_T: Tensor,
    n_steps: int,
    *,
    snr: float = 0.16,
    n_corrector: int = 1,
    eps: float = 1e-3,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Predictor-corrector sampler: EM predictor followed by Langevin MCMC corrections.

    Each corrector step targets ``p_t`` with the unadjusted Langevin update
    ``x <- x + delta * score + sqrt(2 delta) z`` where ``delta = 2 (snr ||z|| / ||score||)^2``
    is computed per sample (Song et al., 2021, Alg. 5).
    """
    ts = _grid(sde, n_steps, eps, x_T)
    x = x_T
    for i in range(n_steps):
        # corrector at the current level, then predictor to the next one
        t = ts[i]
        tb = t.expand(x.shape[0])
        for _ in range(n_corrector):
            s = score_fn(x, tb)
            z = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
            s_norm = s.flatten(1).norm(dim=1).clamp_min(1e-12)
            z_norm = z.flatten(1).norm(dim=1)
            delta = 2.0 * (snr * z_norm / s_norm) ** 2
            delta = broadcast_to(delta, x)
            x = x + delta * s + (2.0 * delta).sqrt() * z
        dt = ts[i] - ts[i + 1]
        drift = sde.reverse_drift(x, tb, score_fn(x, tb), prob_flow=False)
        z = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
        x = x - drift * dt + broadcast_to(sde.g2(tb).sqrt(), x) * dt.sqrt() * z
    return x


@torch.no_grad()
def probability_flow(
    sde: LinearSDE,
    score_fn: ScoreFn,
    x_T: Tensor,
    *,
    method: str = "dopri5",
    n_steps: int = 100,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    eps: float = 1e-3,
) -> tuple[Tensor, ODEStats]:
    """Map prior samples to data by solving ``dx/dt = f x - g^2 score / 2`` from ``T`` to ``eps``.

    ``method`` is ``"dopri5"`` (adaptive; uses ``rtol``/``atol``) or one of the fixed-step
    methods ``"euler" | "heun" | "rk4"`` (uses ``n_steps``). Returns the samples and the
    solver statistics (``nfe`` is the cost in score evaluations).
    """

    def field(t: Tensor, x: Tensor) -> Tensor:
        tb = t.expand(x.shape[0])
        return sde.reverse_drift(x, tb, score_fn(x, tb), prob_flow=True)

    if method == "dopri5":
        return dopri5(field, x_T, sde.T, eps, rtol=rtol, atol=atol)
    return fixed_step(field, x_T, sde.T, eps, n_steps, method=method)


def solver_grid(sde: LinearSDE, n_steps: int, eps: float, grid: str) -> Tensor:
    """Decreasing float64 time grid ``T = t_0 > ... > t_N = eps`` on the CPU.

    ``grid="uniform"`` is uniform in ``t``; ``grid="logsnr"`` is uniform in the half
    log-SNR ``lambda(t)``, which concentrates steps near ``t = 0`` where the score is sharp.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if grid == "uniform":
        return torch.linspace(sde.T, eps, n_steps + 1, dtype=torch.float64)
    if grid == "logsnr":
        ends = torch.tensor([sde.T, eps], dtype=torch.float64)
        lam_T, lam_eps = sde.half_log_snr(ends).tolist()
        ts = sde.time_from_half_log_snr(torch.linspace(lam_T, lam_eps, n_steps + 1, dtype=torch.float64))
        ts[0], ts[-1] = sde.T, eps  # pin the end points exactly
        return ts
    raise ValueError(f"unknown grid {grid!r}; expected 'uniform' or 'logsnr'")


@torch.no_grad()
def dpm_solver(
    sde: LinearSDE,
    score_fn: ScoreFn,
    x_T: Tensor,
    n_steps: int,
    *,
    order: int = 2,
    grid: str = "logsnr",
    eps: float = 1e-3,
) -> tuple[Tensor, ODEStats]:
    """Exponential integrator for the probability-flow ODE (DPM-Solver++; Lu et al., 2022).

    Write ``alpha = m(t)``, ``sigma = s(t)``, ``lambda = log(alpha/sigma)`` and the
    data prediction ``D(x, t) = (x + sigma^2 score) / alpha`` (Tweedie). In ``lambda`` the
    PF-ODE is semi-linear, and variation of constants gives the *exact* step

    .. math:: x_t = \\frac{\\sigma_t}{\\sigma_s} x_s
                    + \\sigma_t \\int_{\\lambda_s}^{\\lambda_t} e^{\\lambda} D(x_\\lambda)\\, d\\lambda ,

    so only ``D`` is approximated. ``order=1`` freezes ``D`` over the step, which is
    exactly deterministic DDIM. ``order=2`` (the "2M" multistep variant) extrapolates
    ``D`` linearly in ``lambda`` from the previous step. Both cost **one score
    evaluation per step**, against two for Heun and four for RK4.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    ts = solver_grid(sde, n_steps, eps, grid)
    alpha = sde.mean_coef(ts).tolist()
    sigma = sde.std(ts).tolist()
    lam = sde.half_log_snr(ts).tolist()
    x = x_T
    d_prev: Tensor | None = None
    h_prev = 0.0
    for i in range(n_steps):
        tb = torch.full((x.shape[0],), float(ts[i]), dtype=x.dtype, device=x.device)
        d = (x + sigma[i] ** 2 * score_fn(x, tb)) / alpha[i]
        h = lam[i + 1] - lam[i]  # > 0: lambda grows as t runs backwards
        if order == 2 and d_prev is not None:
            half_inv_r = 0.5 * h / h_prev
            d_eff = (1.0 + half_inv_r) * d - half_inv_r * d_prev
        else:
            d_eff = d
        x = (sigma[i + 1] / sigma[i]) * x - alpha[i + 1] * math.expm1(-h) * d_eff
        d_prev, h_prev = d, h
    return x, ODEStats(nfe=n_steps, accepted=n_steps)


@torch.no_grad()
def tweedie_denoise(sde: LinearSDE, score_fn: ScoreFn, x: Tensor, t: float) -> Tensor:
    """Tweedie's formula: ``E[x_0 | x_t] = (x_t + s(t)^2 grad log p_t(x_t)) / m(t)``."""
    tb = torch.full((x.shape[0],), t, dtype=x.dtype, device=x.device)
    m = broadcast_to(sde.mean_coef(tb), x)
    s = broadcast_to(sde.std(tb), x)
    return (x + s**2 * score_fn(x, tb)) / m
