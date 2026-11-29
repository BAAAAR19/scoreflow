# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Exact log-likelihoods through the probability-flow ODE.

Let ``F(x, t) = f(t) x - g(t)^2 s(x, t) / 2`` be the probability-flow drift. Along a
trajectory of ``dx/dt = F`` the instantaneous change-of-variables formula
(Chen et al., 2018) gives ``d log p_t(x_t) / dt = -div F(x_t, t)``, hence

.. math::  \\log p_\\varepsilon(x_\\varepsilon)
           = \\log p_T(x_T) + \\int_\\varepsilon^T \\nabla\\cdot F(x_t, t)\\,dt .

We integrate the augmented state ``[x, int div F]`` from ``eps`` to ``T`` with the
adaptive solver. The divergence is either *exact* (``d`` reverse-mode passes) or the
Hutchinson-Skilling estimate ``E_v[v^T (dF/dx) v]`` with a probe ``v`` drawn once per
trajectory (as in FFJORD), so the ODE stays smooth for the adaptive solver.

With an exact score and ``log p_T`` supplied in closed form this computation is exact up
to solver tolerance; :mod:`tests.test_likelihood` verifies it against the analytic
Gaussian-mixture density to ~1e-6 nats.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .ode import ODEStats, dopri5
from .samplers import ScoreFn
from .sde import LinearSDE

__all__ = [
    "Estimator",
    "LikelihoodResult",
    "bits_per_dim",
    "divergence_exact",
    "divergence_hutchinson",
    "log_likelihood",
]

Estimator = Literal["exact", "rademacher", "gaussian"]


def divergence_exact(fn: Callable[[Tensor], Tensor], x: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``fn(x)`` and ``tr(d fn / d x)`` per sample, via one VJP per dimension."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        out = fn(x)
        flat_out = out.flatten(1)
        div = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        d = flat_out.shape[1]
        for i in range(d):
            (g,) = torch.autograd.grad(flat_out[:, i].sum(), x, retain_graph=i < d - 1)
            div = div + g.flatten(1)[:, i]
    return out.detach(), div.detach()


def divergence_hutchinson(fn: Callable[[Tensor], Tensor], x: Tensor, probe: Tensor) -> tuple[Tensor, Tensor]:
    """Unbiased estimate ``v^T J v`` of ``tr J`` with a single vector-Jacobian product.

    For ``E[v v^T] = I`` the estimator is unbiased. For symmetric ``J``, its variance is
    ``2 ||J||_F^2`` with Gaussian probes and ``2 (||J||_F^2 - sum_i J_ii^2)`` with
    Rademacher probes, so Rademacher is never worse (Hutchinson, 1990).
    """
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        out = fn(x)
        (vjp,) = torch.autograd.grad(out, x, grad_outputs=probe)
    return out.detach(), (vjp * probe).flatten(1).sum(1).detach()


def make_probe(
    shape: tuple[int, ...],
    kind: Estimator,
    generator: torch.Generator | None,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Probe with ``E[v v^T] = I``, drawn from the CPU generator then moved to ``device``."""
    if kind == "gaussian":
        v = torch.randn(shape, generator=generator, dtype=dtype)
    elif kind == "rademacher":
        v = torch.randint(0, 2, shape, generator=generator).to(dtype) * 2 - 1
    else:
        raise ValueError(f"no probe for estimator {kind!r}")
    return v.to(device)


@dataclass
class LikelihoodResult:
    log_prob: Tensor  # (B,) log p_eps(x) in nats
    prior_point: Tensor  # (B, ...) x_T reached by the ODE
    stats: ODEStats


def log_likelihood(
    sde: LinearSDE,
    score_fn: ScoreFn,
    x: Tensor,
    *,
    eps: float = 1e-3,
    estimator: Estimator = "exact",
    rtol: float = 1e-5,
    atol: float = 1e-5,
    prior_log_prob: Callable[[Tensor], Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> LikelihoodResult:
    """``log p_eps(x)`` under the model defined by ``score_fn`` and the SDE.

    Args:
        prior_log_prob: density used at ``t = T``; defaults to ``sde.prior_logp``.
            Passing the *exact* ``log p_T`` removes the prior-mismatch term, which makes
            the result exact for an exact score (used in tests).
    """
    if x.ndim < 2:
        raise ValueError("x must have shape (B, *event_shape) with at least one event dimension")
    b = x.shape[0]
    event_shape = x.shape[1:]
    d = x[0].numel()
    probe = None if estimator == "exact" else make_probe(tuple(x.shape), estimator, generator, x.dtype, x.device)

    def field(t: Tensor, state: Tensor) -> Tensor:
        xt = state[:, :d].reshape(b, *event_shape)
        tb = t.expand(b)

        def drift(z: Tensor) -> Tensor:
            return sde.reverse_drift(z, tb, score_fn(z, tb), prob_flow=True)

        if probe is None:
            dx, div = divergence_exact(drift, xt)
        else:
            dx, div = divergence_hutchinson(drift, xt, probe)
        return torch.cat([dx.flatten(1), div[:, None]], dim=1)

    state0 = torch.cat([x.flatten(1), torch.zeros(b, 1, dtype=x.dtype, device=x.device)], dim=1)
    state_T, stats = dopri5(field, state0, eps, sde.T, rtol=rtol, atol=atol)
    x_T = state_T[:, :d].reshape(b, *event_shape)
    log_pT = (prior_log_prob or sde.prior_logp)(x_T)
    return LikelihoodResult(log_pT + state_T[:, d], x_T, stats)


def bits_per_dim(log_prob: Tensor, dim: int, *, log_jacobian: float = 0.0) -> Tensor:
    """Convert nats to bits/dim: ``-(log p + log|det J|) / (D ln 2)``.

    ``log_jacobian`` accounts for any affine data pre-processing (e.g. mapping integer
    pixel levels to ``[-1, 1]``) so that results are comparable to the discrete data.
    """
    return -(log_prob + log_jacobian) / (dim * math.log(2.0))
