# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Linear Itô SDEs used as forward (noising) processes.

Every SDE in this module has the affine form

.. math::  dx_t = f(t)\\, x_t\\, dt + g(t)\\, dW_t ,

so the transition kernel is Gaussian and available in closed form:

.. math::  x_t \\mid x_0 \\sim \\mathcal N\\big(m(t)\\,x_0,\\; s(t)^2 I\\big),\\qquad
           m(t) = e^{\\int_0^t f},\\qquad
           s(t)^2 = m(t)^2 \\int_0^t \\frac{g(\\tau)^2}{m(\\tau)^2}\\,d\\tau .

Equivalently ``(m, s^2)`` solve the moment ODEs ``m' = f m`` and
``(s^2)' = 2 f s^2 + g^2`` with ``m(0)=1, s(0)=0``; the test-suite checks the closed
forms against a numerical solution of exactly these ODEs.

Time ``t`` is always a tensor that is either 0-d or of shape ``(B,)``; coefficients are
broadcast against data of shape ``(B, *event_shape)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor

__all__ = ["VESDE", "VPSDE", "LinearSDE", "SubVPSDE", "broadcast_to"]


def broadcast_to(c: Tensor, x: Tensor) -> Tensor:
    """Reshape a per-sample coefficient ``c`` (0-d or ``(B,)``) to broadcast with ``x``."""
    if c.ndim == 0:
        return c
    return c.reshape(c.shape + (1,) * (x.ndim - c.ndim))


class LinearSDE(ABC):
    """Abstract linear SDE ``dx = f(t) x dt + g(t) dW`` on ``t in [0, T]``."""

    T: float = 1.0

    # ------------------------------------------------------------------ coefficients
    @abstractmethod
    def f(self, t: Tensor) -> Tensor:
        """Scalar drift coefficient ``f(t)``."""

    @abstractmethod
    def g2(self, t: Tensor) -> Tensor:
        """Squared diffusion coefficient ``g(t)^2``."""

    @abstractmethod
    def mean_coef(self, t: Tensor) -> Tensor:
        """``m(t) = exp(int_0^t f)``."""

    @abstractmethod
    def std(self, t: Tensor) -> Tensor:
        """Marginal standard deviation ``s(t)`` of ``x_t | x_0``."""

    @property
    @abstractmethod
    def prior_std(self) -> float:
        """Standard deviation of the isotropic Gaussian prior used at ``t = T``."""

    # ------------------------------------------------------------------ derived quantities
    def drift(self, x: Tensor, t: Tensor) -> Tensor:
        return broadcast_to(self.f(t), x) * x

    def marginal(self, x0: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and std of the Gaussian transition kernel ``p_{t|0}(. | x0)``."""
        return broadcast_to(self.mean_coef(t), x0) * x0, broadcast_to(self.std(t), x0)

    def perturb(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """Reparameterised draw ``x_t = m(t) x0 + s(t) z``."""
        mean, std = self.marginal(x0, t)
        return mean + std * noise

    def reverse_drift(self, x: Tensor, t: Tensor, score: Tensor, *, prob_flow: bool) -> Tensor:
        """Drift of the reverse-time SDE (Anderson, 1982) or of the probability-flow ODE.

        ``prob_flow=False``:  ``f x - g^2 score``   (reverse SDE, paired with ``g dW-bar``)
        ``prob_flow=True`` :  ``f x - g^2 score / 2`` (deterministic, same marginals)
        """
        c = 0.5 if prob_flow else 1.0
        return self.drift(x, t) - c * broadcast_to(self.g2(t), x) * score

    def prior_sample(
        self,
        shape: tuple[int, ...],
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        return self.prior_std * z

    def prior_logp(self, x: Tensor) -> Tensor:
        """Log-density of ``N(0, prior_std^2 I)``, summed over the event dimensions."""
        d = x[0].numel()
        sq = x.flatten(1).pow(2).sum(1)
        return -0.5 * sq / self.prior_std**2 - d * (math.log(self.prior_std) + 0.5 * math.log(2 * math.pi))

    # ------------------------------------------------------------------ log-SNR time
    def half_log_snr(self, t: Tensor) -> Tensor:
        """``lambda(t) = log(m(t) / s(t))``, half the log signal-to-noise ratio.

        It is strictly decreasing, ``lambda'(t) = -g(t)^2 / (2 s(t)^2) < 0``, and it is the
        natural time variable of the probability-flow ODE: in ``lambda`` the linear part
        integrates exactly (see :func:`scoreflow.samplers.dpm_solver`).
        """
        return torch.log(self.mean_coef(t)) - torch.log(self.std(t))

    def time_from_half_log_snr(self, lam: Tensor, *, iters: int = 80) -> Tensor:
        """Invert :meth:`half_log_snr` on ``(0, T]`` by vectorised bisection in float64.

        Monotonicity makes bisection globally convergent; 80 halvings of ``[0, T]`` reach
        float64 resolution. Values outside ``[lambda(T), inf)`` are clamped to ``T``.
        """
        lam64 = lam.detach().cpu().double()  # MPS has no float64: move first, then cast
        lo = torch.zeros_like(lam64)
        hi = torch.full_like(lam64, self.T)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            above = self.half_log_snr(mid) > lam64  # lambda(mid) too large -> t must grow
            lo = torch.where(above, mid, lo)
            hi = torch.where(above, hi, mid)
        return (0.5 * (lo + hi)).to(lam.device, lam.dtype)


class VPSDE(LinearSDE):
    """Variance-preserving SDE (the continuous-time limit of DDPM).

    ``beta(t) = beta_min + t (beta_max - beta_min)``, ``f = -beta/2``, ``g^2 = beta``.
    With ``B(t) = int_0^t beta``: ``m = exp(-B/2)``, ``s^2 = 1 - exp(-B)``.
    """

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0) -> None:
        if not 0 < beta_min < beta_max:
            raise ValueError("require 0 < beta_min < beta_max")
        self.beta_min, self.beta_max = beta_min, beta_max

    def beta(self, t: Tensor) -> Tensor:
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def int_beta(self, t: Tensor) -> Tensor:
        return self.beta_min * t + 0.5 * t**2 * (self.beta_max - self.beta_min)

    def f(self, t: Tensor) -> Tensor:
        return -0.5 * self.beta(t)

    def g2(self, t: Tensor) -> Tensor:
        return self.beta(t)

    def mean_coef(self, t: Tensor) -> Tensor:
        return torch.exp(-0.5 * self.int_beta(t))

    def std(self, t: Tensor) -> Tensor:
        # -expm1(-B) = 1 - exp(-B), accurate for small B (t -> 0).
        return torch.sqrt(-torch.expm1(-self.int_beta(t)))

    @property
    def prior_std(self) -> float:
        return 1.0

    def __repr__(self) -> str:
        return f"VPSDE(beta_min={self.beta_min}, beta_max={self.beta_max})"


class SubVPSDE(VPSDE):
    """Sub-VP SDE (Song et al., 2021): same drift as VP, ``g^2 = beta (1 - e^{-2B})``.

    Its marginal variance ``s^2 = (1 - e^{-B})^2`` is bounded above by the VP variance.
    """

    def g2(self, t: Tensor) -> Tensor:
        return self.beta(t) * -torch.expm1(-2.0 * self.int_beta(t))

    def std(self, t: Tensor) -> Tensor:
        return -torch.expm1(-self.int_beta(t))

    def __repr__(self) -> str:
        return f"SubVPSDE(beta_min={self.beta_min}, beta_max={self.beta_max})"


class VESDE(LinearSDE):
    """Variance-exploding SDE (continuous-time NCSN / SMLD).

    ``sigma(t) = sigma_min (sigma_max/sigma_min)^t``, ``f = 0``,
    ``g^2 = d sigma^2/dt = 2 sigma^2 log(sigma_max/sigma_min)``.
    The exact marginal variance started from ``t = 0`` is ``sigma(t)^2 - sigma_min^2``.
    """

    def __init__(self, sigma_min: float = 0.01, sigma_max: float = 50.0) -> None:
        if not 0 < sigma_min < sigma_max:
            raise ValueError("require 0 < sigma_min < sigma_max")
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        self._log_ratio = math.log(sigma_max / sigma_min)

    def sigma(self, t: Tensor) -> Tensor:
        return self.sigma_min * torch.exp(t * self._log_ratio)

    def f(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def g2(self, t: Tensor) -> Tensor:
        return 2.0 * self._log_ratio * self.sigma(t) ** 2

    def mean_coef(self, t: Tensor) -> Tensor:
        return torch.ones_like(t)

    def std(self, t: Tensor) -> Tensor:
        # sigma_min^2 (e^{2 t L} - 1), written with expm1 for accuracy near t = 0.
        return self.sigma_min * torch.sqrt(torch.expm1(2.0 * t * self._log_ratio))

    @property
    def prior_std(self) -> float:
        return self.sigma_max

    def __repr__(self) -> str:
        return f"VESDE(sigma_min={self.sigma_min}, sigma_max={self.sigma_max})"
