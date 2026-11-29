# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Batched ODE integrators written from scratch.

* Fixed-step explicit Runge-Kutta: forward Euler (order 1), Heun (order 2), classical RK4.
* Adaptive Dormand-Prince 5(4) with FSAL, Hairer's automatic initial step selection and
  a PI step-size controller (Gustafsson, 1991; Hairer, Norsett & Wanner, *Solving ODEs I*,
  Sec. II.4).

The state is a single tensor of shape ``(B, ...)``. All batch members share one time
grid; the adaptive controller accepts a step only if *every* sample satisfies the
tolerance (error norm = max over the batch of the per-sample scaled RMS error), so the
tolerance is a per-trajectory guarantee rather than an average.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["ODEStats", "VectorField", "dopri5", "empirical_order", "fixed_step"]

VectorField = Callable[[Tensor, Tensor], Tensor]
"""``f(t, y) -> dy/dt`` with ``t`` a 0-d tensor and ``y`` of shape ``(B, ...)``."""


@dataclass
class ODEStats:
    nfe: int = 0  # number of vector-field evaluations
    accepted: int = 0
    rejected: int = 0


# ---------------------------------------------------------------------- fixed step

_FIXED_ORDER = {"euler": 1, "heun": 2, "rk4": 4}


def fixed_step(
    f: VectorField, y0: Tensor, t0: float, t1: float, n_steps: int, method: str = "rk4"
) -> tuple[Tensor, ODEStats]:
    """Integrate ``y' = f(t, y)`` from ``t0`` to ``t1`` (either direction) on a uniform grid."""
    if method not in _FIXED_ORDER:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(_FIXED_ORDER)}")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    stats = ODEStats()
    ts = torch.linspace(t0, t1, n_steps + 1, dtype=torch.float64)
    y = y0

    def ev(t: Tensor, y: Tensor) -> Tensor:
        stats.nfe += 1
        return f(t.to(y0.device, y0.dtype), y)

    for i in range(n_steps):
        t, h = ts[i], ts[i + 1] - ts[i]
        hf = float(h)
        k1 = ev(t, y)
        if method == "euler":
            y = y + hf * k1
        elif method == "heun":
            k2 = ev(t + h, y + hf * k1)
            y = y + 0.5 * hf * (k1 + k2)
        else:
            k2 = ev(t + 0.5 * h, y + 0.5 * hf * k1)
            k3 = ev(t + 0.5 * h, y + 0.5 * hf * k2)
            k4 = ev(t + h, y + hf * k3)
            y = y + (hf / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        stats.accepted += 1
    return y, stats


# ---------------------------------------------------------------------- Dormand-Prince 5(4)

_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A: tuple[tuple[float, ...], ...] = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
# 5th-order weights equal the last row of A (FSAL property).
_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
# e = b5 - b4 (embedded 4th-order error estimator).
_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


def _lincomb(base: Tensor, h: float, coeffs: tuple[float, ...], ks: list[Tensor]) -> Tensor:
    """``base + h * sum_i coeffs[i] * ks[i]``, skipping structural zeros of the tableau."""
    out = base
    for c, k in zip(coeffs, ks, strict=False):
        if c != 0.0:
            out = out + (h * c) * k
    return out


def _error_norm(err: Tensor, y0: Tensor, y1: Tensor, rtol: float, atol: float) -> float:
    scale = atol + rtol * torch.maximum(y0.abs(), y1.abs())
    per_sample = (err / scale).flatten(1).pow(2).mean(1).sqrt()
    return float(per_sample.max())


def _initial_step(
    f: VectorField, t0: float, y0: Tensor, f0: Tensor, direction: float, rtol: float, atol: float, stats: ODEStats
) -> float:
    """Hairer, Norsett & Wanner (1993), Sec. II.4, 'Starting Step Size' (order p = 5)."""
    scale = atol + rtol * y0.abs()
    d0 = float((y0 / scale).pow(2).mean().sqrt())
    d1 = float((f0 / scale).pow(2).mean().sqrt())
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    y1 = y0 + direction * h0 * f0
    stats.nfe += 1
    f1 = f(torch.tensor(t0 + direction * h0, dtype=y0.dtype, device=y0.device), y1)
    d2 = float(((f1 - f0) / scale).pow(2).mean().sqrt()) / h0
    h1 = max(1e-06, h0 * 0.001) if max(d1, d2) <= 1e-15 else (0.01 / max(d1, d2)) ** (1 / 5)
    return min(100 * h0, h1)


def dopri5(
    f: VectorField,
    y0: Tensor,
    t0: float,
    t1: float,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    h0: float | None = None,
    max_steps: int = 100_000,
    safety: float = 0.9,
    fac_min: float = 0.2,
    fac_max: float = 10.0,
    beta: float = 0.04,
) -> tuple[Tensor, ODEStats]:
    """Adaptive Dormand-Prince 5(4) integrator with PI step-size control.

    Local extrapolation is used (the 5th-order solution is propagated). The PI
    controller sets ``h_new = h * safety * err^{-alpha} * err_prev^{beta}`` with
    ``alpha = 1/5 - 0.75 beta`` (``beta = 0`` recovers the classical I-controller).
    """
    stats = ODEStats()
    if t0 == t1:
        return y0, stats
    direction = 1.0 if t1 > t0 else -1.0
    span = abs(t1 - t0)
    alpha = 0.2 - 0.75 * beta

    def ev(t: float, y: Tensor) -> Tensor:
        stats.nfe += 1
        return f(torch.tensor(t, dtype=y0.dtype, device=y0.device), y)

    t, y = t0, y0
    k1 = ev(t, y)
    h = h0 if h0 is not None else _initial_step(f, t0, y0, k1, direction, rtol, atol, stats)
    h = min(h, span)
    err_prev = 1e-4
    rejected_last = False

    while direction * (t1 - t) > 1e-12 * span:
        if stats.accepted + stats.rejected >= max_steps:
            raise RuntimeError(f"dopri5: exceeded max_steps={max_steps} at t={t:.6g}")
        h = min(h, abs(t1 - t))
        hs = direction * h
        ks = [k1]
        for i in range(1, 7):
            yi = _lincomb(y, hs, _A[i], ks)
            ks.append(ev(t + _C[i] * hs, yi))
        y_new = yi  # stage 7 is evaluated at the 5th-order solution (FSAL)
        err = _lincomb(torch.zeros_like(y), hs, _E, ks)
        en = _error_norm(err, y, y_new, rtol, atol)

        if en <= 1.0 or h <= 1e-14 * span:
            # accept
            t, y, k1 = t + hs, y_new, ks[6]
            stats.accepted += 1
            en_safe = max(en, 1e-10)
            fac = safety * en_safe ** (-alpha) * err_prev**beta
            fac = min(fac_max, max(fac_min, fac))
            if rejected_last:
                fac = min(fac, 1.0)
            h *= fac
            err_prev = max(en, 1e-4)
            rejected_last = False
        else:
            # reject and shrink (I-control on rejection)
            stats.rejected += 1
            h *= max(fac_min, safety * en ** (-0.2))
            rejected_last = True
    return y, stats


def empirical_order(step_sizes: list[float], errors: list[float]) -> float:
    """Least-squares slope of ``log(error)`` against ``log(step size)``."""
    x = torch.tensor([math.log(h) for h in step_sizes], dtype=torch.float64)
    yv = torch.tensor([math.log(e) for e in errors], dtype=torch.float64)
    xc = x - x.mean()
    return float((xc * (yv - yv.mean())).sum() / xc.pow(2).sum())
