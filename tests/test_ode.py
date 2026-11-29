# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Integrators: Butcher-tableau order conditions, convergence orders, adaptive control."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from scoreflow import ode
from scoreflow.ode import dopri5, empirical_order, fixed_step

F64 = torch.float64
A_MAT = torch.tensor([[-0.5, 2.0], [-2.0, -0.5]], dtype=F64)  # damped rotation


def _linear(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return y @ A_MAT.T


def _exact(y0: torch.Tensor, t: float) -> torch.Tensor:
    return y0 @ torch.linalg.matrix_exp(A_MAT * t).T


def _nonautonomous(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # y' = -2 t y  =>  y(t) = y0 exp(-t^2)
    return -2 * t * y


def test_dopri_tableau_order_conditions() -> None:
    c = [Fraction(x).limit_denominator(10**6) for x in ode._C]
    a = [[Fraction(x).limit_denominator(10**6) for x in row] for row in ode._A]
    b5 = [Fraction(x).limit_denominator(10**6) for x in ode._B5]
    b4 = [b - e for b, e in zip(b5, (Fraction(x).limit_denominator(10**7) for x in ode._E), strict=True)]
    for i in range(1, 7):  # internal consistency: row sums of A equal c
        assert sum(a[i]) == c[i]
    # quadrature conditions sum_i b_i c_i^k = 1/(k+1)
    for k in range(5):
        assert sum(bi * ci**k for bi, ci in zip(b5, c, strict=True)) == Fraction(1, k + 1)
    for k in range(4):
        assert sum(bi * ci**k for bi, ci in zip(b4, c, strict=True)) == Fraction(1, k + 1)
    # a representative non-quadrature 4th-order condition: sum_ij b_i a_ij c_j^2 = 1/12
    s = sum(b5[i] * sum(a[i][j] * c[j] ** 2 for j in range(len(a[i]))) for i in range(1, 7))
    assert s == Fraction(1, 12)


@pytest.mark.parametrize(("method", "order"), [("euler", 1), ("heun", 2), ("rk4", 4)])
def test_fixed_step_convergence_order(method: str, order: int) -> None:
    y0 = torch.tensor([[1.0, 0.5], [-0.3, 2.0]], dtype=F64)
    ns = [16, 32, 64, 128]
    errs = [float((fixed_step(_linear, y0, 0.0, 2.0, n, method)[0] - _exact(y0, 2.0)).abs().max()) for n in ns]
    slope = empirical_order([2.0 / n for n in ns], errs)
    assert slope == pytest.approx(order, abs=0.15)


def test_fixed_step_backward_in_time_and_nonautonomous() -> None:
    y0 = torch.ones(3, 1, dtype=F64)
    y1, stats = fixed_step(_nonautonomous, y0, 0.0, 1.5, 200, "rk4")
    assert torch.allclose(y1, y0 * math.exp(-(1.5**2)), atol=1e-9)
    y_back, _ = fixed_step(_nonautonomous, y1, 1.5, 0.0, 200, "rk4")
    assert torch.allclose(y_back, y0, atol=1e-8)
    assert stats.nfe == 4 * 200


@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8, 1e-10])
def test_dopri5_meets_tolerance(tol: float) -> None:
    y0 = torch.tensor([[1.0, 0.5]], dtype=F64)
    y1, stats = dopri5(_linear, y0, 0.0, 3.0, rtol=tol, atol=tol)
    err = float((y1 - _exact(y0, 3.0)).abs().max())
    assert err < 50 * tol  # global error is O(tol) for a well-conditioned problem
    # bookkeeping: k1 + one probe in the initial-step heuristic + 6 stages per attempt
    assert stats.nfe == 2 + 6 * (stats.accepted + stats.rejected)


def test_dopri5_cost_scales_like_fifth_root_of_tolerance() -> None:
    y0 = torch.tensor([[1.0, 0.5]], dtype=F64)
    steps = [dopri5(_linear, y0, 0.0, 3.0, rtol=t, atol=t)[1].accepted for t in (1e-6, 1e-11)]
    # N ~ tol^(-1/5): five decades of tolerance -> ~10x more steps
    assert 6 < steps[1] / steps[0] < 16


def test_dopri5_backward_and_reversible() -> None:
    y0 = torch.randn(5, 2, generator=torch.Generator().manual_seed(0), dtype=F64)
    y1, _ = dopri5(_linear, y0, 0.0, 2.0, rtol=1e-10, atol=1e-10)
    y_back, _ = dopri5(_linear, y1, 2.0, 0.0, rtol=1e-10, atol=1e-10)
    assert torch.allclose(y_back, y0, atol=1e-8)


def test_dopri5_zero_span_and_max_steps() -> None:
    y0 = torch.ones(1, 1, dtype=F64)
    assert dopri5(_linear, y0, 1.0, 1.0)[0] is y0
    with pytest.raises(RuntimeError, match="max_steps"):
        dopri5(lambda t, y: 1e3 * torch.cos(1e3 * t) * torch.ones_like(y), y0, 0.0, 10.0, max_steps=5)


def test_fixed_step_validates_arguments() -> None:
    y0 = torch.ones(1, 1, dtype=F64)
    with pytest.raises(ValueError, match="unknown method"):
        fixed_step(_linear, y0, 0.0, 1.0, 4, "midpoint")
    with pytest.raises(ValueError, match="n_steps"):
        fixed_step(_linear, y0, 0.0, 1.0, 0)
