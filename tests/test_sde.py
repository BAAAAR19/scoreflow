# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Closed-form SDE marginals versus their defining moment ODEs."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from scoreflow import VPSDE, LinearSDE, SubVPSDE
from scoreflow.ode import dopri5


@pytest.mark.parametrize("t_end", [0.05, 0.3, 0.7, 1.0])
def test_closed_form_marginals_solve_moment_odes(sde: LinearSDE, t_end: float) -> None:
    # m' = f m,   (s^2)' = 2 f s^2 + g^2,   m(0) = 1, s(0) = 0
    def field(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        m, v = y[:, 0], y[:, 1]
        return torch.stack([sde.f(t) * m, 2 * sde.f(t) * v + sde.g2(t)], dim=1)

    y0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y1, _ = dopri5(field, y0, 0.0, t_end, rtol=1e-11, atol=1e-11)
    t = torch.tensor(t_end, dtype=torch.float64)
    assert y1[0, 0].item() == pytest.approx(sde.mean_coef(t).item(), rel=1e-8)
    assert y1[0, 1].item() == pytest.approx(sde.std(t).item() ** 2, rel=1e-7, abs=1e-12)


def test_marginal_starts_at_data(sde: LinearSDE) -> None:
    t0 = torch.tensor(0.0, dtype=torch.float64)
    assert sde.mean_coef(t0).item() == 1.0
    assert sde.std(t0).item() == 0.0


def test_perturb_matches_kernel_moments(sde: LinearSDE, gen: torch.Generator) -> None:
    x0 = torch.tensor([[1.5, -2.0]], dtype=torch.float64).expand(200_000, 2)
    t = torch.full((x0.shape[0],), 0.4, dtype=torch.float64)
    xt = sde.perturb(x0, t, torch.randn(x0.shape, generator=gen, dtype=torch.float64))
    m, s = sde.mean_coef(t[0]).item(), sde.std(t[0]).item()
    se = s / math.sqrt(len(xt))
    assert torch.allclose(xt.mean(0), m * x0[0], atol=6 * se)
    assert xt.std(0).sub(s).abs().max().item() < 6 * s / math.sqrt(2 * len(xt))


@given(
    beta_min=st.floats(0.01, 1.0),
    width=st.floats(0.5, 30.0),
    t=st.floats(1e-4, 1.0),
)
def test_vp_family_properties(beta_min: float, width: float, t: float) -> None:
    vp, sub = VPSDE(beta_min, beta_min + width), SubVPSDE(beta_min, beta_min + width)
    tt = torch.tensor(t, dtype=torch.float64)
    m, s_vp, s_sub = vp.mean_coef(tt), vp.std(tt), sub.std(tt)
    # VP preserves unit variance: m^2 + s^2 = 1; sub-VP variance is never larger.
    assert (m**2 + s_vp**2).item() == pytest.approx(1.0, abs=1e-12)
    assert s_sub.item() <= s_vp.item() + 1e-12
    assert sub.g2(tt).item() <= vp.g2(tt).item() + 1e-12


def test_std_is_increasing(sde: LinearSDE) -> None:
    t = torch.linspace(1e-4, 1.0, 1000, dtype=torch.float64)
    assert torch.all(sde.std(t).diff() > 0)


def test_prior_logp_matches_torch_distributions(sde: LinearSDE, gen: torch.Generator) -> None:
    x = torch.randn(7, 3, generator=gen, dtype=torch.float64) * 2
    ref = torch.distributions.Normal(0.0, sde.prior_std).log_prob(x).sum(1)
    assert torch.allclose(sde.prior_logp(x), ref)


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="beta_min"):
        VPSDE(1.0, 0.5)
