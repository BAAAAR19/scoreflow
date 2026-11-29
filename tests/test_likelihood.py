# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Divergence estimators and exact probability-flow likelihoods."""

from __future__ import annotations

import math

import pytest
import torch

from scoreflow import VPSDE, DiffusedGMM, GaussianMixture, LinearSDE, bits_per_dim, log_likelihood
from scoreflow.likelihood import divergence_exact, divergence_hutchinson, make_probe

F64 = torch.float64


def test_exact_divergence_equals_jacobian_trace(gen: torch.Generator) -> None:
    net = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)).double()
    x = torch.randn(3, 4, generator=gen, dtype=F64)
    out, div = divergence_exact(net, x)
    for i in range(3):
        jac = torch.autograd.functional.jacobian(net, x[i])
        assert div[i].item() == pytest.approx(torch.trace(jac).item(), abs=1e-10)
    assert torch.allclose(out, net(x))


@pytest.mark.parametrize("kind", ["gaussian", "rademacher"])
def test_hutchinson_mean_and_variance(kind: str, gen: torch.Generator) -> None:
    """Unbiasedness and the closed-form variance for a symmetric linear map."""
    d, n = 6, 200_000
    m = torch.randn(d, d, generator=gen, dtype=F64)
    a = (m + m.T) / 2
    x = torch.zeros(n, d, dtype=F64)
    probe = make_probe((n, d), kind, gen, F64)  # type: ignore[arg-type]
    _, est = divergence_hutchinson(lambda z: z @ a.T, x, probe)
    fro2, diag2 = a.pow(2).sum().item(), a.diagonal().pow(2).sum().item()
    var_theory = 2 * fro2 if kind == "gaussian" else 2 * (fro2 - diag2)
    assert est.mean().item() == pytest.approx(torch.trace(a).item(), abs=6 * math.sqrt(var_theory / n))
    # sample variance of a sum of squares has relative s.e. ~ sqrt(2/n) * kurtosis factor
    assert est.var().item() == pytest.approx(var_theory, rel=0.03)


def test_log_likelihood_rejects_1d_input() -> None:
    sde = VPSDE()
    with pytest.raises(ValueError, match="event dimension"):
        log_likelihood(sde, lambda x, t: -x, torch.zeros(4, dtype=F64))


def test_unknown_probe() -> None:
    with pytest.raises(ValueError, match="no probe"):
        make_probe((2, 2), "exact", None, F64)


@pytest.mark.parametrize("eps", [1e-3, 1e-2])
def test_oracle_likelihood_is_exact(sde: LinearSDE, eps: float, gen: torch.Generator) -> None:
    """With the exact score and exact log p_T, the PF-ODE likelihood equals log p_eps."""
    dg = DiffusedGMM(GaussianMixture.anisotropic(), sde)
    x = dg.at(eps).sample(32, generator=gen)
    t_end = torch.tensor(sde.T, dtype=F64)
    res = log_likelihood(sde, dg, x, eps=eps, rtol=1e-9, atol=1e-9, prior_log_prob=lambda z: dg.log_prob(z, t_end))
    exact = dg.log_prob(x, torch.tensor(eps, dtype=F64))
    assert torch.allclose(res.log_prob, exact, atol=1e-5)


def test_stationary_gaussian_needs_no_prior_correction(gen: torch.Generator) -> None:
    """N(0, I) is invariant under the VP SDE, so the default prior is exact."""
    sde = VPSDE()
    std_normal = GaussianMixture.isotropic(torch.zeros(1, 3, dtype=F64), 1.0)
    dg = DiffusedGMM(std_normal, sde)
    x = torch.randn(16, 3, generator=gen, dtype=F64)
    res = log_likelihood(sde, dg, x, eps=1e-3, rtol=1e-9, atol=1e-9)
    assert torch.allclose(res.log_prob, std_normal.log_prob(x), atol=1e-6)
    # score = -x makes the probability-flow drift  -beta x/2 + beta x/2  vanish identically
    assert torch.allclose(res.prior_point, x, atol=1e-9)


@pytest.mark.parametrize("kind", ["rademacher", "gaussian"])
def test_hutchinson_likelihood_is_unbiased(kind: str) -> None:
    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.ring(), sde)
    x = dg.at(1e-3).sample(1, generator=torch.Generator().manual_seed(0)).expand(256, 2).contiguous()
    exact = log_likelihood(sde, dg, x[:1], rtol=1e-7, atol=1e-7).log_prob
    est = log_likelihood(sde, dg, x, estimator=kind, rtol=1e-7, atol=1e-7, generator=torch.Generator().manual_seed(1))  # type: ignore[arg-type]
    se = est.log_prob.std().item() / math.sqrt(len(x))
    assert est.log_prob.std().item() > 0  # it really is stochastic
    assert est.log_prob.mean().item() == pytest.approx(exact.item(), abs=5 * se)


def test_bits_per_dim() -> None:
    lp = torch.tensor([-64 * math.log(2.0)])
    assert bits_per_dim(lp, 64).item() == pytest.approx(1.0)
    assert bits_per_dim(lp, 64, log_jacobian=64 * math.log(2.0)).item() == pytest.approx(0.0)
