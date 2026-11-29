# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""The Gaussian-mixture oracle: densities, scores and the Fokker-Planck equation."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from scoreflow import DiffusedGMM, GaussianMixture, LinearSDE
from scoreflow.likelihood import divergence_exact

F64 = torch.float64


def _torch_mixture(g: GaussianMixture) -> torch.distributions.MixtureSameFamily:
    return torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(probs=g.weights),
        torch.distributions.MultivariateNormal(g.means, covariance_matrix=g.covs),
    )


@given(seed=st.integers(0, 10_000), k=st.integers(1, 5), d=st.integers(1, 6))
def test_log_prob_matches_torch_reference(seed: int, k: int, d: int) -> None:
    g = torch.Generator().manual_seed(seed)
    mix = GaussianMixture.random(k, d, generator=g)
    x = 3 * torch.randn(16, d, generator=g, dtype=F64)
    assert torch.allclose(mix.log_prob(x), _torch_mixture(mix).log_prob(x), atol=1e-9)


@given(seed=st.integers(0, 10_000), k=st.integers(1, 5), d=st.integers(1, 6), t=st.floats(0.0, 1.0))
def test_score_is_gradient_of_log_density(seed: int, k: int, d: int, t: float) -> None:
    from scoreflow import VPSDE

    g = torch.Generator().manual_seed(seed)
    dg = DiffusedGMM(GaussianMixture.random(k, d, generator=g), VPSDE())
    x = (3 * torch.randn(8, d, generator=g, dtype=F64)).requires_grad_(True)
    tt = torch.full((8,), t, dtype=F64)
    lp, score = dg.log_prob_and_score(x, tt)
    (auto,) = torch.autograd.grad(lp.sum(), x)
    assert torch.allclose(score, auto, atol=1e-8, rtol=1e-6)


def test_per_sample_times_agree_with_scalar_time(sde: LinearSDE, gen: torch.Generator) -> None:
    dg = DiffusedGMM(GaussianMixture.anisotropic(), sde)
    x = 2 * torch.randn(6, 2, generator=gen, dtype=F64)
    ts = torch.tensor([0.01, 0.1, 0.3, 0.5, 0.8, 1.0], dtype=F64)
    batched = dg.score(x, ts)
    single = torch.cat([dg.score(x[i : i + 1], ts[i]) for i in range(6)])
    assert torch.allclose(batched, single)
    assert torch.allclose(
        dg.log_prob(x, ts), torch.cat([dg.at(float(t)).log_prob(x[i : i + 1]) for i, t in enumerate(ts)])
    )


def test_diffused_marginal_matches_monte_carlo(sde: LinearSDE, gen: torch.Generator) -> None:
    mix = GaussianMixture.anisotropic()
    n, t = 400_000, 0.35
    x0 = mix.sample(n, generator=gen)
    tt = torch.full((n,), t, dtype=F64)
    xt = sde.perturb(x0, tt, torch.randn(x0.shape, generator=gen, dtype=F64))
    pt = DiffusedGMM(mix, sde).at(t)
    se = xt.std(0) / math.sqrt(n)
    assert torch.all((xt.mean(0) - pt.mean()).abs() < 6 * se)
    emp2 = (xt[:, :, None] * xt[:, None, :]).mean(0)
    assert torch.allclose(emp2, pt.second_moment(), rtol=0.02, atol=0.02)


def test_moments_match_sampling(gen: torch.Generator) -> None:
    mix = GaussianMixture.ring()
    x = mix.sample(400_000, generator=gen)
    assert torch.allclose(x.mean(0), mix.mean(), atol=0.03)
    assert torch.allclose((x.T @ x) / len(x), mix.second_moment(), rtol=0.01, atol=0.05)


@pytest.mark.parametrize("t", [0.05, 0.3, 0.9])
def test_fokker_planck_equation(sde: LinearSDE, t: float, gen: torch.Generator) -> None:
    r"""The oracle must solve the forward Kolmogorov equation of its SDE.

    In log form:  d/dt log p = -d f - f x.grad log p + g^2/2 (lap log p + |grad log p|^2).
    Time derivative by 4th-order central differences, spatial terms by autograd.
    """
    dg = DiffusedGMM(GaussianMixture.anisotropic(), sde)
    x = dg.at(t).sample(64, generator=gen)
    d = x.shape[1]
    h = 1e-3

    def lp(s: float) -> torch.Tensor:
        return dg.log_prob(x, torch.tensor(s, dtype=F64))

    dlogp_dt = (-lp(t + 2 * h) + 8 * lp(t + h) - 8 * lp(t - h) + lp(t - 2 * h)) / (12 * h)
    tt = torch.tensor(t, dtype=F64)
    score, lap = divergence_exact(lambda z: dg.score(z, tt), x)
    f, g2 = sde.f(tt), sde.g2(tt)
    rhs = -d * f - f * (x * score).sum(1) + 0.5 * g2 * (lap + score.pow(2).sum(1))
    assert torch.allclose(dlogp_dt, rhs, rtol=1e-6, atol=1e-6)


def test_invalid_mixture() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        GaussianMixture(
            torch.tensor([0.5, 0.6], dtype=F64), torch.zeros(2, 1, dtype=F64), torch.ones(2, 1, 1, dtype=F64)
        )
