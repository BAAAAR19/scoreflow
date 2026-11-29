# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Samplers driven by the exact score must reproduce the exact marginal p_eps."""

from __future__ import annotations

import pytest
import torch

from scoreflow import (
    VPSDE,
    DiffusedGMM,
    GaussianMixture,
    LinearSDE,
    euler_maruyama,
    mmd_permutation_test,
    predictor_corrector,
    probability_flow,
    tweedie_denoise,
)

F64 = torch.float64
EPS = 1e-3


def _setup(sde: LinearSDE, n: int, seed: int = 0) -> tuple[DiffusedGMM, torch.Tensor, torch.Generator]:
    g = torch.Generator().manual_seed(seed)
    dg = DiffusedGMM(GaussianMixture.ring(), sde)
    # start from the exact p_T so that only discretisation error remains
    return dg, dg.at(sde.T).sample(n, generator=g), g


def test_probability_flow_matches_exact_marginal(sde: LinearSDE) -> None:
    dg, x_T, g = _setup(sde, 1500)
    x, stats = probability_flow(sde, dg, x_T, rtol=1e-6, atol=1e-6, eps=EPS)
    ref = dg.at(EPS).sample(1500, generator=g)
    assert mmd_permutation_test(x, ref, n_permutations=300, generator=g).p_value > 0.01
    assert stats.nfe < 2000


def test_euler_maruyama_matches_exact_marginal(sde: LinearSDE) -> None:
    dg, x_T, g = _setup(sde, 1500)
    x = euler_maruyama(sde, dg, x_T, 1000, eps=EPS, generator=g)
    ref = dg.at(EPS).sample(1500, generator=g)
    assert mmd_permutation_test(x, ref, n_permutations=300, generator=g).p_value > 0.01


def test_euler_maruyama_weak_error_decreases() -> None:
    """Weak order 1: the second-moment error should shrink roughly 10x for 10x more steps."""
    sde = VPSDE()
    dg, x_T, g = _setup(sde, 100_000)
    target = dg.at(EPS).second_moment().trace().item()

    def err(n: int) -> float:
        x = euler_maruyama(sde, dg, x_T, n, eps=EPS, generator=g)
        return abs(x.pow(2).sum(1).mean().item() - target)

    e10, e100 = err(10), err(100)
    assert e100 < e10 / 4


def test_predictor_corrector_runs_and_is_close(gen: torch.Generator) -> None:
    sde = VPSDE()
    dg, x_T, g = _setup(sde, 1500)
    x = predictor_corrector(sde, dg, x_T, 200, snr=0.05, eps=EPS, generator=g)
    ref = dg.at(EPS).sample(1500, generator=g)
    assert mmd_permutation_test(x, ref, n_permutations=300, generator=g).p_value > 0.01


@pytest.mark.parametrize("method", ["euler", "heun", "rk4"])
def test_fixed_step_probability_flow(method: str) -> None:
    sde = VPSDE()
    dg, x_T, _ = _setup(sde, 64)
    ref, _ = probability_flow(sde, dg, x_T, rtol=1e-9, atol=1e-9, eps=EPS)
    coarse, _ = probability_flow(sde, dg, x_T, method=method, n_steps=50, eps=EPS)
    fine, _ = probability_flow(sde, dg, x_T, method=method, n_steps=400, eps=EPS)
    assert (fine - ref).abs().max() < (coarse - ref).abs().max()


def test_probability_flow_is_a_bijection() -> None:
    """Integrating the PF-ODE forward (eps -> T) and back (T -> eps) recovers the data."""
    from scoreflow.ode import dopri5

    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.anisotropic(), sde)
    x0 = dg.at(EPS).sample(64, generator=torch.Generator().manual_seed(3))

    def field(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        tb = t.expand(x.shape[0])
        return sde.reverse_drift(x, tb, dg(x, tb), prob_flow=True)

    x_T, _ = dopri5(field, x0, EPS, 1.0, rtol=1e-10, atol=1e-10)
    x_back, _ = probability_flow(sde, dg, x_T, rtol=1e-10, atol=1e-10, eps=EPS)
    assert torch.allclose(x_back, x0, atol=1e-6)


def test_tweedie_matches_gaussian_posterior_mean(sde: LinearSDE, gen: torch.Generator) -> None:
    mu, sigma, t = torch.tensor([1.0, -2.0], dtype=F64), 0.7, 0.4
    dg = DiffusedGMM(GaussianMixture.isotropic(mu[None], sigma), sde)
    xt = dg.at(t).sample(10, generator=gen)
    tt = torch.tensor(t, dtype=F64)
    m, s = sde.mean_coef(tt), sde.std(tt)
    # conjugate Gaussian: E[x0 | xt] = mu + m sigma^2 / (m^2 sigma^2 + s^2) (xt - m mu)
    post = mu + m * sigma**2 / (m**2 * sigma**2 + s**2) * (xt - m * mu)
    assert torch.allclose(tweedie_denoise(sde, dg, xt, t), post, atol=1e-10)


def test_samplers_validate_steps() -> None:
    sde = VPSDE()
    dg, x_T, _ = _setup(sde, 4)
    with pytest.raises(ValueError, match="n_steps"):
        euler_maruyama(sde, dg, x_T, 0)
