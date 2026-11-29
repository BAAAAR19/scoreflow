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
    dpm_solver,
    euler_maruyama,
    mmd_permutation_test,
    predictor_corrector,
    probability_flow,
    tweedie_denoise,
)
from scoreflow.samplers import solver_grid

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


# ---------------------------------------------------------------------- exponential integrators


def test_half_log_snr_derivative(sde: LinearSDE) -> None:
    """``lambda'(t) = -g^2 / (2 s^2)``, the identity behind the exponential integrator."""
    t = torch.linspace(0.01, 1.0, 50, dtype=F64, requires_grad=True)
    (dlam,) = torch.autograd.grad(sde.half_log_snr(t).sum(), t)
    with torch.no_grad():
        expected = -sde.g2(t) / (2 * sde.std(t) ** 2)
    assert torch.allclose(dlam, expected, rtol=1e-8)


def test_time_from_half_log_snr_inverts(sde: LinearSDE) -> None:
    t = torch.linspace(1e-3, 1.0, 101, dtype=F64)
    assert torch.allclose(sde.time_from_half_log_snr(sde.half_log_snr(t)), t, atol=1e-12)


@pytest.mark.parametrize("grid", ["logsnr", "uniform"])
def test_solver_grid_endpoints_and_monotone(sde: LinearSDE, grid: str) -> None:
    ts = solver_grid(sde, 20, EPS, grid)
    assert ts[0] == sde.T
    assert ts[-1] == EPS
    assert bool((ts[1:] < ts[:-1]).all())
    if grid == "logsnr":
        steps = sde.half_log_snr(ts).diff()
        assert torch.allclose(steps, steps[0].expand_as(steps), rtol=1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_dpm_solver_exact_for_point_mass_in_one_step(sde: LinearSDE, order: int) -> None:
    """For point-mass data ``D(x, t) = mu`` is constant, so one step is the exact flow map."""
    mu = torch.tensor([[1.5, -0.5]], dtype=F64)
    dg = DiffusedGMM(GaussianMixture.isotropic(mu, 1e-9), sde)
    x_T = sde.prior_sample((16, 2), generator=torch.Generator().manual_seed(0), dtype=F64)
    x, stats = dpm_solver(sde, dg, x_T, 1, order=order, eps=EPS)
    tt = torch.tensor([sde.T, EPS], dtype=F64)
    m, s = sde.mean_coef(tt), sde.std(tt)
    exact = m[1] * mu + s[1] * (x_T - m[0] * mu) / s[0]  # x_t = m mu + s z, z conserved
    assert torch.allclose(x, exact, atol=1e-7)
    assert stats.nfe == 1


@pytest.mark.parametrize(("order", "grid"), [(1, "logsnr"), (2, "logsnr"), (2, "uniform")])
def test_dpm_solver_convergence_order(sde: LinearSDE, order: int, grid: str) -> None:
    from scoreflow.ode import empirical_order

    dg, x_T, _ = _setup(sde, 256)
    ref, _ = probability_flow(sde, dg, x_T, rtol=1e-10, atol=1e-10, eps=EPS)
    ns = [64, 128, 256, 512]
    errs = []
    for n in ns:
        x, _ = dpm_solver(sde, dg, x_T, n, order=order, grid=grid, eps=EPS)
        errs.append(float((x - ref).norm(dim=1).mean()))
    assert abs(empirical_order([1 / n for n in ns], errs) - order) < 0.25


def test_dpm_solver_matches_exact_marginal(sde: LinearSDE) -> None:
    dg, x_T, g = _setup(sde, 1500)
    x, _ = dpm_solver(sde, dg, x_T, 50, eps=EPS)
    ref = dg.at(EPS).sample(1500, generator=g)
    assert mmd_permutation_test(x, ref, n_permutations=300, generator=g).p_value > 0.01


def test_dpm_solver_is_stable_where_explicit_rk_is_not() -> None:
    """Sharp modes make the PF-ODE stiff near t = 0. At 32 score evaluations RK4 has left
    its stability region, while the exponential integrator absorbs the stiff linear part."""
    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.ring(std=0.02), sde)
    x_T = dg.at(sde.T).sample(256, generator=torch.Generator().manual_seed(0))
    ref, _ = probability_flow(sde, dg, x_T, rtol=1e-10, atol=1e-10, eps=EPS)
    rk4, _ = probability_flow(sde, dg, x_T, method="rk4", n_steps=8, eps=EPS)
    dpm, _ = dpm_solver(sde, dg, x_T, 32, eps=EPS)
    err_rk4, err_dpm = (rk4 - ref).norm(dim=1).mean(), (dpm - ref).norm(dim=1).mean()
    assert err_dpm < 1e-2
    assert err_rk4 > 0.1


def test_dpm_solver_validates_arguments() -> None:
    sde = VPSDE()
    dg, x_T, _ = _setup(sde, 4)
    with pytest.raises(ValueError, match="order"):
        dpm_solver(sde, dg, x_T, 10, order=3)
    with pytest.raises(ValueError, match="grid"):
        dpm_solver(sde, dg, x_T, 10, grid="karras")
    with pytest.raises(ValueError, match="n_steps"):
        dpm_solver(sde, dg, x_T, 0)
