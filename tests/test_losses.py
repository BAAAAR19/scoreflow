# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Denoising score matching: equivalence with explicit score matching and time sampling."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from scoreflow import VESDE, VPSDE, DiffusedGMM, GaussianMixture, LinearSDE, ScoreModel, dsm_loss
from scoreflow.losses import sample_time, sample_time_importance

F64 = torch.float64


class OracleModel(ScoreModel):
    """Noise predictor built from the exact score, optionally perturbed by ``delta(x, t)``."""

    def __init__(self, sde: LinearSDE, gmm: GaussianMixture, perturb: float = 0.0) -> None:
        super().__init__(torch.nn.Identity(), sde)
        self.oracle, self.perturb_scale = DiffusedGMM(gmm, sde), perturb

    def delta(self, x: Tensor, t: Tensor) -> Tensor:
        return self.perturb_scale * torch.sin(x + t[:, None])

    def eps(self, x: Tensor, t: Tensor) -> Tensor:
        return -self.sde.std(t)[:, None] * self.oracle.score(x, t) + self.delta(x, t)


@pytest.mark.parametrize("sde", [VPSDE(), VESDE(sigma_max=10.0)], ids=["VP", "VE"])
def test_dsm_equals_explicit_score_matching_up_to_a_constant(sde: LinearSDE) -> None:
    r"""J_DSM(eps* + delta) - J_DSM(eps*) = E ||delta||^2  (Vincent, 2011).

    Common random numbers (same t, x0, z) for both evaluations cancel most of the noise.
    """
    gmm = GaussianMixture.anisotropic()
    n = 400_000
    x0 = gmm.sample(n, generator=torch.Generator().manual_seed(0))
    oracle, perturbed = OracleModel(sde, gmm), OracleModel(sde, gmm, perturb=0.3)

    def loss(model: OracleModel) -> float:
        return float(dsm_loss(model, x0, eps=1e-3, generator=torch.Generator().manual_seed(1)))

    gap = loss(perturbed) - loss(oracle)
    # E||delta||^2 / d at the same (t, x_t) draws
    g = torch.Generator().manual_seed(1)
    t = sample_time(n, 1e-3, sde.T, generator=g).to(F64)
    z = torch.randn(x0.shape, generator=g, dtype=F64)
    xt = sde.perturb(x0, t, z)
    expected = perturbed.delta(xt, t).pow(2).mean().item()
    assert gap == pytest.approx(expected, rel=0.03)


def test_stratified_times() -> None:
    t = sample_time(1000, 1e-3, 1.0, generator=torch.Generator().manual_seed(0))
    assert t.min() >= 1e-3
    assert t.max() <= 1.0
    # exactly one draw per stratum
    strata = ((t - 1e-3) / (1 - 1e-3) * 1000).floor().long()
    assert torch.equal(strata.sort().values, torch.arange(1000))


def test_importance_sampling_is_unbiased() -> None:
    """E_q[w h(t)] must equal (1/(T-eps)) int (g^2/s^2) h dt for any test function h."""
    sde, eps, n = VPSDE(), 1e-4, 400_000
    t, w = sample_time_importance(n, sde, eps, generator=torch.Generator().manual_seed(0))
    t, w = t.double(), w.double() / (sde.T - eps)
    h = lambda s: torch.cos(3 * s) + s  # noqa: E731
    is_est = (w * h(t)).mean().item()
    tg = torch.logspace(math.log10(eps), 0, 200_001, dtype=F64)
    integrand = sde.g2(tg) / sde.std(tg) ** 2 * h(tg)
    quad = torch.trapezoid(integrand, tg).item() / (sde.T - eps)
    assert is_est == pytest.approx(quad, rel=5e-3)
    # times concentrate near zero, where the weight is largest (uniform would give ~1%)
    assert (t < 0.01).double().mean() > 0.15


def test_importance_sampling_validation() -> None:
    model = OracleModel(VESDE(), GaussianMixture.ring())
    with pytest.raises(ValueError, match="importance sampling"):
        dsm_loss(model, torch.zeros(4, 2, dtype=F64), weighting="likelihood", importance_sampling=True)


def test_likelihood_weighting_upweights_small_times() -> None:
    sde = VPSDE()
    t = torch.tensor([1e-3, 0.5], dtype=F64)
    lam = sde.g2(t) / sde.std(t) ** 2
    assert lam[0] > 50 * lam[1]
