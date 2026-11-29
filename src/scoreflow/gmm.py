# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Gaussian mixtures as an *analytic oracle* for diffusion models.

Gaussian mixtures are closed under the linear SDEs of :mod:`scoreflow.sde`: if
``p_0 = sum_k pi_k N(mu_k, Sigma_k)`` then

.. math::  p_t = \\sum_k \\pi_k\\, \\mathcal N\\big(m(t)\\mu_k,\\; m(t)^2\\Sigma_k + s(t)^2 I\\big),

so the diffused density, its score and every moment are available in closed form for all
``t``. This lets us separate the three error sources of a diffusion model: score
*estimation* error (learned vs. oracle score), time *discretisation* error (sampler with
the oracle score) and *prior mismatch* (``p_T`` vs. ``N(0, prior_std^2 I)``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .sde import LinearSDE

__all__ = ["DiffusedGMM", "GaussianMixture"]


def _mixture_log_prob_and_score(x: Tensor, log_w: Tensor, means: Tensor, covs: Tensor) -> tuple[Tensor, Tensor]:
    """Log-density and score of a Gaussian mixture, batched with broadcasting.

    Args:
        x: ``(B, d)`` evaluation points.
        log_w: ``(K,)`` log mixture weights.
        means: ``(B or 1, K, d)`` component means.
        covs: ``(B or 1, K, d, d)`` component covariances (SPD).

    Returns:
        ``(B,)`` log-densities and ``(B, d)`` scores ``grad_x log p(x)``.
    """
    d = x.shape[-1]
    chol = torch.linalg.cholesky(covs)  # (B|1, K, d, d)
    diff = x[:, None, :] - means  # (B, K, d)
    # z = L^{-1} (x - mu);  ||z||^2 is the Mahalanobis distance.
    z = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False)  # (B, K, d, 1)
    maha = z.squeeze(-1).pow(2).sum(-1)  # (B, K)
    half_logdet = torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)  # (B|1, K)
    log_comp = -0.5 * maha - half_logdet - 0.5 * d * math.log(2 * math.pi)
    joint = log_w + log_comp  # (B, K)
    log_prob = torch.logsumexp(joint, dim=-1)
    resp = torch.softmax(joint, dim=-1)  # posterior responsibilities
    # Sigma^{-1} (x - mu) = L^{-T} z
    prec_diff = torch.linalg.solve_triangular(chol.mT, z, upper=True).squeeze(-1)  # (B, K, d)
    score = -(resp.unsqueeze(-1) * prec_diff).sum(1)
    return log_prob, score


@dataclass(frozen=True)
class GaussianMixture:
    """A finite Gaussian mixture ``sum_k weights[k] N(means[k], covs[k])`` in ``R^d``."""

    weights: Tensor  # (K,)
    means: Tensor  # (K, d)
    covs: Tensor  # (K, d, d)

    def __post_init__(self) -> None:
        k, d = self.means.shape
        if self.weights.shape != (k,) or self.covs.shape != (k, d, d):
            raise ValueError("inconsistent mixture parameter shapes")
        if not torch.allclose(self.weights.sum(), torch.ones((), dtype=self.weights.dtype)):
            raise ValueError("mixture weights must sum to one")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def isotropic(cls, means: Tensor, std: float | Tensor, weights: Tensor | None = None) -> GaussianMixture:
        k, d = means.shape
        std_t = torch.as_tensor(std, dtype=means.dtype).expand(k)
        covs = std_t[:, None, None] ** 2 * torch.eye(d, dtype=means.dtype)
        w = torch.full((k,), 1.0 / k, dtype=means.dtype) if weights is None else weights
        return cls(w, means, covs)

    @classmethod
    def ring(
        cls, n_modes: int = 8, radius: float = 4.0, std: float = 0.35, dtype: torch.dtype = torch.float64
    ) -> GaussianMixture:
        """Equal-weight isotropic modes on a circle: the classic mode-coverage benchmark."""
        ang = torch.arange(n_modes, dtype=dtype) * (2 * math.pi / n_modes)
        means = radius * torch.stack([ang.cos(), ang.sin()], dim=-1)
        return cls.isotropic(means, std)

    @classmethod
    def anisotropic(cls, dtype: torch.dtype = torch.float64) -> GaussianMixture:
        """Three unequal-weight, strongly correlated components (ill-conditioned scores)."""
        means = torch.tensor([[-3.0, -1.5], [2.5, 2.0], [1.5, -3.0]], dtype=dtype)
        weights = torch.tensor([0.5, 0.3, 0.2], dtype=dtype)

        def rot(theta: float) -> Tensor:
            c, s = math.cos(theta), math.sin(theta)
            return torch.tensor([[c, -s], [s, c]], dtype=dtype)

        covs = []
        for theta, (a, b) in zip((0.6, -0.9, 0.0), ((2.0, 0.08), (1.2, 0.05), (0.5, 0.5)), strict=True):
            r = rot(theta)
            covs.append(r @ torch.diag(torch.tensor([a, b], dtype=dtype)) @ r.T)
        return cls(weights, means, torch.stack(covs))

    @classmethod
    def random(
        cls, n_modes: int, dim: int, *, generator: torch.Generator | None = None, dtype: torch.dtype = torch.float64
    ) -> GaussianMixture:
        """Random mixture with Wishart-like covariances (used for property-based tests)."""
        means = 3.0 * torch.randn(n_modes, dim, generator=generator, dtype=dtype)
        a = torch.randn(n_modes, dim, dim, generator=generator, dtype=dtype) / math.sqrt(dim)
        covs = a @ a.mT + 0.1 * torch.eye(dim, dtype=dtype)
        logits = torch.randn(n_modes, generator=generator, dtype=dtype)
        return cls(torch.softmax(logits, 0), means, covs)

    # ------------------------------------------------------------------ properties
    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_modes(self) -> int:
        return int(self.means.shape[0])

    def to(self, dtype: torch.dtype) -> GaussianMixture:
        return GaussianMixture(self.weights.to(dtype), self.means.to(dtype), self.covs.to(dtype))

    def mean(self) -> Tensor:
        return self.weights @ self.means

    def second_moment(self) -> Tensor:
        """``E[x x^T] = sum_k pi_k (Sigma_k + mu_k mu_k^T)``."""
        outer = self.covs + self.means[:, :, None] * self.means[:, None, :]
        return torch.einsum("k,kij->ij", self.weights, outer)

    # ------------------------------------------------------------------ density / score / sampling
    def log_prob(self, x: Tensor) -> Tensor:
        return _mixture_log_prob_and_score(x, self.weights.log(), self.means[None], self.covs[None])[0]

    def score(self, x: Tensor) -> Tensor:
        return _mixture_log_prob_and_score(x, self.weights.log(), self.means[None], self.covs[None])[1]

    def sample(self, n: int, *, generator: torch.Generator | None = None) -> Tensor:
        idx = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        chol = torch.linalg.cholesky(self.covs)
        z = torch.randn(n, self.dim, generator=generator, dtype=self.means.dtype)
        out: Tensor = self.means[idx] + (chol[idx] @ z.unsqueeze(-1)).squeeze(-1)
        return out

    def entropy_mc(self, n: int = 200_000, *, generator: torch.Generator | None = None) -> tuple[float, float]:
        """Monte-Carlo estimate (and its standard error) of the differential entropy."""
        nll = -self.log_prob(self.sample(n, generator=generator))
        return float(nll.mean()), float(nll.std() / math.sqrt(n))


class DiffusedGMM:
    """The exact time-marginals ``p_t`` of a :class:`GaussianMixture` pushed through an SDE."""

    def __init__(self, gmm: GaussianMixture, sde: LinearSDE) -> None:
        self.gmm, self.sde = gmm, sde

    def _params(self, t: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        t = t.to(dtype).reshape(-1)  # (B,) or (1,)
        m = self.sde.mean_coef(t)[:, None, None]
        s = self.sde.std(t)[:, None, None, None]
        means = m * self.gmm.means.to(dtype)[None]
        eye = torch.eye(self.gmm.dim, dtype=dtype)
        covs = m[..., None] ** 2 * self.gmm.covs.to(dtype)[None] + s**2 * eye
        return means, covs

    def at(self, t: float) -> GaussianMixture:
        """The marginal ``p_t`` at a single time, as a :class:`GaussianMixture`."""
        dtype = self.gmm.means.dtype
        means, covs = self._params(torch.tensor(t, dtype=dtype), dtype)
        return GaussianMixture(self.gmm.weights, means[0], covs[0])

    def log_prob_and_score(self, x: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        means, covs = self._params(t, x.dtype)
        return _mixture_log_prob_and_score(x, self.gmm.weights.to(x.dtype).log(), means, covs)

    def log_prob(self, x: Tensor, t: Tensor) -> Tensor:
        return self.log_prob_and_score(x, t)[0]

    def score(self, x: Tensor, t: Tensor) -> Tensor:
        """Exact score ``grad_x log p_t(x)``; ``t`` is 0-d or ``(B,)``."""
        return self.log_prob_and_score(x, t)[1]

    __call__ = score
