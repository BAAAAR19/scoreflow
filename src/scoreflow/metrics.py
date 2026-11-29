# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Two-sample statistics for evaluating generative models.

* Unbiased squared MMD with a Gaussian RBF kernel (Gretton et al., 2012) and an exact
  permutation test whose p-value is valid in finite samples.
* Energy distance (Szekely & Rizzo, 2013), the MMD of the distance-induced kernel.
* Sliced 2-Wasserstein distance computed from sorted 1-D projections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "TestResult",
    "energy_distance",
    "median_bandwidth",
    "mmd2_unbiased",
    "mmd_permutation_test",
    "sliced_wasserstein",
]


def _sqdist(x: Tensor, y: Tensor) -> Tensor:
    return (x.pow(2).sum(1, keepdim=True) + y.pow(2).sum(1)[None] - 2 * x @ y.T).clamp_min(0.0)


def median_bandwidth(z: Tensor, max_points: int = 2000) -> float:
    """Median heuristic: the median pairwise Euclidean distance of the pooled sample.

    Large samples are subsampled at *random positions* (fixed seed), never by taking a
    prefix: the pooled sample is ``cat([x, y])``, so a prefix would be all-``x`` and make
    the kernel depend on the group labels, breaking permutation-test validity.
    A small floor keeps the kernel finite for collapsed samples.
    """
    if len(z) > max_points:
        idx = torch.randperm(len(z), generator=torch.Generator().manual_seed(0))[:max_points]
        z = z[idx.to(z.device)]
    d = _sqdist(z, z)
    iu = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    return max(float(d[iu[0], iu[1]].median().sqrt()), 1e-8)


def _rbf(sq: Tensor, bandwidth: float) -> Tensor:
    return torch.exp(-sq / (2 * bandwidth**2))


def mmd2_unbiased(x: Tensor, y: Tensor, bandwidth: float | None = None) -> float:
    """Unbiased U-statistic estimate of ``MMD^2_k(P, Q)`` with an RBF kernel."""
    m, n = len(x), len(y)
    if m < 2 or n < 2:
        raise ValueError("need at least two samples per group")
    bw = bandwidth if bandwidth is not None else median_bandwidth(torch.cat([x, y]))
    kxx, kyy, kxy = _rbf(_sqdist(x, x), bw), _rbf(_sqdist(y, y), bw), _rbf(_sqdist(x, y), bw)
    sxx = (kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1))
    syy = (kyy.sum() - kyy.diagonal().sum()) / (n * (n - 1))
    return float(sxx + syy - 2 * kxy.mean())


@dataclass
class TestResult:
    statistic: float
    p_value: float
    n_permutations: int

    __test__ = False  # keep pytest from collecting this dataclass


def mmd_permutation_test(
    x: Tensor,
    y: Tensor,
    *,
    n_permutations: int = 500,
    bandwidth: float | None = None,
    generator: torch.Generator | None = None,
) -> TestResult:
    """Permutation test of ``H0: P = Q`` using the unbiased MMD^2 statistic.

    The pooled kernel matrix ``K`` is computed once. For group-indicator matrices
    ``A (P x N)`` the within-group sums are ``diag(A K A^T)``, so all permutations are
    evaluated with two matrix products. The p-value ``(1 + #{T_pi >= T}) / (1 + P)``
    is exactly valid (super-uniform) under ``H0`` for any sample size.
    """
    m, n = len(x), len(y)
    # float64 on CPU (MPS has no float64): the cross-group sum is recovered by
    # subtracting O(N^2) totals, which loses precision in float32.
    z = torch.cat([x, y]).detach().cpu().double()
    bw = bandwidth if bandwidth is not None else median_bandwidth(z)
    k = _rbf(_sqdist(z, z), bw)
    k = k - torch.diag_embed(k.diagonal())  # drop i == j terms once for all permutations
    total = k.sum()

    def stats(a: Tensor) -> Tensor:  # a: (P, N) indicator of group X
        ka = a @ k  # (P, N)
        sxx = (ka * a).sum(1)
        b = 1.0 - a
        syy = ((b @ k) * b).sum(1)
        sxy = (total - sxx - syy) / 2.0
        return sxx / (m * (m - 1)) + syy / (n * (n - 1)) - 2 * sxy / (m * n)

    obs = torch.zeros(1, m + n, dtype=z.dtype, device=z.device)
    obs[0, :m] = 1.0
    t_obs = float(stats(obs)[0])
    perms = torch.argsort(torch.rand(n_permutations, m + n, generator=generator), dim=1)
    a = (perms < m).to(device=z.device, dtype=z.dtype)
    t_perm = stats(a)
    p = (1 + int((t_perm >= t_obs).sum())) / (1 + n_permutations)
    return TestResult(t_obs, p, n_permutations)


def _offdiag_sum(a: Tensor) -> Tensor:
    # the diagonal of a computed distance matrix carries round-off, never true signal
    return a.sum() - a.diagonal().sum()


def energy_distance(x: Tensor, y: Tensor) -> float:
    """Unbiased energy distance ``2 E|X-Y| - E|X-X'| - E|Y-Y'|`` (zero iff ``P = Q``)."""
    m, n = len(x), len(y)
    dxy = _sqdist(x, y).sqrt().mean()
    dxx = _offdiag_sum(_sqdist(x, x).sqrt()) / (m * (m - 1))
    dyy = _offdiag_sum(_sqdist(y, y).sqrt()) / (n * (n - 1))
    return float(2 * dxy - dxx - dyy)


def sliced_wasserstein(
    x: Tensor, y: Tensor, *, n_projections: int = 256, generator: torch.Generator | None = None
) -> float:
    """Monte-Carlo sliced 2-Wasserstein distance between equal-size empirical measures.

    In 1-D the optimal coupling is monotone, so ``W_2^2`` between projections is the mean
    squared difference of the sorted projected samples.
    """
    if x.shape != y.shape:
        raise ValueError("sliced_wasserstein expects samples of equal shape")
    d = x.shape[1]
    theta = torch.randn(d, n_projections, generator=generator, dtype=x.dtype).to(x.device)
    theta = theta / theta.norm(dim=0, keepdim=True)
    px, _ = torch.sort(x @ theta, dim=0)
    py, _ = torch.sort(y @ theta, dim=0)
    return math.sqrt(float((px - py).pow(2).mean()))
