# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Two-sample statistics: correctness against naive implementations, calibration and power."""

from __future__ import annotations

import math

import pytest
import torch

from scoreflow.metrics import (
    energy_distance,
    median_bandwidth,
    mmd2_unbiased,
    mmd_permutation_test,
    sliced_wasserstein,
)

F64 = torch.float64


def _naive_mmd2(x: torch.Tensor, y: torch.Tensor, bw: float) -> float:
    def k(a: torch.Tensor, b: torch.Tensor) -> float:
        return math.exp(-float((a - b).pow(2).sum()) / (2 * bw**2))

    m, n = len(x), len(y)
    sxx = sum(k(x[i], x[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    syy = sum(k(y[i], y[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    sxy = sum(k(x[i], y[j]) for i in range(m) for j in range(n)) / (m * n)
    return sxx + syy - 2 * sxy


def test_mmd_matches_naive(gen: torch.Generator) -> None:
    x, y = torch.randn(12, 3, generator=gen, dtype=F64), torch.randn(9, 3, generator=gen, dtype=F64) + 0.5
    assert mmd2_unbiased(x, y, 1.3) == pytest.approx(_naive_mmd2(x, y, 1.3), abs=1e-12)


def test_permutation_statistic_equals_direct_statistic(gen: torch.Generator) -> None:
    x, y = torch.randn(30, 2, generator=gen, dtype=F64), torch.randn(20, 2, generator=gen, dtype=F64)
    bw = median_bandwidth(torch.cat([x, y]))
    res = mmd_permutation_test(x, y, n_permutations=10, generator=gen)
    assert res.statistic == pytest.approx(mmd2_unbiased(x, y, bw), abs=1e-12)


def test_mmd_unbiased_under_null(gen: torch.Generator) -> None:
    vals = [
        mmd2_unbiased(torch.randn(50, 2, generator=gen), torch.randn(50, 2, generator=gen), 1.0) for _ in range(400)
    ]
    t = torch.tensor(vals)
    assert abs(t.mean().item()) < 4 * t.std().item() / math.sqrt(len(t))


@pytest.mark.slow
def test_permutation_test_controls_type_one_error() -> None:
    """Rejection rate at alpha = 0.05 under H0 must be consistent with <= 0.05."""
    g = torch.Generator().manual_seed(7)
    trials, alpha = 300, 0.05
    rejections = sum(
        mmd_permutation_test(
            torch.randn(40, 2, generator=g), torch.randn(40, 2, generator=g), n_permutations=99, generator=g
        ).p_value
        <= alpha
        for _ in range(trials)
    )
    # one-sided binomial upper bound: alpha + 3 sd
    assert rejections / trials <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / trials)


def test_permutation_test_has_power(gen: torch.Generator) -> None:
    x = torch.randn(200, 2, generator=gen)
    y = torch.randn(200, 2, generator=gen) * torch.tensor([1.0, 1.6])  # same mean, different covariance
    assert mmd_permutation_test(x, y, n_permutations=200, generator=gen).p_value < 0.01


def test_p_value_bounds(gen: torch.Generator) -> None:
    x = torch.randn(10, 2, generator=gen)
    res = mmd_permutation_test(x, x + 100.0, n_permutations=49, generator=gen)
    assert res.p_value == pytest.approx(1 / 50)  # the minimum attainable p-value


def test_energy_distance(gen: torch.Generator) -> None:
    x, y = torch.randn(15, 2, generator=gen, dtype=F64), torch.randn(11, 2, generator=gen, dtype=F64) + 1
    dxy = torch.cdist(x, y).mean()
    dxx = torch.cdist(x, x).sum() / (15 * 14)
    dyy = torch.cdist(y, y).sum() / (11 * 10)
    assert energy_distance(x, y) == pytest.approx(float(2 * dxy - dxx - dyy), abs=1e-6)
    assert energy_distance(x, y) > 0


def test_sliced_wasserstein_of_a_translation(gen: torch.Generator) -> None:
    """For y = x + c every projection is shifted by theta.c, so SW_2^2 = E[(theta.c)^2] = |c|^2/d."""
    d = 4
    x = torch.randn(500, d, generator=gen, dtype=F64)
    c = torch.tensor([3.0, 0.0, -4.0, 0.0], dtype=F64)
    sw = sliced_wasserstein(x, x + c, n_projections=20_000, generator=gen)
    assert sw == pytest.approx(float(c.norm()) / math.sqrt(d), rel=0.02)
    assert sliced_wasserstein(x, x, generator=gen) == 0.0
    with pytest.raises(ValueError, match="equal shape"):
        sliced_wasserstein(x, x[:10])


def test_bandwidth_ignores_group_order(gen: torch.Generator) -> None:
    """Above the subsampling cap the bandwidth must come from both groups, not a prefix."""
    x = torch.randn(3000, 2, generator=gen, dtype=F64)
    y = 50 * torch.randn(3000, 2, generator=gen, dtype=F64)
    bw = median_bandwidth(torch.cat([x, y]))
    assert bw > 5 * median_bandwidth(x)  # a prefix (all-x) bandwidth would be ~1.7
    assert median_bandwidth(torch.zeros(5, 2)) > 0  # collapsed sample: finite kernel


def test_mmd_requires_two_samples() -> None:
    with pytest.raises(ValueError, match="two samples"):
        mmd2_unbiased(torch.zeros(1, 2), torch.zeros(3, 2))
