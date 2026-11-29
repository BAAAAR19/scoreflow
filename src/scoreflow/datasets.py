# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Datasets: analytic Gaussian mixtures and the UCI optical digits (bundled with scikit-learn).

The digits are 8x8 images with 17 integer intensity levels ``k in {0, ..., 16}``. We use
uniform dequantisation ``y = (k + u)/17, u ~ U[0,1)^64`` and the affine map ``x = 2y - 1``.
By Jensen's inequality ``log P(k) >= E_u[log p_y((k+u)/17)] - 64 log 17``, so continuous
log-likelihoods convert to a valid *upper bound* on discrete bits/dim (Theis et al., 2016).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["DIGIT_LEVELS", "DigitsData", "dequantize", "digits_log_jacobian", "load_digits", "to_levels"]

DIGIT_LEVELS = 17


@dataclass
class DigitsData:
    train: Tensor  # (N_train, 64) integer levels as float
    test: Tensor  # (N_test, 64)
    train_labels: Tensor
    test_labels: Tensor


def load_digits(test_fraction: float = 0.2, seed: int = 0) -> DigitsData:
    """Stratification-free random train/test split of scikit-learn's ``load_digits``."""
    from sklearn.datasets import load_digits as _load

    ds = _load()
    x = torch.as_tensor(ds.data, dtype=torch.float32)
    y = torch.as_tensor(ds.target)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    n_test = round(test_fraction * len(x))
    te, tr = perm[:n_test], perm[n_test:]
    return DigitsData(x[tr], x[te], y[tr], y[te])


def dequantize(levels: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
    """Integer levels -> continuous data in ``(-1, 1)`` via uniform dequantisation."""
    u = torch.rand(levels.shape, generator=generator, dtype=levels.dtype)
    return 2.0 * (levels + u) / DIGIT_LEVELS - 1.0


def to_levels(x: Tensor) -> Tensor:
    """Inverse map for visualisation: continuous ``x`` -> intensities in ``[0, 16]``."""
    return ((x + 1.0) / 2.0 * DIGIT_LEVELS - 0.5).clamp(0, DIGIT_LEVELS - 1)


def digits_log_jacobian(dim: int = 64) -> float:
    """``log|det|`` of ``k + u -> x`` is ``D log(2/17)``; add it to ``log p_x`` to get ``log P(k)``."""
    return dim * math.log(2.0 / DIGIT_LEVELS)
