# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""scoreflow: score-based diffusion via SDEs, from first principles, verified against an analytic oracle."""

from __future__ import annotations

from .gmm import DiffusedGMM, GaussianMixture
from .likelihood import bits_per_dim, log_likelihood
from .losses import dsm_loss
from .metrics import energy_distance, mmd2_unbiased, mmd_permutation_test, sliced_wasserstein
from .nets import ResidualMLP, ScoreModel
from .ode import dopri5, fixed_step
from .samplers import dpm_solver, euler_maruyama, predictor_corrector, probability_flow, tweedie_denoise
from .sde import VESDE, VPSDE, LinearSDE, SubVPSDE
from .train import TrainConfig, train

__version__ = "0.1.0"

__all__ = [
    "VESDE",
    "VPSDE",
    "DiffusedGMM",
    "GaussianMixture",
    "LinearSDE",
    "ResidualMLP",
    "ScoreModel",
    "SubVPSDE",
    "TrainConfig",
    "__version__",
    "bits_per_dim",
    "dopri5",
    "dpm_solver",
    "dsm_loss",
    "energy_distance",
    "euler_maruyama",
    "fixed_step",
    "log_likelihood",
    "mmd2_unbiased",
    "mmd_permutation_test",
    "predictor_corrector",
    "probability_flow",
    "sliced_wasserstein",
    "train",
    "tweedie_denoise",
]
