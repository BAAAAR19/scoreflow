# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
from hypothesis import settings

from scoreflow import VESDE, VPSDE, LinearSDE, SubVPSDE

settings.register_profile("ci", max_examples=25, deadline=None)
settings.load_profile("ci")

ALL_SDES: list[LinearSDE] = [VPSDE(), SubVPSDE(), VESDE(sigma_min=0.01, sigma_max=10.0)]


@pytest.fixture(params=ALL_SDES, ids=lambda s: type(s).__name__)
def sde(request: pytest.FixtureRequest) -> LinearSDE:
    sde: LinearSDE = request.param
    return sde


@pytest.fixture
def gen() -> torch.Generator:
    return torch.Generator().manual_seed(1234)
