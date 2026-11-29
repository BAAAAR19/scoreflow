# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Networks, EMA, determinism and an end-to-end learning check against the oracle."""

from __future__ import annotations

import pytest
import torch

from scoreflow import VPSDE, DiffusedGMM, GaussianMixture, ResidualMLP, ScoreModel, TrainConfig, train
from scoreflow.datasets import dequantize, digits_log_jacobian, load_digits, to_levels
from scoreflow.nets import FourierTimeEmbedding
from scoreflow.train import EMA


def test_shapes_and_identity_initialisation() -> None:
    net = ResidualMLP(3, width=32, depth=2, t_dim=16)
    x, t = torch.randn(5, 3), torch.rand(5)
    assert net(x, t).shape == (5, 3)
    h = torch.randn(5, 32)
    temb = torch.randn(5, 16)
    assert torch.equal(net.blocks[0](h, temb), h)  # zero-initialised residual branch


def test_fourier_embedding_is_deterministic_and_bounded() -> None:
    a, b = FourierTimeEmbedding(8, seed=3), FourierTimeEmbedding(8, seed=3)
    t = torch.rand(4)
    assert torch.equal(a(t), b(t))
    assert a(t).abs().max() <= 1.0
    with pytest.raises(ValueError, match="even"):
        FourierTimeEmbedding(7)


def test_score_model_parameterisation() -> None:
    sde = VPSDE()
    model = ScoreModel(ResidualMLP(2, width=16, depth=1, t_dim=8), sde)
    x, t = torch.randn(4, 2), torch.rand(4) * 0.9 + 0.1
    assert torch.allclose(model(x, t), -model.eps(x, t) / sde.std(t)[:, None])


def test_ema_update_rule() -> None:
    lin = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(lin.weight)
    ema = EMA(lin, decay=0.5)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema.update(lin)  # effective decay min(0.5, 2/11) = 2/11
    assert ema.shadow.weight.item() == pytest.approx(1 - 2 / 11)


def _fit(seed: int, steps: int) -> ScoreModel:
    torch.manual_seed(seed)  # parameter initialisation
    sde = VPSDE()
    gmm = GaussianMixture.isotropic(torch.tensor([[-2.0, 0.0], [2.0, 0.0]]), 0.5).to(torch.float32)
    model = ScoreModel(ResidualMLP(2, width=64, depth=2, t_dim=32), sde, sigma_data=2.0)
    cfg = TrainConfig(steps=steps, batch_size=256, warmup=50, log_every=steps, seed=seed, ema_decay=0.99)
    return train(model, lambda n, g: gmm.sample(n, generator=g), cfg, log=None).ema_model


def test_training_is_deterministic() -> None:
    a, b = _fit(0, 20), _fit(0, 20)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)


def test_training_learns_the_score() -> None:
    sde = VPSDE()
    gmm = GaussianMixture.isotropic(torch.tensor([[-2.0, 0.0], [2.0, 0.0]]), 0.5).to(torch.float32)
    model = _fit(1, 1500)
    oracle = DiffusedGMM(gmm, sde)
    g = torch.Generator().manual_seed(0)
    for t in (0.1, 0.5):
        tt = torch.full((2000,), t)
        x = oracle.at(t).sample(2000, generator=g)
        with torch.no_grad():
            err = (model(x, tt) - oracle(x, tt)).pow(2).sum(1).mean()
        ref = oracle(x, tt).pow(2).sum(1).mean()
        assert (err / ref).item() < 0.05  # relative Fisher divergence below 5%


def test_early_stopping_returns_best_checkpoint() -> None:
    """The returned EMA weights must be those of the step with the best validation score."""
    torch.manual_seed(0)
    sde = VPSDE()
    model = ScoreModel(ResidualMLP(2, width=16, depth=1, t_dim=8, dropout=0.1), sde)
    scores = iter([3.0, 1.0, 2.0])  # best at the second evaluation (step 20)
    snapshots: dict[int, dict[str, torch.Tensor]] = {}

    def evaluate(m: ScoreModel) -> float:
        snapshots[len(snapshots)] = {k: v.clone() for k, v in m.state_dict().items()}
        return next(scores)

    cfg = TrainConfig(steps=30, batch_size=32, warmup=5, log_every=10, eval_every=10)
    res = train(model, lambda n, g: torch.randn(n, 2, generator=g), cfg, log=None, evaluate=evaluate)
    assert res.best_step == 20
    assert [s for s, _ in res.eval_history] == [10, 20, 30]
    for k, v in res.ema_model.state_dict().items():
        assert torch.equal(v, snapshots[1][k])


def test_digits_preprocessing_round_trip() -> None:
    data = load_digits()
    assert data.train.shape[1] == 64
    assert len(data.train) + len(data.test) == 1797
    x = dequantize(data.train[:100], generator=torch.Generator().manual_seed(0))
    assert x.min() >= -1
    assert x.max() < 1
    assert torch.allclose(to_levels(x).round(), data.train[:100], atol=0.51)
    assert digits_log_jacobian(64) < 0
