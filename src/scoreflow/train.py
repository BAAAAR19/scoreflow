# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Minimal, deterministic training loop: AdamW, warmup + cosine schedule, grad clipping, EMA."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor, nn

from .losses import Weighting, dsm_loss
from .nets import ScoreModel

__all__ = ["EMA", "TrainConfig", "TrainResult", "seed_everything", "train"]


def seed_everything(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


class EMA:
    """Exponential moving average of parameters, ``theta_ema <- d theta_ema + (1-d) theta``.

    The effective decay is warmed up as ``min(decay, (1+n)/(10+n))`` so early averages are
    not dominated by the random initialisation.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for p_ema, p in zip(self.shadow.parameters(), model.parameters(), strict=True):
            p_ema.lerp_(p.detach(), 1 - d)
        for b_ema, b in zip(self.shadow.buffers(), model.buffers(), strict=True):
            b_ema.copy_(b)


@dataclass
class TrainConfig:
    steps: int = 20_000
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 0.0
    warmup: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    weighting: Weighting = "sigma2"
    importance_sampling: bool = False
    eps: float = 1e-5
    seed: int = 0
    log_every: int = 500
    eval_every: int = 0  # > 0 enables periodic validation of the EMA model and early stopping

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class TrainResult:
    ema_model: ScoreModel
    losses: list[float] = field(default_factory=list)
    seconds: float = 0.0
    eval_history: list[tuple[int, float]] = field(default_factory=list)  # (step, validation score)
    best_step: int | None = None


def _lr_lambda(cfg: TrainConfig) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


def train(
    model: ScoreModel,
    sample_batch: Callable[[int, torch.Generator], Tensor],
    cfg: TrainConfig,
    *,
    device: torch.device | str = "cpu",
    log: Callable[[str], None] | None = print,
    evaluate: Callable[[ScoreModel], float] | None = None,
) -> TrainResult:
    """Fit ``model`` by DSM on mini-batches drawn from ``sample_batch(n, generator)``.

    If ``evaluate`` is given and ``cfg.eval_every > 0``, the EMA model is scored every
    ``eval_every`` steps (lower is better, e.g. validation bits/dim) and the best
    checkpoint is returned: early stopping by model selection on held-out data.
    """
    gen = seed_everything(cfg.seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    ema = EMA(model, cfg.ema_decay)
    losses: list[float] = []
    running = 0.0
    history: list[tuple[int, float]] = []
    best: tuple[float, int, dict[str, Tensor]] | None = None
    t0 = time.perf_counter()
    for step in range(cfg.steps):
        x0 = sample_batch(cfg.batch_size, gen).to(device)
        loss = dsm_loss(
            model, x0, weighting=cfg.weighting, eps=cfg.eps, importance_sampling=cfg.importance_sampling, generator=gen
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        ema.update(model)
        running += loss.item()
        if (step + 1) % cfg.log_every == 0:
            losses.append(running / cfg.log_every)
            running = 0.0
            if log is not None:
                log(f"step {step + 1:>6d}/{cfg.steps}  loss {losses[-1]:.4f}  lr {sched.get_last_lr()[0]:.2e}")
        if evaluate is not None and cfg.eval_every > 0 and (step + 1) % cfg.eval_every == 0:
            assert isinstance(ema.shadow, ScoreModel)
            score = float(evaluate(ema.shadow))
            history.append((step + 1, score))
            if best is None or score < best[0]:
                state = {k: v.detach().clone() for k, v in ema.shadow.state_dict().items()}
                best = (score, step + 1, state)
            if log is not None:
                log(f"step {step + 1:>6d}  validation {score:.4f}  (best {best[0]:.4f} @ {best[1]})")
    model.eval()
    shadow = ema.shadow
    assert isinstance(shadow, ScoreModel)
    if best is not None:
        shadow.load_state_dict(best[2])
    return TrainResult(shadow, losses, time.perf_counter() - t0, history, None if best is None else best[1])
