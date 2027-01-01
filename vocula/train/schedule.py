"""Training schedules, EMA and seeds."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..config import TrainConfig

# EMA warmup: while there are few updates the averaging window is short; otherwise for the
# first thousands of steps the average would consist almost entirely of the random init.
EMA_WARMUP = 10.0


def decay_start(steps: int, decay_frac: float) -> int:
    """First cooldown step for budget ``steps`` (also the trunk checkpoint step for a branch)."""
    return steps - int(round(steps * decay_frac))


def trunk_steps(budgets: Sequence[int], cfg: TrainConfig) -> tuple[int, ...]:
    """Steps of the long run whose checkpoints are needed by branches with ``budgets``.

    They are added to the trunk's ``train.keep_steps`` (``vocula-train --branch-budgets 25000
    60000``): for 25k and 60k with ``decay_frac=0.15`` these are 21250 and 51000. Budgets not
    shorter than the trunk itself are skipped.
    """
    points = {decay_start(int(b), cfg.decay_frac) for b in budgets if 0 < int(b) < cfg.steps}
    return tuple(sorted(points))


def wsd_factor(step: int, cfg: TrainConfig, *, warmup: int | None = None) -> float:
    """LR multiplier: linear warmup → 1 → linear decay to ``lr_final_ratio``.

    The decay runs over steps ``[decay_start, steps)`` and equals ``lr_final_ratio`` on the last
    step.
    """
    ramp = cfg.warmup if warmup is None else warmup
    factor = min(1.0, (step + 1) / max(ramp, 1))
    start = decay_start(cfg.steps, cfg.decay_frac)
    if step >= start and cfg.steps > start:
        done = min(1.0, (step - start + 1) / (cfg.steps - start))
        factor *= 1.0 - (1.0 - cfg.lr_final_ratio) * done
    return factor


def wsd_lr(step: int, cfg: TrainConfig) -> float:
    """Generator LR at step ``step``."""
    return cfg.lr * wsd_factor(step, cfg)


def tf_probability(step: int, cfg: TrainConfig) -> float:
    """Share of phrases with true prosody: 1.0 for ``tf_hold`` steps, then to ``tf_final`` over
    ``tf_ramp``."""
    if step < cfg.tf_hold:
        return 1.0
    done = min(1.0, (step - cfg.tf_hold) / max(cfg.tf_ramp, 1))
    return 1.0 - (1.0 - cfg.tf_final) * done


def mel_weight(step: int, cfg: TrainConfig) -> float:
    """Mel loss weight: ``weights["mel"]`` until ``gan_start``, then linearly to ``mel_final``
    over ``mel_decay_steps``: with GAN the spectral loss is no longer the main one."""
    start = cfg.weights["mel"]
    if step < cfg.gan_start:
        return start
    done = min(1.0, (step - cfg.gan_start) / max(cfg.mel_decay_steps, 1))
    return start + (cfg.mel_final - start) * done


def gan_ramp(step: int, cfg: TrainConfig) -> float:
    """Smooth GAN ramp-in: 0 until ``gan_start``, then up to 1 over ``gan_ramp`` steps."""
    if step < cfg.gan_start:
        return 0.0
    return min(1.0, (step - cfg.gan_start + 1) / max(cfg.gan_ramp, 1))


def critic_start(cfg: TrainConfig) -> int:
    """Step at which critics turn on; the same number as ``Critics.start_step``."""
    return int(cfg.critic_start_frac * cfg.steps)


def critics_active(step: int, cfg: TrainConfig) -> bool:
    return bool(cfg.critics) and step >= critic_start(cfg)


class EMA:
    """Moving average of weights: ``s ← d·s + (1 − d)·w``, ``d = min(decay, (1+n)/(10+n))``.

    Only trainable parameters are averaged; buffers (e.g. ``dur_scale``) are copied.
    ``swap`` temporarily puts the average into the model, so evaluation and export run the same
    code as for raw weights.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.updates = 0
        self._averaged = {name for name, _ in model.named_parameters()}
        self.shadow: dict[str, Tensor] = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }

    def rate(self) -> float:
        """Current coefficient ``d`` (after ``updates`` updates)."""
        return min(self.decay, (1.0 + self.updates) / (EMA_WARMUP + self.updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """One averaging step. Parameters are updated with a single ``_foreach_lerp_`` (on CUDA
        a few kernels instead of a hundred small ones); the numbers match per-tensor ``lerp_``."""
        self.updates += 1
        rate = self.rate()
        shadows: list[Tensor] = []
        values: list[Tensor] = []
        for key, value in model.state_dict().items():
            shadow = self.shadow[key]
            if key in self._averaged:
                shadows.append(shadow)
                values.append(value.detach().to(shadow.dtype))
            else:
                shadow.copy_(value)
        if shadows:
            torch._foreach_lerp_(shadows, values, 1.0 - rate)

    @contextmanager
    def swap(self, model: nn.Module) -> Iterator[nn.Module]:
        """Temporarily load the average into ``model``; restore the previous weights on exit."""
        backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(backup)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "updates": self.updates, "shadow": dict(self.shadow)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("the EMA state was taken from another model")
        self.updates = int(state["updates"])
        for key, value in state["shadow"].items():
            self.shadow[key].copy_(value)


def seed_everything(seed: int) -> None:
    """Seed all global generators (dropout and init use the global torch generator)."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def step_generator(seed: int, step: int, stream: int = 0) -> torch.Generator:
    """CPU generator for the randomness of a single step.

    Derived from ``(seed, step, stream)`` with no state between steps: after a resume a step
    gets the same numbers as in an uninterrupted run, and the generator need not be saved.
    """
    mixed = np.random.SeedSequence([seed, step, stream]).generate_state(1, dtype=np.uint64)[0]
    return torch.Generator().manual_seed(int(mixed >> np.uint64(1)))
