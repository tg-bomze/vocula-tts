"""Question intonation at synthesis (``cfg.model.question_rise`` and the fields after it)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from ..symbols import CHAR_TO_ID, PUNCT_TO_CLASS, SENT_TYPES, SYMBOL_TO_ID
from ..types import Y_DIM, Y_F0_A, Y_F0_C
from .planner import Planner

WEIGHTS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0)
_YES_NO = SENT_TYPES.index("yn_question")
_STATEMENT = SENT_TYPES.index("statement")
_F0 = slice(Y_F0_A, Y_F0_C + 1)
FOCUS_MARGIN = 3.0  # semitones between the focus and the highest of the other units
# F0 points of the stressed unit asked about and of the two units after it, semitones from the
# peak: medians over recorded Russian yes/no questions. When the word goes on after the stress,
# the peak falls on its next syllable, otherwise on the end of the stressed vowel.
RISE_INSIDE = ((-5.5, -3.0, -1.5), (0.0, -0.5, -1.0), (-5.0, -6.0, -7.0))
RISE_FINAL = ((-4.5, -2.0, 0.0), (-5.0, -6.0, -8.0), (-9.0, -9.0, -9.5))
# The same for the question word («Когда начало?»), medians over recorded Russian questions: the
# tone is high through the whole stressed vowel.
WORD_INSIDE = ((-3.2, -0.5, 0.0), (-0.2, -0.1, -0.4), (-3.3, -4.8, -4.8))
WORD_FINAL = ((-1.3, -0.3, 0.0), (-3.9, -4.1, -5.3), (-6.1, -6.3, -7.1))
RISE_BLEND = 3.0  # a peak this many semitones below the target or lower is reshaped fully


@lru_cache(maxsize=16)
def _on_device(values: Any, device: torch.device) -> Tensor:
    with torch.inference_mode(False):
        return torch.tensor(values, device=device)


@torch.compiler.assume_constant_result
def _constant(values: Any, device: torch.device) -> Tensor:
    """Nested tuples of numbers as a tensor, made once per device.

    A CUDA graph cannot record a copy from the CPU: the table must already be on the device when
    the capture starts. ``torch.compile`` would otherwise put its creation into the kernel code.
    """
    return _on_device(values, device)


def as_statement(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    """The batch with "?" read as "." in yes/no questions; other rows are unchanged."""
    rows = batch["sent_type"] == _YES_NO
    out = dict(batch)

    def swap(key: str, old: int, new: int) -> None:
        value = batch[key]
        hit = (value == old) & rows.reshape(-1, *[1] * (value.ndim - 1))
        out[key] = torch.where(hit, torch.full_like(value, new), value)

    for key in ("ids", "var_ids"):
        swap(key, SYMBOL_TO_ID["?"], SYMBOL_TO_ID["."])
    for key in ("punct_prev", "punct_next"):
        swap(key, PUNCT_TO_CLASS["?"], PUNCT_TO_CLASS["."])
    swap("chars", CHAR_TO_ID["?"], CHAR_TO_ID["."])
    swap("sent_type", _YES_NO, _STATEMENT)
    return out


def needs_rise(batch: dict[str, Tensor]) -> Tensor:
    """Phrases ``bool [B]`` that ``raise_question`` may change: yes/no questions without a focus
    word."""
    return (batch["sent_type"] == _YES_NO) & (batch["focus"] < 0)


def final_rise(y: Tensor, stress_exp: Tensor, batch: dict[str, Tensor], scale: float) -> Tensor:
    """Tone of the last stressed unit over the phrase before it, semitones ``[B]``.

    The highest F0 point of that unit minus the mean of the earlier units' middle points and its
    own first point (so a phrase of one stressed syllable has a level too). Rows without a
    stressed unit use the last unit.
    """
    n_units = batch["n_units"]
    index = torch.arange(y.shape[1], device=y.device)
    valid = index[None] < n_units[:, None]
    stressed = stress_exp.gather(1, batch["unit_nucleus"].clamp(min=0)) > 0.5
    stressed = stressed & valid & (batch["unit_nucleus"] >= 0)
    position = torch.where(stressed, index[None], torch.full_like(n_units, -1)[:, None])
    last = position.amax(dim=1)
    last = torch.where(last < 0, (n_units - 1).clamp(min=0), last)
    points = y[..., _F0].float() * scale
    focus = points.gather(1, last[:, None, None].expand(-1, 1, points.shape[-1]))[:, 0]
    before = (index[None] < last[:, None]).to(points.dtype)
    level = ((points[..., 1] * before).sum(dim=1) + focus[:, 0]) / (before.sum(dim=1) + 1.0)
    return focus.amax(dim=1) - level


def guided_plans(
    planner: Planner,
    plain: Tensor,
    g: Tensor,
    g0: Tensor,
    n_units: Tensor,
    noise: Tensor,
    steps: int | None = None,
) -> list[Tensor]:
    """Planner samples ``[B,U,Y_DIM]`` at every weight of ``WEIGHTS``, from the same noise.

    ``plain`` is the ordinary sample (weight 1), ``g0`` the condition of the statement, ``noise``
    already has the temperature. The other weights go through the planner as one batch.
    """
    extra = len(WEIGHTS) - 1
    rows = tuple(
        tuple(value if Y_F0_A <= dim <= Y_F0_C else 1.0 for dim in range(Y_DIM))
        for value in WEIGHTS[1:]
    )
    weight = _constant(rows, g.device)[:, None].expand(-1, g.shape[0], -1)
    raised = planner.sample(
        g.repeat(extra, 1, 1),
        n_units.repeat(extra),
        temperature=1.0,
        steps=steps,
        noise=noise.repeat(extra, 1, 1),
        guide=(g0.repeat(extra, 1, 1), weight.reshape(-1, 1, Y_DIM)),
    )
    return [plain, *raised.chunk(extra)]


def raise_question(
    plans: Sequence[Tensor],
    stress_exp: Tensor,
    batch: dict[str, Tensor],
    scale: float,
    target: float,
) -> Tensor:
    """Unit vectors ``[B,U,Y_DIM]`` with the final rise of yes/no questions brought to ``target``.

    ``plans`` are the samples at growing guidance (``guided_plans``). A phrase that misses the
    target even at the largest weight takes the plan with the highest rise. Rows with a focus
    word are left to ``raise_focus``.
    """
    y, rise = plans[0], final_rise(plans[0], stress_exp, batch, scale)
    done = (rise >= target) | ~needs_rise(batch)
    for plan in plans[1:]:
        new = final_rise(plan, stress_exp, batch, scale)
        share = ((target - rise) / (new - rise).clamp(min=1e-3)).clamp(0.0, 1.0)
        better = ~done & (new > rise)
        mixed = torch.lerp(y, plan, share[:, None, None])
        y = torch.where(better[:, None, None], mixed, y)
        rise = torch.where(better, torch.minimum(new, torch.full_like(new, target)), rise)
        done = done | (rise >= target)
    return y


def raise_word(
    y: Tensor, stress_exp: Tensor, batch: dict[str, Tensor], scale: float, target: float
) -> Tensor:
    """Unit vectors ``[B,U,Y_DIM]`` with the tone peak on the question word (``batch["focus"]`` of
    ``-2 - i``, ``frontend.focus.question_mark``) of phrases that stay below ``target`` semitones
    above the voice median everywhere. Other rows are unchanged."""
    index = torch.arange(y.shape[1], device=y.device)
    tone = y[..., _F0].float().amax(dim=-1) * scale
    top = torch.where(index[None] < batch["n_units"][:, None], tone, -1e4).amax(dim=1)
    word = torch.where(top < target, -2 - batch["focus"], -1)
    shapes = (WORD_INSIDE, WORD_FINAL)
    return raise_focus(y, stress_exp, {**batch, "focus": word}, scale, target, shapes)


def raise_focus(
    y: Tensor,
    stress_exp: Tensor,
    batch: dict[str, Tensor],
    scale: float,
    target: float,
    rise: tuple[Any, Any] = (RISE_INSIDE, RISE_FINAL),
) -> Tensor:
    """Unit vectors ``[B,U,Y_DIM]`` with the tone peak on the word ``batch["focus"]``.

    The peak is looked for in the stressed unit of that word and the next unit of the same word.
    If it is lower than ``target`` semitones above the voice median, the two units take the shape
    of a spoken question (``rise``: inside the word, at its end) with its peak at ``target``: the
    tone climbs through the stressed vowel instead of jumping up at its start. The closer the peak
    already is, the more of the planner's own shape stays (``RISE_BLEND``); a peak at the target
    keeps it whole. Units closer than ``FOCUS_MARGIN`` to the peak move down elsewhere; the
    unit before the shape ends no higher than it starts, the first units after it do not fall
    below it. Rows with ``focus < 0`` are unchanged.
    """
    focus = batch["focus"][:, None]
    index = torch.arange(y.shape[1], device=y.device)
    valid = index[None] < batch["n_units"][:, None]
    inside = valid & (batch["unit_word"] == focus)
    stress = stress_exp.gather(1, batch["unit_nucleus"].clamp(min=0)).float()
    unit = torch.where(inside, stress, torch.full_like(stress, -1e4)).argmax(dim=1, keepdim=True)
    step = index[None] - unit
    core = inside & (step >= 0) & (step <= 1)  # the units that carry the rise
    longer = (inside & (step == 1)).any(dim=1)[:, None, None]
    shapes = _constant(rise, y.device)
    near = step.clamp(0, len(RISE_INSIDE) - 1)
    shape = target + torch.where(longer, shapes[0][near], shapes[1][near])

    def highest(points: Tensor) -> Tensor:
        low = torch.full_like(points[..., 0], -1e4)
        return torch.where(core, points.amax(dim=-1), low).amax(dim=1)[:, None]

    own = y[..., _F0].float() * scale
    peak = highest(own)
    share = ((target - peak) / RISE_BLEND).clamp(0.0, 1.0)[..., None]
    risen = torch.lerp(own, shape, share)
    risen = risen + (target - highest(risen)).clamp(min=0.0)[..., None]
    top = peak.clamp(min=target)
    rest = own + (top - FOCUS_MARGIN - own.amax(dim=-1)).clamp(max=0.0)[..., None]
    start = (target + shapes[:, 0, 0].amax() - rest.amax(dim=-1)).clamp(max=0.0)[..., None]
    rest = torch.where((step == -1)[..., None], rest + share * start, rest)
    after = (step > 0) & (step < len(RISE_INSIDE))
    rest = torch.where(after[..., None], torch.lerp(rest, torch.maximum(rest, shape), share), rest)
    out = torch.where(core[..., None], risen, rest)
    out = torch.where((valid & (focus >= 0))[..., None], out / scale, y[..., _F0].float())
    return torch.cat([y[..., :Y_F0_A], out.to(y.dtype), y[..., Y_F0_C + 1 :]], dim=-1)
