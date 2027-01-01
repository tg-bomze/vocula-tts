"""Base model on another speaker list: fine-tuning a multi-speaker base on a new voice."""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Sequence
from dataclasses import fields, replace
from typing import Any

import torch
from torch import Tensor

from ..config import INFERENCE_FIELDS, Config, ModelConfig, same_weights
from ..types import Stats

SPEAKER_TABLES: tuple[str, ...] = ("embedding.speaker.weight", "controls.speaker.weight")
NEAREST_K = 8


def same_architecture(saved: ModelConfig, target: ModelConfig) -> bool:
    """The models match in everything except the speaker list and inference-only fields."""
    return same_weights(replace(saved, speakers=target.speakers), target)


def inherit_inference(cfg: Config, saved: Config) -> Config:
    """``cfg`` with the inference settings of base model ``saved`` (``INFERENCE_FIELDS``) where
    ``cfg`` keeps the default: a fine-tune sounds like its base model (``pitch_smoothing``)
    unless its own config says otherwise."""
    defaults = {item.name: item.default for item in fields(ModelConfig)}
    taken = {
        name: getattr(saved.model, name)
        for name in INFERENCE_FIELDS
        if getattr(cfg.model, name) == defaults[name]
        and getattr(saved.model, name) != defaults[name]
    }
    return cfg.replace(model=taken) if taken else cfg


def is_voice_param(name: str) -> bool:
    return name in SPEAKER_TABLES


def merge_stats(base: Stats, data: Stats, speakers: Sequence[str]) -> Stats:
    """``Stats`` for ``speakers``: global fields from the base model, per-speaker ones from the
    base model or the data."""
    rows: list[tuple[float, tuple[float, ...], tuple[float, ...]]] = []
    ranges: dict[str, tuple[float, float]] = {}
    for name in speakers:
        source = base if name in base.speakers else data
        if name not in source.speakers:
            raise ValueError(f"speaker {name!r} is neither in the base nor in the data stats.json")
        k = source.speakers.index(name)
        rows.append((source.f0_ref_hz[k], source.control_mean[k], source.control_std[k]))
        if name in source.f0_range_st:
            ranges[name] = source.f0_range_st[name]
    return replace(
        base,
        speakers=tuple(speakers),
        f0_ref_hz=tuple(row[0] for row in rows),
        control_mean=tuple(row[1] for row in rows),
        control_std=tuple(row[2] for row in rows),
        f0_range_st=ranges,
    )


def donors(base: Stats, f0_hz: float, init: str) -> list[str]:
    """Base voices whose rows are averaged for a new speaker with median F0 ``f0_hz``."""
    if init == "mean":
        return list(base.speakers)
    if init in ("nearest", "closest"):
        distance = {
            name: abs(12.0 * math.log2(max(f0_hz, 1.0) / max(ref, 1.0)))
            for name, ref in zip(base.speakers, base.f0_ref_hz, strict=True)
        }
        count = NEAREST_K if init == "nearest" else 1
        return sorted(base.speakers, key=lambda name: (distance[name], name))[:count]
    if init not in base.speakers:
        raise ValueError(
            f"train.voice_init: voice {init!r} is not in the base ({len(base.speakers)})"
        )
    return [init]


def transfer_state(
    state: dict[str, Tensor], base: Stats, target: Stats, init: str
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Base model weights with the voice tables rebuilt for ``target.speakers``.

    Returns a new state dict and a report: ``kept`` — speakers from the base model, ``new`` —
    new speaker → its donors.
    """
    out = dict(state)
    plan: dict[str, list[str]] = {}
    kept: list[str] = []
    for k, name in enumerate(target.speakers):
        if name in base.speakers:
            kept.append(name)
        else:
            plan[name] = donors(base, target.f0_ref_hz[k], init)
    for key in SPEAKER_TABLES:
        table = state[key]
        if table.shape[0] != len(base.speakers):
            raise ValueError(f"{key}: {table.shape[0]} rows but {len(base.speakers)} base voices")
        rows = []
        for name in target.speakers:
            if name in base.speakers:
                rows.append(table[base.speakers.index(name)])
            else:
                picked = [base.speakers.index(donor) for donor in plan[name]]
                rows.append(table[picked].mean(dim=0))
        out[key] = torch.stack(rows).clone()
    return out, {"init": init, "kept": kept, "new": plan}


def select_trainable(names: Sequence[str], patterns: Sequence[str]) -> list[str]:
    """Parameter names matching fnmatch patterns; a pattern with no match raises ``ValueError``."""
    chosen: set[str] = set()
    for pattern in patterns:
        matched = [name for name in names if fnmatch.fnmatchcase(name, pattern)]
        if not matched:
            raise ValueError(f"train.trainable: no model parameters match the pattern {pattern!r}")
        chosen.update(matched)
    return sorted(chosen)
