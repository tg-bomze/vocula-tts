"""Audio of fixed validation phrases during training: phrase choice, WAV, TensorBoard."""

from __future__ import annotations

import math
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from torch import Tensor

GROUPS: tuple[str, ...] = ("statement", "question", "exclamation")
_TRAILING = " »\"')]…"


def sentence_group(text: str) -> str:
    """Sentence type by the final punctuation: ``question`` / ``exclamation`` / ``statement``."""
    tail = text.rstrip(_TRAILING)
    if tail.endswith("?"):
        return "question"
    if tail.endswith("!"):
        return "exclamation"
    return "statement"


def sample_groups(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Group of every dataset row (by its ``text`` field)."""
    return [sentence_group(str(row.get("text") or "")) for row in rows]


def _middle_out(order: Sequence[int]) -> list[int]:
    """Items of a length-sorted list from the median outwards (median first)."""
    centre = (len(order) - 1) // 2
    ranked = sorted(range(len(order)), key=lambda k: (abs(k - centre), k))
    return [order[k] for k in ranked]


def sample_indices(
    lengths: Sequence[int],
    count: int,
    groups: Sequence[str] | None = None,
) -> list[int]:
    """Up to ``count`` phrase indices (deterministic).

    With ``groups``: round-robin over groups in ``GROUPS`` order (unknown ones last), within a
    group from the median-length phrase outwards, so every sentence type is heard. Without
    groups: evenly over the middle 80% of lengths (very short and very long phrases are skipped).
    """
    if count <= 0 or not lengths:
        return []
    candidates = range(len(lengths))
    if groups is not None:
        by_group: dict[str, list[int]] = {}
        for index in candidates:
            by_group.setdefault(groups[index], []).append(index)
        labels = sorted(by_group, key=lambda g: (GROUPS.index(g) if g in GROUPS else 99, g))
        queues = {
            label: _middle_out(sorted(by_group[label], key=lambda i: (lengths[i], i)))
            for label in labels
        }
        picks: list[int] = []
        while len(picks) < count and any(queues.values()):
            for label in labels:
                if queues[label] and len(picks) < count:
                    picks.append(queues[label].pop(0))
        return picks
    order = sorted(candidates, key=lambda i: (lengths[i], i))
    lo, hi = int(len(order) * 0.1), max(int(math.ceil(len(order) * 0.9)), 1)
    middle = order[lo:hi] or order
    if len(middle) <= count:
        return list(middle)
    step = (len(middle) - 1) / max(count - 1, 1)
    return sorted({middle[round(k * step)] for k in range(count)}, key=order.index)


def mel_image(log_mel: Tensor) -> Tensor:
    """``[frames, mels]`` log-mel → ``[1, mels, frames]`` in 0..1, low bands at the bottom."""
    value = log_mel.detach().float().cpu().T
    lo, hi = float(value.min()), float(value.max())
    scaled = (value - lo) / max(hi - lo, 1e-6)
    return scaled.flip(0)[None]


def write_wav(path: str | Path, audio: Tensor | np.ndarray, sample_rate: int) -> Path:
    """Mono 16-bit WAV (stdlib only); loud samples are clipped to [−1, 1]."""
    if isinstance(audio, Tensor):
        audio = audio.detach().float().cpu().numpy()
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).round()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.astype("<i2").tobytes())
    return target


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Inverse of ``write_wav``: ``(float32 [N], sample rate)``."""
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    return data.astype(np.float32) / 32767.0, rate
