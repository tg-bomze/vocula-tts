"""Prosody units: layout, targets from audio, utterance controls and the inverse path."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .symbols import (
    BOS_ID,
    EOS_ID,
    PAUSABLE_IDS,
    SP_ID,
    SPEECH_IDS,
    SYMBOL_TO_ID,
    VOCAB_SIZE,
    VOWEL_IDS,
)
from .types import (
    ANCHOR_POS,
    N_CONTROLS,
    Y_DIM,
    Y_ENERGY,
    Y_F0_A,
    Y_F0_C,
    Y_LOGDUR,
    Y_PAUSE_AFTER,
    Y_PAUSE_BEFORE,
    FloatArray,
    IntArray,
    Stats,
    UnitLayout,
    Utterance,
)

UNIT_KINDS: tuple[str, ...] = ("syllable", "phoneme")
# Fraction of reliably voiced nucleus frames below which F0 points are excluded from the loss.
MIN_VOICED_FRACTION = 0.4
# Window for the utterance-final F0 slope, seconds of voiced speech.
FINAL_SLOPE_SEC = 0.4
# Cap on log(frames) of a unit and a pause (~11.7 s): planner garbage must not eat the memory.
MAX_LOG_FRAMES = 7.0
# Speaker F0 quantiles for the soft limit (Stats.f0_range_st) and the minimum points for them.
F0_RANGE_PERCENTILES: tuple[float, float] = (1.0, 99.0)
MIN_RANGE_POINTS = 50
# Soft F0 limit: identity inside [p1 − margin + knee, p99 + margin − knee],
# beyond that tanh compression with unit slope at the knee — the contour bends smoothly toward
# the limit and never crosses it. A 3 st knee is about 0.2 in natural log-F0 (~3.5 st).
F0_SOFT_MARGIN_ST = 2.0
F0_SOFT_KNEE_ST = 3.0
# Without quantiles (old stats.json) the limits are ±2.33σ of F0 points: p1/p99 of a normal law.
F0_FALLBACK_SIGMAS = 2.33
# Per-word prosody: duration factor, semitones, log-RMS shift.
PROSODY_DURATION_RANGE: tuple[float, float] = (0.25, 4.0)
PROSODY_SEMITONE_LIMIT = 12.0
PROSODY_ENERGY_LIMIT = 3.0
PROSODY_DIM = 3
# Minimum pauses, frames (93.75 Hz: 5 ≈ 53 ms, 8 ≈ 85 ms). The floor is applied only
# to a carrier the planner already gave a pause longer than PAUSE_PREDICTED_FRAMES.
CLAUSE_PAUSES: tuple[str, ...] = (",", ";", ":", "—")
SENTENCE_PAUSES: tuple[str, ...] = (".", "?", "!")
CLAUSE_PAUSE_FRAMES = 5
SENTENCE_PAUSE_FRAMES = 8
PAUSE_PREDICTED_FRAMES = 0.5

_SPEECH = np.array(sorted(SPEECH_IDS), dtype=np.int64)
_VOWELS = np.array(sorted(VOWEL_IDS), dtype=np.int64)
_PUNCT = np.array(sorted(PAUSABLE_IDS - {BOS_ID, EOS_ID, SP_ID}), dtype=np.int64)


def _lookup(members: np.ndarray) -> np.ndarray:
    """Membership table ``[VOCAB_SIZE]`` instead of ``np.isin`` (same answer, no sorting)."""
    table = np.zeros(max(VOCAB_SIZE, int(members.max()) + 1), dtype=bool)
    table[members] = True
    return table


_IS_SPEECH, _IS_VOWEL, _IS_PUNCT = _lookup(_SPEECH), _lookup(_VOWELS), _lookup(_PUNCT)


def _member(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """``np.isin(ids, members)`` via the ``_lookup(members)`` table; ids outside are non-members."""
    inside = (ids >= 0) & (ids < table.shape[0])
    return np.take(table, ids, mode="clip") & inside


# Light F0 smoothing before reading the points: a 5-frame triangle (~50 ms).
_F0_SMOOTH = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
_MIN_F0_FRAMES = 5  # fewer — nothing to compute utterance F0 statistics from
_MIN_KNOT_GAP = 1e-4  # min knot step (frames): a zero-length nucleus does not divide by 0
_IQR_TO_STD = 1.349  # IQR of a normal distribution = 1.349·σ


# ============================================================================================
# numpy: layout
# ============================================================================================


def build_layout(utt: Utterance, kind: str) -> UnitLayout:
    """Layout of units over tokens.

    ``"syllable"``: a unit is a run of voiced tokens of one syllable (a token without a syllable,
    e.g. a filler, is a separate unit). ``"phoneme"``: each voiced token is a unit.
    A gap is a maximal run of non-voiced tokens; its frames are carried by one token: the run's
    first punctuation mark or, if there are no marks, the run's first token. The gap before the
    first unit belongs to unit 0 with ``gap_side = 1``, the others to the preceding unit.
    An utterance without voiced tokens has no units and ``gap_unit = -1`` everywhere.
    """
    if kind not in UNIT_KINDS:
        raise ValueError(f"unit kind: {kind!r}")
    ids = np.asarray(utt.ids, dtype=np.int64)
    n_tok = ids.shape[0]
    pos = np.arange(n_tok)
    speech = _member(ids, _IS_SPEECH)
    prev_speech = np.concatenate([[False], speech[:-1]])
    if kind == "phoneme":
        start = speech.copy()
    else:
        syll = np.asarray(utt.syll, dtype=np.int64)
        prev_syll = np.concatenate([[-1], syll[:-1]])
        start = speech & (~prev_speech | (syll != prev_syll) | (syll < 0))
    before = np.cumsum(start)  # how many units have started up to token t inclusive
    n_units = int(start.sum())
    tok_unit = np.where(speech, before - 1, -1).astype(np.int64)

    # Nucleus: the token marked by the frontend; otherwise a vowel; otherwise the unit's middle
    # (a syllable fragment without a nucleus, or a filler).
    first = np.flatnonzero(start)
    last = np.zeros(n_units, dtype=np.int64)
    np.maximum.at(last, tok_unit[speech], pos[speech])
    score = 2 * (np.asarray(utt.nucleus) > 0) + _member(ids, _IS_VOWEL)
    # A unit's tokens are contiguous, so argmax over [first, last] is the largest key
    # "score, then leftmost" over the unit's tokens (like np.argmax: first on ties).
    key = score.astype(np.int64) * (n_tok + 1) + (n_tok - pos)
    best = np.zeros(n_units, dtype=np.int64)
    np.maximum.at(best, tok_unit[speech], key[speech])
    middle = first + (last - first + 1) // 2
    unit_nucleus = np.where(best // (n_tok + 1) > 0, n_tok - best % (n_tok + 1), middle)
    unit_nucleus = unit_nucleus.astype(np.int64, copy=False)
    unit_word = np.asarray(utt.word, dtype=np.int64)[unit_nucleus]

    gap = ~speech
    gap_unit = np.where(gap, before - 1, -1).astype(np.int64)
    gap_side = np.zeros(n_tok, dtype=np.int64)
    if n_units:
        leading = gap & (before == 0)
        gap_unit[leading] = 0
        gap_side[leading] = 1

    run_start = gap & ~np.concatenate([[False], gap[:-1]])
    run = np.cumsum(run_start) - 1
    n_runs = int(run_start.sum())
    first_any = np.full(n_runs, n_tok, dtype=np.int64)
    np.minimum.at(first_any, run[gap], pos[gap])
    punct = gap & _member(ids, _IS_PUNCT)
    first_punct = np.full(n_runs, n_tok, dtype=np.int64)
    np.minimum.at(first_punct, run[punct], pos[punct])
    carrier = np.zeros(n_tok, dtype=np.int64)
    carrier[np.where(first_punct < n_tok, first_punct, first_any)] = 1

    return UnitLayout(
        kind=kind,
        n_units=n_units,
        tok_unit=tok_unit,
        unit_nucleus=unit_nucleus,
        unit_word=unit_word,
        gap_unit=gap_unit,
        gap_side=gap_side,
        carrier=carrier,
    )


# ============================================================================================
# numpy: targets and controls
# ============================================================================================


class _Raw(NamedTuple):
    """Unnormalized unit features of one utterance."""

    frames: np.ndarray  # [U] frames per unit
    anchors: np.ndarray  # [U,3] F0 at the spline points, semitones
    voiced: np.ndarray  # [U] fraction of reliably voiced nucleus frames
    energy: np.ndarray  # [U] mean log-RMS
    pause_after: np.ndarray  # [U] gap frames after the unit
    pause_before: float  # gap frames before the first unit
    share: np.ndarray  # [T] token's share in its unit


def _span_mean(values: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Mean of ``values`` over frames ``[start, end)``; 0 for an empty interval."""
    n = values.shape[0]
    total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    lo = np.clip(np.rint(start).astype(np.int64), 0, n)
    hi = np.clip(np.rint(end).astype(np.int64), lo, n)
    return (total[hi] - total[lo]) / np.maximum(hi - lo, 1)


def _unit_raw(
    layout: UnitLayout, dur: ArrayLike, f0: ArrayLike, f0_trust: ArrayLike, energy: ArrayLike
) -> _Raw:
    dur_f = np.asarray(dur, dtype=np.float64)
    f0_f = np.asarray(f0, dtype=np.float64)
    trust = np.asarray(f0_trust, dtype=np.float64) > 0.5
    energy_f = np.asarray(energy, dtype=np.float64)
    n_tok, n_units = layout.tok_unit.shape[0], layout.n_units
    if dur_f.shape[0] != n_tok:
        raise ValueError(f"{dur_f.shape[0]} durations, {n_tok} tokens")
    edges = np.concatenate([[0.0], np.cumsum(dur_f)])
    speech = layout.tok_unit >= 0
    idx = np.flatnonzero(speech)
    unit = layout.tok_unit[speech]

    frames = np.bincount(unit, weights=dur_f[speech], minlength=n_units)
    count = np.bincount(unit, minlength=n_units)
    share = np.zeros(n_tok, dtype=np.float64)
    # a unit without frames (alignment defect) is split evenly so the shares still sum to 1
    share[speech] = np.where(
        frames[unit] > 0, dur_f[speech] / np.maximum(frames[unit], 1e-9), 1.0 / count[unit]
    )

    # All frames of a gap, whichever of its tokens they sit on, add up to one pause.
    after = (layout.gap_unit >= 0) & (layout.gap_side == 0)
    before = (layout.gap_unit >= 0) & (layout.gap_side == 1)
    pause_after = np.bincount(layout.gap_unit[after], weights=dur_f[after], minlength=n_units)
    pause_before = float(dur_f[before].sum())

    first = np.full(n_units, n_tok, dtype=np.int64)
    np.minimum.at(first, unit, idx)
    last = np.zeros(n_units, dtype=np.int64)
    np.maximum.at(last, unit, idx)
    unit_energy = _span_mean(energy_f, edges[first], edges[last + 1])

    a, b = edges[layout.unit_nucleus], edges[layout.unit_nucleus + 1]
    voiced = _span_mean(trust.astype(np.float64), a, b)
    if f0_f.shape[0]:
        smooth = np.convolve(np.pad(f0_f, 2, mode="edge"), _F0_SMOOTH, mode="valid")
        at = a[:, None] + (b - a)[:, None] * np.asarray(ANCHOR_POS)
        anchors = np.interp(at, np.arange(f0_f.shape[0]) + 0.5, smooth)
    else:
        anchors = np.zeros((n_units, 3))
    return _Raw(frames, anchors, voiced, unit_energy, pause_after, pause_before, share)


def unit_targets(
    layout: UnitLayout,
    dur: ArrayLike,
    f0: ArrayLike,
    f0_trust: ArrayLike,
    energy: ArrayLike,
    stats: Stats,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Planner targets: ``y [U,7]``, ``mask [U,7]``, ``share [T]``.

    ``dur [T]`` — frames per token, ``f0 [F]`` — continuous F0 in semitones from the speaker
    median, ``f0_trust [F]`` — 1 for reliably voiced frames, ``energy [F]`` — log-RMS.

    * F0 points are always read from the interpolated contour — for a voiceless nucleus too:
      teacher forcing gives the decoder a continuous contour. The mask only removes them from
      the loss.
    * Frames on non-voiced tokens that are not carriers are added to their gap's pause.
      ``token_durations`` returns them to the carrier: the frame sum is preserved, and exact
      per-token equality holds when such tokens have 0 frames.
    * ``Y_PAUSE_BEFORE`` matters only for the first unit; for the others it is 0 with mask 0.
    """
    raw = _unit_raw(layout, dur, f0, f0_trust, energy)
    norm = stats.units[layout.kind]
    y = np.zeros((layout.n_units, Y_DIM), dtype=np.float32)
    mask = np.zeros((layout.n_units, Y_DIM), dtype=np.float32)
    has_frames = raw.frames > 0

    logdur = np.log(np.maximum(raw.frames, 1.0))
    y[:, Y_LOGDUR] = (logdur - norm["logdur_mean"]) / norm["logdur_std"]
    mask[:, Y_LOGDUR] = has_frames
    y[:, Y_F0_A : Y_F0_C + 1] = raw.anchors / stats.f0_scale_st
    mask[:, Y_F0_A : Y_F0_C + 1] = (raw.voiced >= MIN_VOICED_FRACTION)[:, None]
    y[:, Y_ENERGY] = np.where(has_frames, (raw.energy - stats.energy_mean) / stats.energy_std, 0.0)
    mask[:, Y_ENERGY] = has_frames
    y[:, Y_PAUSE_AFTER] = np.log1p(raw.pause_after) / norm["pause_scale"]
    mask[:, Y_PAUSE_AFTER] = 1.0
    if layout.n_units:
        y[0, Y_PAUSE_BEFORE] = np.log1p(raw.pause_before) / norm["pause_scale"]
        mask[0, Y_PAUSE_BEFORE] = 1.0
    return y, mask, raw.share.astype(np.float32)


def _theil_sen(x: np.ndarray, y: np.ndarray) -> float:
    """Line slope as the median of slopes over all point pairs: robust to octave outliers."""
    i, j = np.triu_indices(x.shape[0], k=1)
    dx = x[j] - x[i]
    ok = dx > 0
    return float(np.median((y[j] - y[i])[ok] / dx[ok])) if ok.any() else 0.0


def phrase_controls(
    layout: UnitLayout,
    utt: Utterance,
    dur: ArrayLike,
    f0: ArrayLike,
    f0_trust: ArrayLike,
    energy: ArrayLike,
    frame_rate: float,
) -> FloatArray:
    """Utterance controls from audio, in ``CONTROL_NAMES`` order, without z-normalization.

    Tempo is in syllables per second of voiced time for any unit kind (syllables come from
    ``utt.syll``). F0 statistics use only reliably voiced frames; if there are fewer than five,
    all three are 0. Pause fraction — pauses between units over the utterance length without
    edge silence.
    """
    dur_f = np.asarray(dur, dtype=np.float64)
    f0_f = np.asarray(f0, dtype=np.float64)
    energy_f = np.asarray(energy, dtype=np.float64)
    speech = layout.tok_unit >= 0
    out = np.zeros(N_CONTROLS, dtype=np.float32)

    speech_frames = float(dur_f[speech].sum())
    syll = np.asarray(utt.syll)
    n_syll = np.unique(syll[speech & (syll >= 0)]).size
    if speech_frames > 0:
        out[0] = n_syll * frame_rate / speech_frames

    trusted = np.flatnonzero(np.asarray(f0_trust, dtype=np.float64) > 0.5)
    if trusted.size >= _MIN_F0_FRAMES:
        q25, q50, q75 = np.percentile(f0_f[trusted], [25.0, 50.0, 75.0])
        out[1], out[2] = q50, q75 - q25
        window = max(int(round(FINAL_SLOPE_SEC * frame_rate)), _MIN_F0_FRAMES)
        tail = trusted[-window:]
        # voiced frames after a long pause are not part of the final pitch movement
        tail = tail[tail > tail[-1] - 2 * window]
        if tail.size >= _MIN_F0_FRAMES:
            out[3] = _theil_sen(tail / frame_rate, f0_f[tail])

    spoken = np.flatnonzero(speech)
    if spoken.size:
        inner = slice(spoken[0], spoken[-1] + 1)
        total = float(dur_f[inner].sum())
        if total > 0:
            out[4] = float(dur_f[inner][~speech[inner]].sum()) / total

    frame_speech = np.repeat(speech, np.rint(dur_f).astype(np.int64))[: energy_f.shape[0]]
    if frame_speech.any():
        out[5] = energy_f[: frame_speech.shape[0]][frame_speech].mean()
    return out


# ============================================================================================
# numpy: normalization statistics
# ============================================================================================


class StatsItem(NamedTuple):
    """One utterance for ``compute_stats``. A plain tuple in the same order also works."""

    layout_syllable: UnitLayout
    layout_phoneme: UnitLayout
    dur: ArrayLike  # [T] frames per token
    f0: ArrayLike  # [F] semitones from the speaker median, continuous
    f0_trust: ArrayLike  # [F]
    energy: ArrayLike  # [F] log-RMS
    speaker: str | int  # name or index in ``speakers``
    controls: ArrayLike  # [N_CONTROLS] output of ``phrase_controls``


def stats_item(
    utt: Utterance,
    dur: ArrayLike,
    f0: ArrayLike,
    f0_trust: ArrayLike,
    energy: ArrayLike,
    speaker: str | int,
    frame_rate: float,
) -> StatsItem:
    """Build a ``StatsItem`` from an utterance: both layouts and the controls are computed here."""
    syllable = build_layout(utt, "syllable")
    controls = phrase_controls(syllable, utt, dur, f0, f0_trust, energy, frame_rate)
    return StatsItem(
        syllable, build_layout(utt, "phoneme"), dur, f0, f0_trust, energy, speaker, controls
    )


def _robust(chunks: list[np.ndarray], default: tuple[float, float]) -> tuple[float, float]:
    """Median and IQR/1.349 instead of mean and σ: alignment defects do not inflate the scale."""
    values = np.concatenate(chunks) if chunks else np.zeros(0)
    if values.size < 2:
        return default
    q25, q50, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    scale = (q75 - q25) / _IQR_TO_STD
    if scale < 1e-3:  # degenerate distribution (more than half the values coincide)
        scale = float(values.std())
    return float(q50), float(max(scale, 1e-3))


def compute_stats(
    items: Iterable[StatsItem | tuple], speakers: Sequence[str], f0_ref_hz: Sequence[float]
) -> Stats:
    """Normalization statistics in one pass over the dataset.

    ``items`` — per utterance: a ``StatsItem`` (see ``stats_item``) or a tuple in the same order.
    ``f0_ref_hz`` — speaker F0 medians; they are needed earlier (to convert F0 to semitones),
    so they come from outside and are simply written into ``Stats``.

    * ``logdur_mean/std`` (per unit kind), ``energy_mean/std`` — median and IQR/1.349.
      Energy is computed over syllables: that is the base unit; for phonemes the spread is a bit
      wider than one.
    * ``f0_scale_st`` — IQR/1.349 of F0 points of voiced syllable nuclei (no centering: F0 is
      already measured from the speaker median).
    * ``pause_scale`` — median ``log1p(frames)`` of non-zero pauses: typical pause ↦ 1, none ↦ 0.
    * controls — mean and σ per speaker after clipping at the 1st and 99th percentiles
      (the pause fraction is more than half zeros, so IQR does not work for it).
    * ``f0_range_st`` — 1st and 99th percentiles of F0 points of voiced syllable nuclei per
      speaker (soft F0 limits, ``soft_limit_f0``); a speaker with fewer than
      ``MIN_RANGE_POINTS`` points is left out of the dict.

    Only per-unit numbers accumulate in memory (hundreds of thousands for 11 hours), not frames.
    """
    names = tuple(speakers)
    if len(names) != len(f0_ref_hz):
        raise ValueError("f0_ref_hz must have one value per speaker")
    logdur: dict[str, list[np.ndarray]] = {kind: [] for kind in UNIT_KINDS}
    pauses: dict[str, list[np.ndarray]] = {kind: [] for kind in UNIT_KINDS}
    unit_energy: list[np.ndarray] = []
    anchors: list[np.ndarray] = []
    speaker_anchors: list[list[np.ndarray]] = [[] for _ in names]
    controls: list[list[np.ndarray]] = [[] for _ in names]

    for item in items:
        layout_syllable, layout_phoneme, dur, f0, f0_trust, energy, speaker, ctrl = item
        index = names.index(speaker) if isinstance(speaker, str) else int(speaker)
        for layout in (layout_syllable, layout_phoneme):
            raw = _unit_raw(layout, dur, f0, f0_trust, energy)
            ok = raw.frames > 0
            logdur[layout.kind].append(np.log(raw.frames[ok]))
            gaps = np.append(raw.pause_after, raw.pause_before)
            pauses[layout.kind].append(np.log1p(gaps[gaps > 0]))
            if layout.kind == "syllable":
                unit_energy.append(raw.energy[ok])
                anchors.append(raw.anchors[raw.voiced >= MIN_VOICED_FRACTION].ravel())
                speaker_anchors[index].append(anchors[-1])
        controls[index].append(np.asarray(ctrl, dtype=np.float64).reshape(N_CONTROLS))

    default = Stats()
    units: dict[str, dict[str, float]] = {}
    for kind in UNIT_KINDS:
        fallback = default.units[kind]
        mean, std = _robust(logdur[kind], (fallback["logdur_mean"], fallback["logdur_std"]))
        gaps = np.concatenate(pauses[kind]) if pauses[kind] else np.zeros(0)
        scale = float(np.median(gaps)) if gaps.size else fallback["pause_scale"]
        units[kind] = {"logdur_mean": mean, "logdur_std": std, "pause_scale": max(scale, 0.1)}
    energy_mean, energy_std = _robust(unit_energy, (default.energy_mean, default.energy_std))
    _, f0_scale = _robust(anchors, (0.0, default.f0_scale_st))

    control_mean: list[tuple[float, ...]] = []
    control_std: list[tuple[float, ...]] = []
    for rows in controls:
        if len(rows) < 2:
            control_mean.append((0.0,) * N_CONTROLS)
            control_std.append((1.0,) * N_CONTROLS)
            continue
        table = np.stack(rows)
        lo, hi = np.percentile(table, [1.0, 99.0], axis=0)
        table = np.clip(table, lo, hi)
        control_mean.append(tuple(float(v) for v in table.mean(axis=0)))
        control_std.append(tuple(float(max(v, 1e-3)) for v in table.std(axis=0)))

    f0_range: dict[str, tuple[float, float]] = {}
    for name, chunks in zip(names, speaker_anchors, strict=True):
        points = np.concatenate(chunks) if chunks else np.zeros(0)
        if points.size >= MIN_RANGE_POINTS:
            low, high = np.percentile(points, F0_RANGE_PERCENTILES)
            f0_range[name] = (float(low), float(high))

    return Stats(
        speakers=names,
        f0_ref_hz=tuple(float(v) for v in f0_ref_hz),
        f0_scale_st=max(f0_scale, 0.5),
        energy_mean=energy_mean,
        energy_std=energy_std,
        units=units,
        control_mean=tuple(control_mean),
        control_std=tuple(control_std),
        f0_range_st=f0_range,
    )


# ============================================================================================
# torch: batch
# ============================================================================================


def collate_layouts(layouts: Sequence[UnitLayout]) -> dict[str, Tensor]:
    """Collate layouts into a batch: indices padded with -1, flags with 0. ``U`` is at least 1."""
    n_tok = max(int(item.tok_unit.shape[0]) for item in layouts)
    n_units = max(1, *(item.n_units for item in layouts))
    size = {"tok_unit": n_tok, "gap_unit": n_tok, "gap_side": n_tok, "carrier": n_tok}
    size |= {"unit_nucleus": n_units, "unit_word": n_units}
    fill = {"gap_side": 0, "carrier": 0}
    arrays = {
        key: np.full((len(layouts), width), fill.get(key, -1), dtype=np.int64)
        for key, width in size.items()
    }
    for row, item in enumerate(layouts):
        for key, array in arrays.items():
            values: IntArray = getattr(item, key)
            array[row, : values.shape[0]] = values
    out = {key: torch.from_numpy(array) for key, array in arrays.items()}
    out["n_units"] = torch.tensor([item.n_units for item in layouts], dtype=torch.long)
    return out


def unit_valid(n_units: Tensor, n_units_max: int) -> Tensor:
    """Mask of real units ``bool [B,U]``."""
    return torch.arange(n_units_max, device=n_units.device)[None, :] < n_units[:, None]


def _membership(tok_unit: Tensor, n_units_max: int) -> Tensor:
    """``bool [B,T,U]``: token t belongs to unit u. Rows of pauses and padding are empty."""
    return tok_unit.unsqueeze(-1) == torch.arange(n_units_max, device=tok_unit.device)


def pool_units(h: Tensor, tok_unit: Tensor, n_units_max: int) -> Tensor:
    """Mean of token states per unit: ``[B,T,D] → [B,U,D]``; zeros for padding."""
    member = _membership(tok_unit, n_units_max).to(h.dtype)
    total = member.transpose(1, 2) @ h
    return total / member.sum(dim=1).clamp(min=1.0).unsqueeze(-1)


def token_durations(
    y: Tensor, share_logits: Tensor, batch: dict[str, Tensor], stats: Stats, kind: str
) -> Tensor:
    """Token durations in (fractional) frames from the unit vector: ``[B,U,7], [B,T] → [B,T]``.

    Voiced token: ``exp(unit logdur) · softmax(share_logits over the unit's tokens)``.
    Carrier: ``expm1`` of its unit's pause (``Y_PAUSE_BEFORE`` for the leading gap).
    Other non-voiced tokens and padding — 0. ``share_logits`` outside voiced tokens are not
    read (they may hold ``-inf`` from ``log(share)``).
    """
    norm = stats.units[kind]
    tok_unit = batch["tok_unit"]
    speech = tok_unit >= 0
    unit = tok_unit.clamp(min=0)
    member = _membership(tok_unit, y.shape[1])

    # softmax within a unit: subtract the unit maximum so exp does not overflow
    logits = torch.where(speech, share_logits, torch.zeros_like(share_logits)).to(y.dtype)
    peak = torch.where(member, logits.unsqueeze(-1), torch.finfo(y.dtype).min).amax(dim=1)
    shifted = torch.where(speech, logits - peak.gather(1, unit), torch.zeros_like(logits))
    weight = torch.exp(shifted) * speech
    total = (member.to(y.dtype) * weight.unsqueeze(-1)).sum(dim=1)
    share = weight / total.gather(1, unit).clamp(min=torch.finfo(y.dtype).tiny)

    logdur = y[..., Y_LOGDUR] * norm["logdur_std"] + norm["logdur_mean"]
    frames = torch.exp(logdur.clamp(max=MAX_LOG_FRAMES))
    spoken = frames.gather(1, unit) * share

    gap_unit = batch["gap_unit"].clamp(min=0)
    pause_y = torch.where(
        batch["gap_side"] == 1,
        y[..., Y_PAUSE_BEFORE].gather(1, gap_unit),
        y[..., Y_PAUSE_AFTER].gather(1, gap_unit),
    )
    # a predicted pause may go below zero — there are no negative frames
    # exp - 1 instead of expm1: the old ONNX exporter does not know expm1, and precision suffices
    pause = torch.exp((pause_y * norm["pause_scale"]).clamp(min=0.0, max=MAX_LOG_FRAMES)) - 1.0
    carries = (batch["carrier"] > 0) & (batch["gap_unit"] >= 0)
    return spoken + pause * carries


def round_durations(dur: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """Integer durations: the utterance sum equals ``round(sum)``, voiced tokens get at least 1.

    Each voiced token gets 1 frame up front; the remainder ``dur - 1`` is scaled to the
    remaining budget and rounded via a running sum (the error does not accumulate and stays
    under a frame). If the budget does not cover even the minimum, the sum is the number of
    voiced tokens.
    """
    speech = batch["tok_unit"] >= 0
    # float64 removes running-sum drift; MPS lacks it, float32 suffices there
    work = dur.detach().clamp(min=0.0)
    work = work if work.device.type == "mps" else work.double()
    floor = speech.to(work.dtype)
    base = floor.sum(dim=1, keepdim=True)
    budget = (torch.maximum(work.sum(dim=1, keepdim=True).round(), base) - base).long()
    extra = (work - floor).clamp(min=0.0)
    scale = budget.to(work.dtype) / extra.sum(dim=1, keepdim=True).clamp(min=1e-9)
    reached = torch.minimum((extra * scale).cumsum(dim=1).round().long(), budget)
    # the last real token takes up the budget exactly; padding after it gets 0
    position = torch.arange(dur.shape[1], device=dur.device)[None, :]
    reached = torch.where(position >= batch["n_tokens"][:, None] - 1, budget, reached)
    previous = torch.cat([torch.zeros_like(reached[:, :1]), reached[:, :-1]], dim=1)
    return (reached - previous) + speech.long()


# ============================================================================================
# torch: interpolation over knots
# ============================================================================================


def _locate(x: Tensor, n: Tensor, q: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Knot interval for each query.

    ``x [B,N]`` — non-decreasing knots, the first ``n[b]`` are real; ``q [B,Q]`` — queries.
    Returns ``(left, right, t, h)``: interval end indices, the position inside it
    ``t ∈ [0, 1]`` and its length. A query outside the knots is clamped to the outermost one:
    beyond it the contour is constant.
    """
    index = torch.arange(x.shape[1], device=x.device)[None, :]
    last = (n - 1).clamp(min=0)[:, None]
    clamped = torch.minimum(torch.maximum(q, x[:, :1]), x.gather(1, last))
    # padding goes to +inf so the search never picks it; indices need no gradient
    keys = x.detach().masked_fill(index >= n[:, None], float("inf"))
    if torch.onnx.is_in_onnx_export():
        # ONNX lacks searchsorted; the same count of "knots not right of the query" via a
        # [B,Q,N] comparison
        left = (clamped.detach().unsqueeze(-1) >= keys.unsqueeze(1)).sum(dim=-1) - 1
    else:
        left = torch.searchsorted(keys, clamped.detach().contiguous(), right=True) - 1
    left = torch.minimum(left.clamp(min=0), (n - 2).clamp(min=0)[:, None])
    right = torch.minimum(left + 1, last)
    x0 = x.gather(1, left)
    h = (x.gather(1, right) - x0).clamp(min=_MIN_KNOT_GAP)
    return left, right, ((clamped - x0) / h).clamp(0.0, 1.0), h


def _edge_slope(h0: Tensor, h1: Tensor, m0: Tensor, m1: Tensor) -> Tensor:
    """End-knot derivative: a three-point formula with a shape-preserving limiter."""
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    d = torch.where(torch.sign(d) != torch.sign(m0), torch.zeros_like(d), d)
    overshoot = (torch.sign(m0) != torch.sign(m1)) & (d.abs() > 3.0 * m0.abs())
    return torch.where(overshoot, 3.0 * m0, d)


def _pchip_slopes(x: Tensor, y: Tensor, n: Tensor) -> Tensor:
    """PCHIP derivatives at the knots, ``[B,N]`` for ``N >= 3``; zeros for padding."""
    count = n[:, None]
    index = torch.arange(x.shape[1], device=x.device)[None, :]
    real = index[:, :-1] < count - 1  # real intervals
    h = torch.where(
        real, (x[:, 1:] - x[:, :-1]).clamp(min=_MIN_KNOT_GAP), torch.ones_like(y[:, 1:])
    )
    m = torch.where(real, (y[:, 1:] - y[:, :-1]) / h, torch.zeros_like(h))

    # Interior knots: weighted harmonic mean of neighboring slopes; 0 at an extremum —
    # so the spline never overshoots the knot values.
    h0, h1, m0, m1 = h[:, :-1], h[:, 1:], m[:, :-1], m[:, 1:]
    rising = (m0 * m1) > 0
    w0, w1 = 2.0 * h1 + h0, h1 + 2.0 * h0
    one = torch.ones_like(m0)
    harmonic = (w0 + w1) / (w0 / torch.where(rising, m0, one) + w1 / torch.where(rising, m1, one))
    inner = torch.where(rising, harmonic, torch.zeros_like(m0))
    zero = torch.zeros_like(y[:, :1])
    slopes = torch.cat([zero, inner, zero], dim=1)

    first = _edge_slope(h[:, :1], h[:, 1:2], m[:, :1], m[:, 1:2])
    i1, i2 = (count - 2).clamp(min=0), (count - 3).clamp(min=0)
    final = _edge_slope(h.gather(1, i1), h.gather(1, i2), m.gather(1, i1), m.gather(1, i2))
    slopes = torch.where(index == 0, first, torch.where(index == count - 1, final, slopes))
    # two knots — a line; one — a constant
    line = torch.where(index < 2, m[:, :1], torch.zeros_like(slopes))
    slopes = torch.where(count >= 3, slopes, torch.where(count == 2, line, torch.zeros_like(line)))
    return torch.where(index < count, slopes, torch.zeros_like(slopes))


def pchip_interpolate(x: Tensor, y: Tensor, n: Tensor, q: Tensor) -> Tensor:
    """Monotone cubic Hermite spline (PCHIP), batched: ``[B,N], [B,N], [B], [B,Q] → [B,Q]``.

    In row ``b`` the real knots are the first ``n[b]``; the rest is padding with any finite
    numbers. Between knots the spline stays within their values (no overshoot) and passes
    exactly through the knots; outside the outermost knots it is constant. With ``n = 0`` the
    row is zero. The result is differentiable w.r.t. ``y`` and independent of padding.
    """
    if x.shape[1] == 0:
        return torch.zeros_like(q)
    if x.shape[1] < 3:  # the end formulas need two intervals; extra knots are padding
        pad = 3 - x.shape[1]
        x = torch.cat([x, x[:, -1:].expand(-1, pad)], dim=1)
        y = torch.cat([y, y[:, -1:].expand(-1, pad)], dim=1)
    slopes = _pchip_slopes(x, y, n)
    left, right, t, h = _locate(x, n, q)
    y0, y1 = y.gather(1, left), y.gather(1, right)
    d0, d1 = slopes.gather(1, left), slopes.gather(1, right)
    t2 = t * t
    t3 = t2 * t
    out = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * d0
        + (3.0 * t2 - 2.0 * t3) * y1
        + (t3 - t2) * h * d1
    )
    return torch.where(n[:, None] > 0, out, torch.zeros_like(out))


def _linear_interpolate(x: Tensor, y: Tensor, n: Tensor, q: Tensor) -> Tensor:
    left, right, t, _ = _locate(x, n, q)
    y0 = y.gather(1, left)
    out = y0 + t * (y.gather(1, right) - y0)
    return torch.where(n[:, None] > 0, out, torch.zeros_like(out))


def _frame_centres(dur: Tensor, n_frames_max: int) -> tuple[Tensor, Tensor]:
    """Frame centers ``[B,F]`` and the mask of frames inside the utterance (by duration sum)."""
    centres = torch.arange(n_frames_max, device=dur.device, dtype=dur.dtype) + 0.5
    centres = centres[None, :].expand(dur.shape[0], -1)
    return centres, centres < dur.sum(dim=1, keepdim=True)


def f0_contour(
    y: Tensor, dur: Tensor, batch: dict[str, Tensor], n_frames_max: int, stats: Stats
) -> Tensor:
    """Per-frame F0 in semitones from the speaker median: ``[B,U,7], [B,T] → [B,F]``.

    PCHIP through the three nucleus points of each unit (``a + (b-a)·ANCHOR_POS`` in the nucleus
    frames ``[a, b)``), evaluated at frame centers. Constant before the first and after the last
    point, 0 past the end of the utterance. Differentiable w.r.t. ``y``.
    """
    n_batch, n_units = y.shape[:2]
    if n_units == 0:
        return y.new_zeros(n_batch, n_frames_max)
    dur = dur.to(y.dtype)
    end = dur.cumsum(dim=1)
    nucleus = batch["unit_nucleus"].clamp(min=0)
    a = (end - dur).gather(1, nucleus)
    width = dur.gather(1, nucleus)
    # positions are numbers, not y.new_tensor(ANCHOR_POS): a host copy breaks CUDA graph capture
    # of the frame stage (GraphEngine); the number is cast to float32 the same way, bit-identical
    knots = torch.stack([a + width * pos for pos in ANCHOR_POS], dim=-1)
    values = y[..., Y_F0_A : Y_F0_C + 1] * stats.f0_scale_st
    centres, inside = _frame_centres(dur, n_frames_max)
    out = pchip_interpolate(
        knots.reshape(n_batch, -1), values.reshape(n_batch, -1), 3 * batch["n_units"], centres
    )
    return out * inside


def energy_contour(
    y: Tensor, dur: Tensor, batch: dict[str, Tensor], n_frames_max: int, stats: Stats
) -> Tensor:
    """Per-frame normalized energy: linear between unit centers, ``→ [B,F]``.

    Values stay in the ``Y_ENERGY`` normalization (``stats`` is not needed; it is in the
    signature for uniformity with ``f0_contour``). Constant at the edges, 0 past the utterance end.
    """
    n_batch, n_units = y.shape[:2]
    if n_units == 0:
        return y.new_zeros(n_batch, n_frames_max)
    dur = dur.to(y.dtype)
    end = dur.cumsum(dim=1)
    member = _membership(batch["tok_unit"], n_units)
    big = torch.finfo(y.dtype).max
    unit_start = torch.where(member, (end - dur).unsqueeze(-1), big).amin(dim=1)
    unit_end = torch.where(member, end.unsqueeze(-1), 0.0).amax(dim=1)
    # padding units have start = big, end = 0: zero them so huge numbers are not dragged along
    valid = unit_valid(batch["n_units"], n_units)
    centre = torch.where(valid, 0.5 * (unit_start + unit_end), torch.zeros_like(unit_end))
    centres, inside = _frame_centres(dur, n_frames_max)
    return _linear_interpolate(centre, y[..., Y_ENERGY], batch["n_units"], centres) * inside


def _on_device(table: Tensor, like: Tensor) -> Tensor:
    """A buffer table cast to the type of ``like`` (on the device, no host copy)."""
    return table if table.dtype == like.dtype else table.to(like.dtype)


def triangle_kernel(width: int) -> tuple[float, ...]:
    """Triangular weights ``1, 2, …, h+1, …, 2, 1`` of odd width ``width``, summing to 1."""
    half = width // 2
    raw = [float(half + 1 - abs(i)) for i in range(-half, half + 1)]
    total = sum(raw)
    return tuple(weight / total for weight in raw)


def smooth_f0(f0_st: Tensor, n_frames: Tensor, width: int) -> Tensor:
    """Triangular moving average of F0 ``[B,F]`` (semitones, i.e. log-F0) over ``width`` frames.

    ``ModelConfig.pitch_smoothing``: removes
    frame-to-frame pitch jitter and leaves the intonation intact. At the utterance edges
    (``n_frames [B]``) the first and last frames are repeated; frames past the utterance end stay
    as they were, so the result does not depend on padding (engine frame buckets). ``width < 3``
    — no change. The field is finite (±``width//2`` frames) and is computed in the plan over the
    whole utterance before rendering, so streaming still matches full synthesis.
    """
    if width < 3:
        return f0_st
    n_batch, n_frames_max = f0_st.shape
    frames = torch.arange(n_frames_max, device=f0_st.device)
    last = (n_frames.to(frames.dtype) - 1).clamp(min=0)[:, None]
    half = width // 2
    out = torch.zeros_like(f0_st)
    for offset, weight in zip(range(-half, half + 1), triangle_kernel(width), strict=True):
        index = torch.minimum((frames + offset).clamp(min=0)[None, :], last)
        out = out + weight * f0_st.gather(1, index.expand(n_batch, -1))
    inside = frames[None, :] < n_frames.to(frames.dtype)[:, None]
    return torch.where(inside, out, f0_st)


def speaker_f0_hz(f0_st: Tensor, speaker: Tensor, stats: Stats | Tensor) -> Tensor:
    """Semitones from the speaker median → hertz: ``[B,F], [B] → [B,F]``.

    ``stats`` — ``Stats`` or a ready table of medians ``[S]`` on the device (a ``Vocula`` buffer):
    with a table there is no host copy, and the stage is fit for CUDA graph capture.
    """
    if isinstance(stats, Tensor):
        table = _on_device(stats, f0_st)
    else:
        table = torch.tensor(stats.f0_ref_hz, dtype=f0_st.dtype, device=f0_st.device)
    return table[speaker][:, None] * torch.pow(2.0, f0_st / 12.0)


# ============================================================================================
# torch: synthesis knobs on top of the plan
# ============================================================================================


def prosody_offsets(prosody: Tensor, stats: Stats, kind: str) -> Tensor:
    """Per-word prosody → unit vector offset: ``[..., U, 3] → [..., U, Y_DIM]``.

    ``prosody`` columns: unit duration factor (1 — unchanged, limits
    ``PROSODY_DURATION_RANGE``), F0 shift in semitones (all three nucleus points, ±12) and
    log-RMS energy shift in nepers (±3). Pauses do not change. The neutral row ``(1, 0, 0)`` gives
    exact zeros, so without knobs the plan is bit-identical. The unit vector shift reaches both
    the decoder and the excitation (via the F0 spline); no per-frame smoothing is needed: F0 goes
    through PCHIP between points, energy linearly between unit centers.
    """
    norm = stats.units[kind]
    values = prosody.float()
    scale = values[..., 0].clamp(*PROSODY_DURATION_RANGE)
    shift = values[..., 1].clamp(-PROSODY_SEMITONE_LIMIT, PROSODY_SEMITONE_LIMIT)
    energy = values[..., 2].clamp(-PROSODY_ENERGY_LIMIT, PROSODY_ENERGY_LIMIT)
    zero = torch.zeros_like(shift)
    columns = [zero] * Y_DIM
    columns[Y_LOGDUR] = torch.log(scale) / norm["logdur_std"]
    for dim in range(Y_F0_A, Y_F0_C + 1):
        columns[dim] = shift / stats.f0_scale_st
    columns[Y_ENERGY] = energy / stats.energy_std
    return torch.stack(columns, dim=-1)


def f0_limits(stats: Stats) -> tuple[list[float], list[float], list[float]]:
    """Soft F0 limits per ``Stats`` speaker: ``(low, high, knee)``, semitones.

    Low and high are the ``Stats.f0_range_st`` quantiles with a ``F0_SOFT_MARGIN_ST`` margin;
    without quantiles — ±``F0_FALLBACK_SIGMAS``·``f0_scale_st``. The knee is at most a quarter of
    the range.
    """
    spread = F0_FALLBACK_SIGMAS * stats.f0_scale_st
    lows, highs, knees = [], [], []
    for name in stats.speakers:
        low, high = stats.f0_range_st.get(name, (-spread, spread))
        low, high = min(low, 0.0) - F0_SOFT_MARGIN_ST, max(high, 0.0) + F0_SOFT_MARGIN_ST
        lows.append(low)
        highs.append(high)
        knees.append(min(F0_SOFT_KNEE_ST, (high - low) / 4.0))
    return lows, highs, knees


def soft_limit_f0(f0_st: Tensor, speaker: Tensor, stats: Stats | Tensor) -> Tensor:
    """Soft F0 limit ``[B,F]`` in semitones from the speaker median.

    Inside ``[low + knee, high − knee]`` values are unchanged (bit for bit); beyond that, a
    ``tanh`` knee with unit slope at its edge: the contour bends smoothly toward the limit and
    never crosses it. Counters "shouting" under control shifts, CFM temperature and per-word
    prosody; not applied in training. ``stats`` — ``Stats`` or a ready ``f0_limits`` table
    ``[3, S]`` on the device (a ``Vocula`` buffer, no host copy).
    """
    if isinstance(stats, Tensor):
        limits = _on_device(stats, f0_st)[:, speaker][..., None]
    else:
        limits = torch.tensor(f0_limits(stats), dtype=f0_st.dtype, device=f0_st.device)
        limits = limits[:, speaker][..., None]
    low, high, knee = limits[0], limits[1], limits[2]
    top, bottom = high - knee, low + knee
    above = f0_st - top
    out = torch.where(above > 0, top + knee * torch.tanh(above / knee), f0_st)
    below = bottom - out
    return torch.where(below > 0, bottom - knee * torch.tanh(below / knee), out)


def pause_floor_frames() -> Tensor:
    """Per-token pause floor ``long [VOCAB_SIZE]``: 5 frames at ", ; : —", 8 at ". ? !"."""
    floor = torch.zeros(VOCAB_SIZE, dtype=torch.long)
    for symbols, frames in (
        (CLAUSE_PAUSES, CLAUSE_PAUSE_FRAMES),
        (SENTENCE_PAUSES, SENTENCE_PAUSE_FRAMES),
    ):
        floor[[SYMBOL_TO_ID[symbol] for symbol in symbols]] = frames
    return floor


def pause_floor(
    dur: Tensor, dur_f: Tensor, batch: dict[str, Tensor], floor: Tensor | None = None
) -> Tensor:
    """Minimum pauses at punctuation: ``dur long [B,T]`` → the same with a floor.

    The floor applies only to a gap carrier the planner already gave a pause:
    ``dur_f > PAUSE_PREDICTED_FRAMES`` (fractional frames before rounding, after tempo and
    calibration). The carrier is the gap's first mark, so the mark class is taken right from
    ``ids``; a gap without a mark is carried by ``<sp>`` with floor 0. The floor is not scaled by
    tempo and is applied after ``round_durations``: this way it holds exactly, and
    the other tokens lose no frames. ``floor`` — the ``pause_floor_frames()`` table already on
    the device (a ``Vocula`` buffer): without it the table is copied from the host on every call.
    """
    table = pause_floor_frames().to(dur.device) if floor is None else floor
    floor = table[batch["ids"].clamp(0, VOCAB_SIZE - 1)]
    carries = (batch["carrier"] > 0) & (batch["gap_unit"] >= 0)
    lift = carries & (dur_f > PAUSE_PREDICTED_FRAMES) & (dur < floor)
    return torch.where(lift, floor, dur)
