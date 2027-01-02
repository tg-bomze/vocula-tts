"""Forced CTC alignment of the reference token sequence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ..config import AudioConfig, DataConfig
from ..symbols import BOS_ID as _BOS_ID
from ..symbols import EOS_ID as _EOS_ID
from ..symbols import (
    FILLERS,
    PAUSABLE_IDS,
    PHONES,
    PHONOLOGIES,
    SP_ID,
    SPEECH_IDS,
    SYMBOLS,
    UNK,
    VOICELESS,
    VOWEL_IDS,
    language_count,
)
from .features import frame_rms, resample

# Short type names: wave, levels in dB, frame flags, integer indices.
_Wave = NDArray[np.floating[Any]]
_Db = NDArray[np.float64]
_Flags = NDArray[np.bool_]
_Ints = NDArray[np.int64]
_Ids = Sequence[int] | _Ints

ALIGNER_RATE = 16_000  # wav2vec2 input rate
ALIGNER_STRIDE = 320 / ALIGNER_RATE  # wav2vec2 emission step: 20 ms
ALIGNER_CENTER = 200 / ALIGNER_RATE  # center of a frame's receptive field: 12.5 ms
WEAK_PROBABILITY = 0.1  # a token is "weak" if its label's mean probability is below this
RECOGNIZER_UNK = "<unk>"

# CTC aligner labels (wav2vec2 eSpeak vocabulary) for each language's phonemes, from the
# phonologies (``Phonology.aligner_labels``, ``aligner_spare``, ``filler_phones``). A single
# mapping table; tests and the prepared dataset fingerprint use the same one.
ALIGNER_LABEL_FALLBACK: dict[str, str] = {UNK: RECOGNIZER_UNK}
ALIGNER_LABEL_SPARE: dict[str, tuple[str, ...]] = {}
# Fillers are not in the recognizer's inventory: decompose them into phonemes.
FILLER_PHONES: dict[str, tuple[str, ...]] = {}
for _item in PHONOLOGIES:
    ALIGNER_LABEL_FALLBACK.update(_item.aligner_labels)
    ALIGNER_LABEL_SPARE.update(_item.aligner_spare)
    FILLER_PHONES.update(_item.filler_phones)
_VOICELESS_IDS = frozenset(i for i, s in enumerate(SYMBOLS) if s in VOICELESS)
_PUNCT_IDS = PAUSABLE_IDS - {_BOS_ID, _EOS_ID, SP_ID}
_SPEECH_SORTED = np.array(sorted(SPEECH_IDS), dtype=np.int64)


class Recognizer(Protocol):
    """Per-frame CTC phoneme recognizer.

    ``stride`` is the emission step, ``center`` the offset from the start of an emission frame
    to a point that surely lies inside the phoneme (both in seconds).
    """

    name: str
    blank: int
    stride: float
    center: float

    def labels(self, symbol: str) -> tuple[int, ...]:
        """CTC labels of a sounding token (usually one)."""
        ...

    def log_probs(
        self, waves: Sequence[NDArray[np.float32]], sample_rate: int
    ) -> list[NDArray[np.float32]]:
        """Log-probabilities ``[emission frames, vocabulary]`` for each wave in the batch."""
        ...


@dataclass(frozen=True)
class AlignmentSettings:
    """Timing calibration and silence detector (defaults calibrated on Russian speech)."""

    shift_seconds: float = -0.010  # phoneme start relative to the first CTC emission
    min_pause_frames: int = 7  # ~75 ms at 24 kHz / 256
    # silence threshold: 45 dB below peak, but not below "floor + 8" nor above "peak − 30"
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512  # level window, samples
    # frames quieter than this are digital zeros (padding, edge trimming): excluded from the floor
    digital_silence_db: float = -100.0

    @classmethod
    def from_config(cls, data: DataConfig, audio: AudioConfig) -> AlignmentSettings:
        return cls(
            shift_seconds=data.align_shift_ms / 1000.0,
            min_pause_frames=max(1, round(data.min_pause_ms / 1000.0 * audio.frame_rate)),
        )

    def to_dict(self) -> dict[str, float | int]:
        """Settings fields for the prepared dataset manifest."""
        return asdict(self)


# ============================================================================================
# Labels
# ============================================================================================


def label_table_digest(languages: Sequence[str] | None = None) -> str:
    """Fingerprint of the label mapping table (``ALIGNER_LABEL_FALLBACK``,
    ``ALIGNER_LABEL_SPARE``, ``FILLER_PHONES``) for a language set (the first languages of the
    inventory; ``None`` is the default set): editing the table changes alignments, so it is part
    of the prepared dataset fingerprint. Labels of languages appended later do not change it."""
    items = PHONOLOGIES[: language_count(None if languages is None else tuple(languages))]
    phones = {UNK} | {phone for item in items for phone in item.phones}
    fillers = {filler for item in items for filler in item.filler_phones}
    table: dict[str, Any] = {
        "fallback": {k: v for k, v in ALIGNER_LABEL_FALLBACK.items() if k in phones},
        "fillers": {k: v for k, v in FILLER_PHONES.items() if k in fillers},
        "spare": {k: v for k, v in ALIGNER_LABEL_SPARE.items() if k in phones},
    }
    text = json.dumps(table, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


_MFA_FALLBACK: dict[str, tuple[str, ...]] = {
    "a": ("A",),
    "b": ("B",),
    "d": ("D",),
    "dʑ": ("J",),
    "e": ("E",),
    "h": ("H",),
    "i": ("I",),
    "l": ("L",),
    "m": ("M",),
    "n": ("N",),
    "o": ("O",),
    "s": ("S",),
    "u": ("U",),
    "ɕ": ("S",),
    "ɡ": ("G",),
    "ɨ": ("EU",),
    "ŋ": ("NG",),
    "ɾ": ("R",),
}


def label_candidates(phone: str) -> tuple[str, ...]:
    """Label candidates for a phoneme in order of preference; the last ones are ``<unk>`` /
    ``[UNK]``."""
    mapped = ALIGNER_LABEL_FALLBACK.get(phone, phone)
    spare = ALIGNER_LABEL_SPARE.get(phone, ())
    hard = phone.replace("ʲ", "")  # no palatalized label: the hard pair will do
    mfa = _MFA_FALLBACK.get(phone, ())
    names = (
        mapped,
        *spare,
        phone,
        ALIGNER_LABEL_FALLBACK.get(hard, hard),
        hard,
        *mfa,
        RECOGNIZER_UNK,
        "[UNK]",
    )
    return tuple(dict.fromkeys(names))


def resolve_labels(
    vocabulary: Mapping[str, int],
) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    """Recognizer labels for all sounding Vocula symbols.

    Returns ``(symbol -> labels, symbol -> replacement)``; the second dict holds only symbols
    whose calibrated label was not found in the vocabulary.
    """
    table: dict[str, tuple[int, ...]] = {}
    replaced: dict[str, str] = {}

    def one(phone: str) -> int:
        for position, name in enumerate(label_candidates(phone)):
            if name in vocabulary:
                if position:
                    replaced[phone] = name
                return int(vocabulary[name])
        raise ValueError(f"recognizer vocabulary has no label for {phone!r} and no <unk>")

    for phone in (*PHONES, UNK):
        table[phone] = (one(phone),)
    for filler in FILLERS:
        table[filler] = tuple(one(phone) for phone in FILLER_PHONES[filler])
    return table, replaced


# ============================================================================================
# Viterbi
# ============================================================================================

# Moves along the state chain: stay, one forward, two forward skipping a blank.
_STAY, _STEP, _HOP = 0, 1, 2


def ctc_viterbi(
    log_probs: _Wave, labels: NDArray[np.int64] | Sequence[int], blank: int = 0
) -> _Ints:
    """Best CTC path: extended state index per frame (label ``k`` <-> ``2k + 1``).

    The state chain is blank, label, blank, ..., label, blank. From a state one can stay, move
    one forward, or skip a blank between two different labels. On equal scores the shorter
    move wins. The path starts at the first blank or first label and ends at the last label or
    the blank after it.
    """
    targets = np.asarray(labels, dtype=np.int64)
    if targets.size == 0:
        raise ValueError("no labels to align")
    table = np.asarray(log_probs, dtype=np.float64)
    if table.shape[0] == 0:
        raise ValueError("audio is too short for this phoneme sequence")
    chain = np.append(np.column_stack((np.full_like(targets, blank), targets)).ravel(), blank)
    width = chain.size
    emission = np.take(table, chain, axis=1)  # [frames, states]
    # jump into state s from s − 2: only into a label different from the previous label
    can_hop = np.zeros(width, dtype=bool)
    can_hop[2:] = chain[2:] != chain[:-2]

    moves = np.full(emission.shape, _STAY, dtype=np.uint8)
    best = np.full(width, -np.inf)
    best[:2] = emission[0, :2]
    shifted = np.full(width + 2, -np.inf)
    for frame in range(1, emission.shape[0]):
        shifted[2:] = best
        incoming = best.copy()
        step = shifted[1:-1]
        took = step > incoming
        incoming[took] = step[took]
        moves[frame, took] = _STEP
        hop = np.where(can_hop, shifted[:-2], -np.inf)
        took = hop > incoming
        incoming[took] = hop[took]
        moves[frame, took] = _HOP
        best = incoming + emission[frame]

    state = width - 1 if best[-1] >= best[-2] else width - 2
    if not np.isfinite(best[state]):
        raise ValueError("audio is too short for this phoneme sequence")
    path = np.empty(emission.shape[0], dtype=np.int64)
    for frame in range(emission.shape[0] - 1, -1, -1):
        path[frame] = state
        state -= int(moves[frame, state])
    return path


def label_spans(path: NDArray[np.int64], count: int) -> _Ints:
    """Label emission spans ``[count, 2]`` (first and last frame inclusive)."""
    spans = np.full((count, 2), -1, dtype=np.int64)
    on_label = np.flatnonzero(path % 2 == 1)
    index = (path[on_label] - 1) // 2
    spans[index[::-1], 0] = on_label[::-1]  # on a repeated index the last write wins
    spans[index, 1] = on_label
    if (spans < 0).any():
        raise ValueError("alignment did not pass through all phonemes")
    return spans


# ============================================================================================
# Silence and duration assembly
# ============================================================================================


def frame_level_db(wave: _Wave, hop: int, window: int = 512) -> _Db:
    """Frame level in dB (RMS in a window around the frame center)."""
    return 20.0 * np.log10(np.maximum(frame_rms(wave, hop, window), 1e-6))


def silence_mask(level_db: _Db, settings: AlignmentSettings) -> tuple[_Flags, float]:
    """Silent frames and threshold: 45 dB below peak, not below "floor + 8 dB", not above
    "peak − 30".

    Peak is the 95th level percentile. Floor is the 2nd percentile over frames louder than
    ``digital_silence_db``: otherwise digital zeros at the edges would drag it down, and pauses
    with live background noise would not count as silence.
    """
    peak = float(np.percentile(level_db, 95))
    live = level_db[level_db > settings.digital_silence_db]
    noise = float(np.percentile(live, 2)) if live.size else float(np.percentile(level_db, 2))
    lowest = peak - settings.silence_below_peak_db
    highest = peak - settings.silence_ceiling_below_peak_db
    cut = min(highest, max(noise + settings.silence_above_floor_db, lowest))
    return level_db < cut, cut


def pause_carriers(ids: _Ids) -> _Ints:
    """For each silent token, the index of its run's carrier; -1 for sounding tokens.

    Same rule as in ``vocula.units.build_layout``: the run's first punctuation mark, otherwise
    the run's first token.
    """
    out = np.full(len(ids), -1, dtype=np.int64)
    start = 0
    while start < len(ids):
        if int(ids[start]) in SPEECH_IDS:
            start += 1
            continue
        end = start
        while end < len(ids) and int(ids[end]) not in SPEECH_IDS:
            end += 1
        punct = [i for i in range(start, end) if int(ids[i]) in _PUNCT_IDS]
        out[start:end] = punct[0] if punct else start
        start = end
    return out


def _quiet_run(silent: _Flags, lo: int, hi: int) -> tuple[int, int, int] | None:
    """First and last silent frame in ``[lo, hi)`` and the total number of silent frames."""
    where = np.flatnonzero(silent[lo:hi])
    if where.size == 0:
        return None
    return lo + int(where[0]), lo + int(where[-1]), int(where.size)


def assemble(
    ids: _Ids,
    onsets: NDArray[np.int64],
    frames: int,
    silent: _Flags,
    frame_rate: float,
    settings: AlignmentSettings,
    *,
    stride: float = ALIGNER_STRIDE,
    center: float = ALIGNER_CENTER,
) -> _Ints:
    """First emissions of sounding tokens + silence mask -> frames per token ``[T]``.

    ``onsets[k]`` is the emission frame where the ``k``-th sounding token first appears. Each
    such token has an anchor frame (inside the phoneme) that is guaranteed to stay with it.
    Silence at the phrase edges goes to the carriers of the outer runs; inside the phrase it
    goes to the run's carrier if there are at least ``min_pause_frames`` silent frames
    (otherwise it is a closure or a word junction, and the frames stay with the phonemes).
    """
    tokens = np.asarray(ids, dtype=np.int64)
    voiced_at = np.flatnonzero(np.isin(tokens, _SPEECH_SORTED))  # positions of sounding tokens
    n = voiced_at.size
    if n == 0 or n != len(onsets):
        raise ValueError("number of sounding tokens does not match the alignment")
    seconds = np.asarray(onsets, dtype=np.float64) * stride

    # anchor frames: receptive field center of the first emission, strictly increasing
    raw = np.clip(np.floor((seconds + center) * frame_rate).astype(np.int64), 0, frames - 1)
    rank = np.arange(n)
    anchor = np.maximum.accumulate(raw - rank) + rank
    if anchor[-1] >= frames:
        raise ValueError("audio is too short for this phoneme sequence")

    # token start: the first frame centered no earlier than the shifted emission, but no later
    # than the anchor and no earlier than the frame after the previous token's anchor
    centres = (np.arange(frames) + 0.5) / frame_rate
    begin = np.searchsorted(centres, seconds + settings.shift_seconds, side="left")
    begin = np.minimum(begin, anchor)
    begin[1:] = np.maximum(begin[1:], anchor[:-1] + 1)
    begin[0] = 0
    owner = voiced_at[np.searchsorted(begin, np.arange(frames), side="right") - 1]

    carrier = pause_carriers(tokens)
    head = _quiet_run(silent, 0, int(anchor[0]))
    if head is not None and voiced_at[0] > 0:
        owner[: head[1] + 1] = carrier[voiced_at[0] - 1]
    tail = _quiet_run(silent, int(anchor[-1]) + 1, frames)
    if tail is not None and voiced_at[-1] + 1 < tokens.size:
        owner[tail[0] :] = carrier[voiced_at[-1] + 1]
    for k in np.flatnonzero(np.diff(voiced_at) > 1).tolist():
        lo, hi = int(anchor[k]) + 1, int(anchor[k + 1])
        run = _quiet_run(silent, lo, hi)
        if run is None or run[2] < settings.min_pause_frames:
            continue
        first, last, _ = run
        owner[lo:first] = voiced_at[k]
        owner[first : last + 1] = carrier[voiced_at[k] + 1]
        owner[last + 1 : hi] = voiced_at[k + 1]

    if (owner[1:] < owner[:-1]).any():
        raise ValueError("alignment is not monotonic")
    per_token = np.bincount(owner, minlength=tokens.size).astype(np.int64)
    if per_token[voiced_at].min() < 1:
        raise ValueError("durations do not cover the frames")
    return per_token


def _rounded(value: Any, digits: int) -> float:
    return round(float(value), digits)


def quality(
    ids: _Ids,
    durations: NDArray[np.int64],
    token_probability: NDArray[np.float64],
    voiced: _Flags,
    level_db: _Db,
    frame_rate: float,
) -> dict[str, Any]:
    """Alignment quality-control numbers (no reference annotation needed)."""
    tokens = np.asarray(ids, dtype=np.int64)
    lengths = np.asarray(durations, dtype=np.int64)
    edges = np.concatenate(([0], np.cumsum(lengths)))
    is_speech = np.isin(tokens, _SPEECH_SORTED)
    phone_lengths = lengths[is_speech]
    voiced_before = np.concatenate(([0], np.cumsum(voiced, dtype=np.int64)))

    def inner_voicing(wanted: frozenset[int]) -> float | None:
        # share of voiced frames inside tokens of a class; a token's edge frames are transitions
        picked = np.isin(tokens, sorted(wanted)) & (lengths >= 3)
        if not picked.any():
            return None
        lo, hi = edges[:-1][picked] + 1, edges[1:][picked] - 1
        hits = int((voiced_before[hi] - voiced_before[lo]).sum())
        return _rounded(hits / int((hi - lo).sum()), 4)

    in_pause = np.repeat(~is_speech, lengths)
    talking = ~in_pause
    report: dict[str, Any] = {
        "token_probability_mean": _rounded(np.mean(token_probability), 4),
        "weak_phone_fraction": _rounded(np.mean(token_probability < WEAK_PROBABILITY), 4),
        "max_phone_frames": int(phone_lengths.max()),
        # alignment health metric
        "one_frame_phone_fraction": _rounded(np.mean(phone_lengths == 1), 4),
    }
    speaking_seconds = int(talking.sum()) / frame_rate
    report["phones_per_second"] = _rounded(phone_lengths.size / max(speaking_seconds, 1e-6), 2)
    report["pause_frames"] = int(np.count_nonzero(in_pause))
    first, last = np.flatnonzero(is_speech)[[0, -1]]
    report["leading_frames"] = int(lengths[:first].sum())
    report["trailing_frames"] = int(lengths[last + 1 :].sum())
    report["vowel_voiced"] = inner_voicing(VOWEL_IDS)
    report["voiceless_voiced"] = inner_voicing(_VOICELESS_IDS)
    has_pause, has_talk = bool(in_pause.any()), bool(talking.any())
    report["pause_voiced"] = _rounded(np.mean(voiced[in_pause]), 4) if has_pause else None
    report["pause_level_db"] = _rounded(np.mean(level_db[in_pause]), 1) if has_pause else None
    report["speech_level_db"] = (
        _rounded(np.percentile(level_db[talking], 95), 1) if has_talk else None
    )
    return report


def align_utterance(
    recognizer: Recognizer,
    ids: _Ids,
    wave: _Wave,
    voiced: NDArray[Any],
    audio: AudioConfig,
    settings: AlignmentSettings | None = None,
    *,
    log_probs: _Wave | None = None,
    details: dict[str, Any] | None = None,
) -> tuple[NDArray[np.int64], dict[str, Any]]:
    """Align one phrase: ``(frames per token [T], quality-control numbers)``.

    ``wave`` is a whole number of frames, ``voiced [F]`` the voicing flag (needed only for
    quality control). ``log_probs`` may be passed precomputed if the recognizer ran in a batch.
    ``details`` is a dict to receive per-sounding-token details (in order): ``speech`` their
    indices in ``ids``, ``token_probability`` the mean label probability, ``onsets`` the time of
    the first CTC emission in seconds (without the ``shift_seconds`` shift).
    ``ValueError`` if the audio is too short for the sequence or the alignment is degenerate.
    """
    cfg = AlignmentSettings() if settings is None else settings
    n_frames, extra = divmod(len(wave), audio.hop)
    if extra or len(voiced) != n_frames:
        raise ValueError("wave length must equal frames · hop")
    tokens = np.asarray(ids, dtype=np.int64)
    positions = np.flatnonzero(np.isin(tokens, _SPEECH_SORTED))
    groups = [recognizer.labels(SYMBOLS[int(tokens[p])]) for p in positions]
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    sequence = np.fromiter((lab for group in groups for lab in group), dtype=np.int64)
    if sequence.size == 0:
        raise ValueError("the phrase has no sounding tokens")
    if log_probs is None:
        (log_probs,) = recognizer.log_probs([np.asarray(wave, dtype=np.float32)], audio.sample_rate)
    # CTC needs an extra frame (blank) between two identical consecutive labels
    needed = sequence.size + int(np.count_nonzero(sequence[1:] == sequence[:-1]))
    if log_probs.shape[0] < needed:
        raise ValueError("audio is too short for this phoneme sequence")

    spans = label_spans(ctc_viterbi(log_probs, sequence, recognizer.blank), sequence.size)
    table = np.asarray(log_probs, dtype=np.float64)
    per_label = np.array(
        [np.exp(table[a : b + 1, lab]).mean() for (a, b), lab in zip(spans, sequence, strict=True)]
    )
    group_start = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    per_token = np.array(
        [per_label[s : s + size].mean() for s, size in zip(group_start, sizes, strict=True)]
    )
    first_emission = spans[group_start, 0]

    level_db = frame_level_db(wave, audio.hop, cfg.energy_window)
    silent, cut = silence_mask(level_db, cfg)
    durations = assemble(
        tokens,
        first_emission,
        n_frames,
        silent,
        audio.frame_rate,
        cfg,
        stride=recognizer.stride,
        center=recognizer.center,
    )
    voiced_flags = np.asarray(voiced) > 0.5
    report = quality(tokens, durations, per_token, voiced_flags, level_db, audio.frame_rate)
    report["silence_threshold_db"] = round(cut, 2)
    if details is not None:
        details.update(
            speech=positions,
            token_probability=per_token,
            onsets=first_emission.astype(np.float64) * recognizer.stride,
        )
    return durations, report


# ============================================================================================
# The real recognizer
# ============================================================================================


def _standardize(signal: NDArray[np.float64]) -> NDArray[np.float32]:
    """wav2vec2 input normalization: zero mean and unit variance over the phrase."""
    centred = signal - signal.mean()
    return (centred / np.sqrt(signal.var() + 1e-7)).astype(np.float32)


class PhoneRecognizer:
    """wav2vec2 with the eSpeak vocabulary (``facebook/wav2vec2-lv-60-espeak-cv-ft``), batched."""

    stride: float = ALIGNER_STRIDE
    center: float = ALIGNER_CENTER

    def __init__(
        self,
        name: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
        device: str = "cpu",
        *,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC

        self._torch = torch
        self.name, self.device = name, torch.device(device)
        offline = {"local_files_only": local_files_only}
        net: Any = Wav2Vec2ForCTC.from_pretrained(name, **offline)
        # half precision on GPU; on CPU the weights stay in float32
        precision = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = net.eval().to(self.device, precision)
        with open(hf_hub_download(name, "vocab.json", **offline), encoding="utf-8") as handle:
            self.vocabulary: dict[str, int] = json.load(handle)
        self.blank = int(net.config.pad_token_id)
        # replaced: phonemes without a calibrated label; written to the manifest
        self._labels, self.replaced = resolve_labels(self.vocabulary)

    def labels(self, symbol: str) -> tuple[int, ...]:
        return self._labels[symbol]

    def log_probs(
        self, waves: Sequence[NDArray[np.float32]], sample_rate: int
    ) -> list[NDArray[np.float32]]:
        torch = self._torch
        inputs = [
            _standardize(resample(wave, sample_rate, ALIGNER_RATE).astype(np.float64))
            for wave in waves
        ]
        sizes = [len(signal) for signal in inputs]
        batch = np.zeros((len(inputs), max(sizes)), dtype=np.float32)
        for row, signal in enumerate(inputs):
            batch[row, : sizes[row]] = signal
        with torch.inference_mode():
            values = torch.from_numpy(batch).to(self.device, self.model.dtype)
            attention = None
            if len(inputs) > 1:  # a single phrase runs without an attention mask
                limit = torch.tensor(sizes, device=self.device)[:, None]
                positions = torch.arange(batch.shape[1], device=self.device)[None, :]
                attention = (positions < limit).long()
            scores = self.model(values, attention_mask=attention).logits.float().log_softmax(-1)
            kept = self.model._get_feat_extract_output_lengths(torch.tensor(sizes)).tolist()
            result = scores.cpu().numpy().astype(np.float32)
        return [result[row, : int(size)] for row, size in enumerate(kept)]
