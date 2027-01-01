"""Prepared data -> training batches: ``SpeechDataset``, ``collate``, ``BucketSampler``."""

from __future__ import annotations

import json
import os
import re
import warnings
import zlib
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..config import Config, ModelConfig
from ..frontend import encode, languages
from ..frontend.fingerprint import fingerprint_full
from ..frontend.fingerprint import same as same_frontend
from ..symbols import PAUSABLE_IDS, SPEECH_IDS
from ..types import N_CONTROLS, Y_DIM, IntArray, Stats, Utterance
from ..units import build_layout, phrase_controls, unit_targets
from .features import (
    LOG_FLOOR,
    acoustic_constants,
    continuous_pitch,
    load_features,
    pcm_to_float,
)

MANIFEST = "manifest.json"
STATS = "stats.json"
# Reliability of a word's stress mark (dataset stress_check): a digit in the jsonl ``rel`` field.
REL_NONE = 0
REL_CODES: dict[str, int] = {"confirmed": 1, "uncertain": 2, "relabelled": 3}

_SPEECH = np.array(sorted(SPEECH_IDS), dtype=np.int64)
_PAUSABLE = np.array(sorted(PAUSABLE_IDS), dtype=np.int64)
# sentence crops: a boundary is sentence-final punctuation plus a space; the crop's pause on
# each side is at most CROP_EDGE_MS and at least CROP_MIN_PAUSE_MS (else words merge: no cut)
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
CROP_EDGE_MS = 300.0
CROP_MIN_PAUSE_MS = 80.0
Key = int | tuple[int, bool] | tuple[int, bool, bool]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_stats(prepared_dir: str | Path) -> Stats:
    return Stats.from_dict(json.loads((Path(prepared_dir) / STATS).read_text(encoding="utf-8")))


def stale_signature(manifest: dict[str, Any], cfg: Config) -> list[str]:
    """Mismatches of the dataset's acoustic fingerprint with the config and features code.

    ``manifest['signature']['acoustic']`` (see ``prepare._signature``; the old single-dict
    format is converted by ``prepare._upgrade_signature``) is checked against the training
    config's F0 method and range and against ``features.acoustic_constants()``, the version and
    constants of the features code. Sample rate and hop are checked strictly in
    ``SpeechDataset``; dataset revision and edge margin are data preparation's concern. A
    dataset without a fingerprint (built by hand) is not checked.
    """
    from .prepare import _upgrade_signature  # prepare imports this module

    acoustic = (_upgrade_signature(manifest.get("signature")) or {}).get("acoustic") or {}
    if not acoustic:
        return []
    audio = cfg.audio
    expected: dict[str, Any] = {
        "f0": [cfg.data.f0_method, audio.f0_min, audio.f0_max, audio.mel_fft],
        **acoustic_constants(),
    }
    found = []
    for key, value in expected.items():
        if key not in acoustic:
            continue
        stored = acoustic[key]
        if (list(stored) if isinstance(stored, list | tuple) else stored) != value:
            found.append(f"{key}: dataset {stored!r}, now {value!r}")
    return found


def align_stats(stats: Stats, speakers: Sequence[str]) -> Stats:
    """Reorder ``Stats`` speakers to the model's order: batch speaker indices are shared."""
    if tuple(stats.speakers) == tuple(speakers):
        return stats
    missing = [name for name in speakers if name not in stats.speakers]
    if missing:
        raise ValueError(f"stats.json has no speakers {missing}; has {list(stats.speakers)}")
    order = [stats.speakers.index(name) for name in speakers]
    return replace(
        stats,
        speakers=tuple(speakers),
        f0_ref_hz=tuple(stats.f0_ref_hz[i] for i in order),
        control_mean=tuple(stats.control_mean[i] for i in order),
        control_std=tuple(stats.control_std[i] for i in order),
    )


def _subset_hours(
    rows: list[dict[str, Any]], hours: float, frame_rate: float
) -> list[dict[str, Any]]:
    """Stable subset of rows of at most ``hours`` hours: by id hash, no RNG."""
    order = sorted(rows, key=lambda row: (zlib.crc32(str(row["id"]).encode()), str(row["id"])))
    budget, taken, out = hours * 3600.0 * frame_rate, 0.0, []
    for row in order:
        if taken >= budget:
            break
        out.append(row)
        taken += float(row["frames"])
    return out


def row_language(model: ModelConfig, row: Mapping[str, Any]) -> str:
    """Language the text of ``row`` is encoded in: its ``lang`` label if that is a rule-based
    language of the model, otherwise ``model.language``. Labels of the core language and of a
    language that mixes with it within a phrase (Kazakh) leave the choice to the frontend, which
    makes it word by word."""
    label = str(row.get("lang") or "")
    if label not in model.languages:
        return model.language
    language = languages.get(label)
    return "auto" if language is languages.core() or language.segment is not None else label


def sentence_rows(row: dict[str, Any], cfg: Config) -> list[dict[str, Any]]:
    """Crop rows for short sentences of clip ``row`` (``data.sentence_crops`` words or fewer).

    Sentences are encoded by the frontend in order, each separately, exactly as synthesis will
    see them. The sounding part of a sentence (its tokens without ``<bos>``/``<eos>`` and
    without the silent tail) must appear in the clip tokens right after the silent tokens in
    place of the previous one; the clip may carry different punctuation between sentences
    (inside a phrase the frontend puts a comma). The first mismatch stops parsing: further
    boundaries are unknown. The crop's leading pause is the end of the recording's pause before
    the sentence, the trailing one the start of the pause after it; both are at most
    ``CROP_EDGE_MS`` and at least ``CROP_MIN_PAUSE_MS`` (otherwise speech is merged: no cut;
    the first sentence's leading pause is the clip's ``<bos>``). A single-sentence clip gives no
    crops.
    """
    parts = [part for part in _SENTENCE.split(str(row["text"]).strip()) if part]
    if len(parts) < 2:
        return []
    short = [len(part.replace("+", "").split()) <= cfg.data.sentence_crops for part in parts]
    if not any(short):
        return []
    last = max(number for number, flag in enumerate(short) if flag)
    ids, dur = list(row["ids"]), np.asarray(row["dur"], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(dur)])
    rate = cfg.audio.frame_rate
    cap = int(round(CROP_EDGE_MS * rate / 1000.0))
    least = int(round(CROP_MIN_PAUSE_MS * rate / 1000.0))
    out: list[dict[str, Any]] = []
    cursor = 0
    for number, part in enumerate(parts[: last + 1]):
        try:
            utt = encode(
                part,
                stressed=row.get("stressed", True),
                max_cand=cfg.model.max_cand,
                language=row_language(cfg.model, row),
                languages=cfg.model.languages,
            )
        except ValueError:
            return out
        body = utt.ids[1:-1].tolist()
        core = len(body)
        while core > 0 and body[core - 1] in PAUSABLE_IDS:
            core -= 1
        before = cursor
        while cursor < len(ids) and ids[cursor] in PAUSABLE_IDS:
            cursor += 1
        at, tail = cursor, cursor + core
        if core == 0 or ids[at:tail] != body[:core]:
            return out  # clip text and tokens are out of sync
        after = tail
        while after < len(ids) and ids[after] in PAUSABLE_IDS:
            after += 1
        cursor = tail  # the pause after is the next one's leading pause
        if not short[number]:
            continue
        gap_before = int(starts[at] - starts[before])
        gap_after = int(starts[after] - starts[tail])
        if (number > 0 and gap_before < least) or gap_after < least:
            continue
        lead, trail = min(gap_before, cap), min(gap_after, cap)
        # the trailing pause goes to the sentence's first silent end token (usually punctuation),
        # otherwise <eos>; other silent tail tokens and <eos> get zero
        rest = len(body) - core
        new_dur = [lead, *dur[at:tail].tolist(), trail] + [0] * rest
        frames = int(sum(new_dur))
        if len(new_dur) != len(utt.ids) or frames < cfg.data.min_frames:
            continue
        lo = int(starts[at]) - lead
        out.append(
            {
                **row,
                "id": f"{row['id']}#s{number}",
                "text": part,
                "text_plain": part.replace("+", ""),
                "ids": utt.ids.tolist(),
                "dur": new_dur,
                "frames": frames,
                "crop": [lo, lo + frames],
                "rel": "",
            }
        )
    return out


def _edges(
    ids: IntArray, dur: IntArray, arrays: dict[str, np.ndarray], cfg: Config
) -> tuple[IntArray, dict[str, np.ndarray]]:
    """Fit the leading (``<bos>``) and trailing pause to ``data.edge_min_ms..edge_max_ms``.

    A short pause is padded with digital silence (wave 0, F0 0, unvoiced, energy at the floor),
    a long one is trimmed. The trailing pause is the silent tokens at the end; the first of them
    (punctuation) is changed, and it also receives the padding.
    """
    data, audio = cfg.data, cfg.audio
    low = int(round(data.edge_min_ms * audio.frame_rate / 1000.0))
    high = int(round(data.edge_max_ms * audio.frame_rate / 1000.0)) if data.edge_max_ms else 0
    if not low and not high:
        return dur, arrays
    dur = dur.copy()
    tail = len(ids)
    while tail > 1 and int(ids[tail - 1]) in PAUSABLE_IDS:
        tail -= 1
    if tail == len(ids) or tail == 0:
        return dur, arrays  # no trailing pauses (hand-built dataset): leave as is
    lead_now, trail_now = int(dur[0]), int(dur[tail:].sum())
    head_pad = max(low - lead_now, 0)
    head_cut = max(lead_now - high, 0) if high else 0
    tail_pad = max(low - trail_now, 0)
    tail_cut = max(trail_now - high, 0) if high else 0
    if not (head_pad or head_cut or tail_pad or tail_cut):
        return dur, arrays
    dur[0] += head_pad - head_cut
    # trim the tail from the end: first from the last tokens (<eos>), then from punctuation
    left = tail_cut
    for token in range(len(ids) - 1, tail - 1, -1):
        take = min(left, int(dur[token]))
        dur[token] -= take
        left -= take
    dur[tail] += tail_pad
    hop = audio.hop
    silence = {"wave": 0, "f0_hz": 0.0, "voiced": 0, "energy": float(np.log(LOG_FLOOR))}
    out: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        step = hop if key == "wave" else 1
        trimmed = value[head_cut * step : len(value) - tail_cut * step]
        out[key] = np.concatenate(
            [
                np.full(head_pad * step, silence[key], dtype=value.dtype),
                trimmed,
                np.full(tail_pad * step, silence[key], dtype=value.dtype),
            ]
        )
    return dur, out


def pause_classes(
    ids: IntArray, dur: IntArray, frame_rate: float, thresholds_ms: Sequence[float]
) -> IntArray:
    """Pause class of silent tokens from aligned frames.

    1: no pause (0 frames), 2: shorter than ``thresholds_ms[0]``, 3: up to ``thresholds_ms[1]``,
    4: longer; 0 for sounding tokens. Class 0 ("unknown") is never derived from audio: synthesis
    sees it, where there are no classes (see ``symbols.N_PAUSE_CLASSES``).
    """
    ms = np.asarray(dur, dtype=np.float64) * 1000.0 / frame_rate
    classes = 1 + (ms > 0).astype(np.int64) + (ms >= thresholds_ms[0]) + (ms >= thresholds_ms[1])
    return np.where(np.isin(ids, _PAUSABLE), classes, 0).astype(np.int64)


class SpeechDataset(Dataset[dict[str, Any]]):
    """A split of one or more prepared datasets.

    ``dirs`` defaults to ``data.prepared_dir`` and ``data.extra_prepared``. ``Stats`` come from
    the first dataset (or are passed explicitly, e.g., from a checkpoint) and are shared by all:
    additional datasets must have the same speakers. An additional dataset may lack the split,
    in which case it simply does not take part.

    ``repeat`` is how many times each dataset in ``dirs`` is included (by default, for the
    ``train`` split without explicit ``dirs``, 1 for the main one and ``data.extra_repeat`` for
    additional ones, otherwise 1 each). ``rows`` are rows without repeats, ``index[i]`` the row
    of item ``i``, ``lengths`` per item.

    An item is a dict of numpy arrays for one phrase (see ``collate``). ``dataset[i]`` and
    ``dataset[(i, fold_yo)]`` differ only in how the text is encoded for the accentor.
    """

    def __init__(
        self,
        cfg: Config,
        split: str = "train",
        *,
        dirs: Sequence[str | Path] | None = None,
        stats: Stats | None = None,
        cache: bool = False,
        verify: bool | None = None,
        repeat: Sequence[int] | None = None,
    ) -> None:
        self.cfg, self.split = cfg, split
        roots = [Path(p) for p in (dirs or (cfg.data.prepared_dir, *cfg.data.extra_prepared))]
        if dirs is None and split != "train" and cfg.data.replay:
            roots = roots[:1]  # replay: base pool is for training only, evaluation uses the voice
        if repeat is None:
            extra = cfg.data.extra_repeat if dirs is None and split == "train" else ()
            repeat = [1, *extra]
        if len(repeat) > len(roots) or any(int(n) < 1 for n in repeat):
            raise ValueError(
                f"dataset repeats {list(repeat)}: at most {len(roots)} numbers, each >= 1"
            )
        counts = [int(n) for n in repeat] + [1] * (len(roots) - len(repeat))
        self.stats = align_stats(stats or load_stats(roots[0]), cfg.model.speakers)
        self.rows: list[dict[str, Any]] = []
        self.roots: list[Path] = []
        self.index: list[int] = []
        # row passes of each dataset per epoch: (directory, rows, repeat)
        self.passes: list[tuple[str, int, int]] = []
        # items of the main dataset (first in ``index``; the rest is the replay pool) and crops
        self.fixed = 0
        self.crops = 0
        languages = cfg.model.languages
        current_full = fingerprint_full(languages)
        for number, root in enumerate(roots):
            manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
            audio = manifest["audio"]
            if (audio["sample_rate"], audio["hop"]) != (cfg.audio.sample_rate, cfg.audio.hop):
                raise ValueError(
                    f"{root}: dataset was prepared with a different sample rate or hop"
                )
            stale = stale_signature(manifest, cfg)
            if stale:
                warnings.warn(
                    f"{root}: features were prepared with other settings ({'; '.join(stale)}); "
                    "rebuild the dataset: vocula-prepare --force",
                    stacklevel=2,
                )
            path = root / f"{split}.jsonl"
            if not path.exists():
                if number == 0:
                    raise FileNotFoundError(f"no split {split!r} in {root}")
                continue
            rows = read_jsonl(path)
            # A fingerprint mismatch is not an error by itself: check row tokens upfront rather than
            # one by one mid-training. If the token contract differs, check all rows. If it
            # matches but the frontend code differs (``frontend_full``: normalizer,
            # word lists), only unmarked rows (``stressed=False``): the contract covers
            # marked ones.
            drift = not same_frontend(manifest.get("frontend"), languages)
            saved_full = manifest.get("frontend_full")
            code_drift = not drift and saved_full is not None and saved_full != current_full
            unmarked = 0
            seen: set[str] = set()
            for row in rows:
                if row["id"] in seen:
                    raise ValueError(f"{path}: duplicate id {row['id']!r}")
                seen.add(row["id"])
                self._validate(row, path)
                plain = not row.get("stressed", True)
                unmarked += plain
                if (drift or (code_drift and plain)) if verify is None else verify:
                    self._encode(row, False)
            if drift and verify is not False:
                warnings.warn(
                    f"{root}: frontend fingerprint changed after preparation; tokens of all "
                    f"{len(rows)} rows were checked and match",
                    stacklevel=2,
                )
            elif code_drift and unmarked and verify is not False:
                warnings.warn(
                    f"{root}: frontend code changed after preparation (normalizer, dictionaries); "
                    f"tokens of {unmarked} unmarked rows were checked and match",
                    stacklevel=2,
                )
            if number > 0 and split == "train" and cfg.data.replay and cfg.data.replay_hours:
                rows = _subset_hours(rows, cfg.data.replay_hours, cfg.audio.frame_rate)
            if split == "train" and cfg.data.sentence_crops:
                crops = [crop for row in rows for crop in sentence_rows(row, cfg)]
                for crop in crops:
                    self._validate(crop, path)
                rows = rows + crops
                self.crops += len(crops)
            first = len(self.rows)
            self.rows += rows
            self.roots += [root] * len(rows)
            self.index += list(range(first, len(self.rows))) * counts[number]
            self.passes.append((str(root), len(rows), counts[number]))
            if number == 0:
                self.fixed = len(self.index)
        if not self.rows:
            raise ValueError(f"split {split!r} is empty")
        self.lengths: list[int] = [int(self.rows[row]["frames"]) for row in self.index]
        self._cache: dict[int, dict[str, Any]] | None = {} if cache else None
        self._texts: dict[tuple[int, bool], Utterance] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.index)

    def preload(self, workers: int | None = None) -> int:
        """Build everything except the «ё» substitution into memory with a thread pool; return
        the row count.

        Enables the cache if it was off. Text encoding (with token checks) and feature reading
        happen once per row; ``extra_repeat`` repeats take no extra memory. «е» instead of «ё»
        is pre-encoded only for rows with «ё» and when ``train.yo_fold_p > 0``.
        """
        from concurrent.futures import ThreadPoolExecutor

        if self._cache is None:
            self._cache = {}
        if self._texts is None:
            self._texts = {}
        fold = self.cfg.train.yo_fold_p > 0.0

        def load(row: int) -> None:
            utt = self._utterance(row, False)
            if fold and "ё" in self.rows[row]["text"].lower():
                self._utterance(row, True)
            if self._cache is not None and row not in self._cache:
                self._cache[row] = self._targets(row, utt)

        # the first row runs in this thread: lazy frontend singletons are created without a race
        load(0)
        count = workers if workers is not None else min(16, os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max(1, count)) as pool:
            list(pool.map(load, range(1, len(self.rows))))
        return len(self.rows)

    def _validate(self, row: dict[str, Any], path: Path) -> None:
        ids, dur, frames = row["ids"], row["dur"], int(row["frames"])
        data = self.cfg.data
        tokens = np.asarray(ids, dtype=np.int64)
        if len(ids) != len(dur) or sum(dur) != frames or min(dur) < 0:
            raise ValueError(f"{path}: durations do not add up to frames, id {row['id']!r}")
        if np.any(np.asarray(dur)[np.isin(tokens, _SPEECH)] < 1):
            raise ValueError(f"{path}: sounding token without frames, id {row['id']!r}")
        if not 0 < len(ids) <= data.max_tokens or not 0 < frames <= data.max_frames:
            raise ValueError(f"{path}: phrase out of length limits, id {row['id']!r}")
        if tokens.min() < 1 or tokens.max() >= self.cfg.model.vocab_size:
            raise ValueError(f"{path}: invalid token, id {row['id']!r}")
        if row["speaker"] not in self.cfg.model.speakers:
            raise ValueError(f"{path}: speaker {row['speaker']!r} is not in model.speakers")

    def _encode(self, row: dict[str, Any], fold_yo: bool) -> Utterance:
        utt = encode(
            row["text"],
            stressed=row.get("stressed", True),
            max_cand=self.cfg.model.max_cand,
            fold_yo=fold_yo,
            language=row_language(self.cfg.model, row),
            languages=self.cfg.model.languages,
        )
        if utt.ids.tolist() != row["ids"]:
            raise ValueError(
                f"frontend gives other tokens than at preparation (id {row['id']!r}); "
                "the dataset must be prepared again"
            )
        return utt

    def _utterance(self, row: int, fold_yo: bool) -> Utterance:
        """Encoding of row ``row`` (with token check), from the cache if enabled."""
        if self._texts is None:
            return self._encode(self.rows[row], fold_yo)
        utt = self._texts.get((row, fold_yo))
        if utt is None:
            utt = self._texts[(row, fold_yo)] = self._encode(self.rows[row], fold_yo)
        return utt

    def text(self, index: int, fold_yo: bool = False, drop_pauses: bool = False) -> Utterance:
        """Encode the text of item ``index``; with ``model.pause_classes``, with pause classes
        from audio.

        Only the ``train`` split gets audio-derived classes, and only without ``drop_pauses``;
        otherwise the frontend classes remain, exactly what synthesis sees ("…" is a long pause,
        the rest unknown). So validation measures them under synthesis conditions, not with an
        audio hint.
        """
        return self._text(self.index[index], fold_yo, drop_pauses)

    def _text(self, index: int, fold_yo: bool, drop_pauses: bool) -> Utterance:
        row = self.rows[index]
        utt = self._utterance(index, fold_yo)
        if self.cfg.model.pause_classes and self.split == "train" and not drop_pauses:
            classes = pause_classes(
                utt.ids,
                np.asarray(row["dur"], dtype=np.int64),
                self.cfg.audio.frame_rate,
                self.cfg.data.pause_class_ms,
            )
            utt = replace(utt, pause_class=classes)
        return utt

    def _targets(self, index: int, utt: Utterance) -> dict[str, Any]:
        """Everything independent of ``fold_yo``: audio, contours, unit targets, controls."""
        row, audio, stats = self.rows[index], self.cfg.audio, self.stats
        stored = load_features(self.roots[index] / row["path"])
        frames = int(row["frames"])
        lo, hi = row.get("crop", (0, frames))
        if row.get("crop") is not None:  # crop: a slice of the source clip's features (copy)
            if stored["f0_hz"].shape[0] < hi or stored["wave"].shape[0] < hi * audio.hop:
                raise ValueError(f"crop outside the clip: {row['id']}")
            stored = {
                key: (
                    value[lo * audio.hop : hi * audio.hop] if key == "wave" else value[lo:hi]
                ).copy()
                for key, value in stored.items()
            }
        if stored["wave"].shape != (frames * audio.hop,) or stored["f0_hz"].shape != (frames,):
            raise ValueError(f"features do not match the dataset row: {row['path']}")
        dur = np.asarray(row["dur"], dtype=np.int64)
        dur, stored = _edges(utt.ids, dur, stored, self.cfg)
        speaker = self.cfg.model.speakers.index(row["speaker"])
        f0, trust = continuous_pitch(stored["f0_hz"], stored["voiced"], stats.f0_ref_hz[speaker])
        energy = stored["energy"].astype(np.float32)
        layout = build_layout(utt, self.cfg.model.plan_unit)
        unit_y, unit_mask, share = unit_targets(layout, dur, f0, trust, energy, stats)
        raw = phrase_controls(layout, utt, dur, f0, trust, energy, audio.frame_rate)
        mean = np.asarray(stats.control_mean[speaker], dtype=np.float32)
        std = np.asarray(stats.control_std[speaker], dtype=np.float32)
        rel = np.zeros(utt.n_words, dtype=np.int64)
        digits = str(row.get("rel", ""))
        if len(digits) == utt.n_words:
            rel[:] = [int(digit) for digit in digits]
        return {
            "id": row["id"],
            "speaker": speaker,
            "pcm": stored["wave"],  # int16: half the cache size of float32
            "dur": dur,
            "f0": f0,
            "f0_trust": trust,
            "energy": energy,
            "unit_y": unit_y,
            "unit_mask": unit_mask,
            "share": share,
            "controls": ((raw - mean) / std).astype(np.float32),
            "rel": rel,
        }

    def __getitem__(self, key: Key) -> dict[str, Any]:
        if isinstance(key, tuple):
            index, fold_yo, drop_pauses = (*key, False)[:3]
        else:
            index, fold_yo, drop_pauses = key, False, False
        row = self.index[int(index)]
        utt = self._text(row, bool(fold_yo), bool(drop_pauses))
        targets = self._cache.get(row) if self._cache is not None else None
        if targets is None:
            targets = self._targets(row, utt)
            if self._cache is not None:
                self._cache[row] = targets
        item = {key: value for key, value in targets.items() if key != "pcm"}
        item["wave"] = pcm_to_float(targets["pcm"])
        item["utt"] = utt
        return item


def _pad(arrays: Sequence[np.ndarray], size: int, dtype: torch.dtype) -> Tensor:
    out = torch.zeros((len(arrays), size, *arrays[0].shape[1:]), dtype=dtype)
    for row, array in enumerate(arrays):
        out[row, : array.shape[0]] = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
    return out


def collate(items: Sequence[dict[str, Any]], cfg: Config) -> dict[str, Any]:
    """Collate items into a batch: all ``BATCH_TEXT_KEYS`` and ``BATCH_AUDIO_KEYS``.

    Beyond the contract: ``id`` (a list of strings) and ``label_rel`` ``long [B,W]``, the
    reliability of each word's stress mark (``REL_CODES``; 0 means no data), so the accentor
    loss can use only verified marks. The text part is built by
    ``vocula.model.text.build_text_batch``, the same function as in synthesis.
    """
    from ..model.text import build_text_batch

    hop = cfg.audio.hop
    batch: dict[str, Any] = build_text_batch(
        [item["utt"] for item in items], [item["speaker"] for item in items], cfg.model.plan_unit
    )
    n_tokens, n_units = batch["ids"].shape[1], batch["unit_nucleus"].shape[1]
    n_frames = [int(item["f0"].shape[0]) for item in items]
    frames = max(n_frames)
    batch["wave"] = _pad([item["wave"] for item in items], frames * hop, torch.float32)
    batch["dur"] = _pad([item["dur"] for item in items], n_tokens, torch.long)
    batch["n_frames"] = torch.tensor(n_frames, dtype=torch.long)
    for key in ("f0", "f0_trust", "energy"):
        batch[key] = _pad([item[key] for item in items], frames, torch.float32)
    unit_y = torch.zeros((len(items), n_units, Y_DIM), dtype=torch.float32)
    unit_mask = torch.zeros_like(unit_y)
    for row, item in enumerate(items):
        count = item["unit_y"].shape[0]
        unit_y[row, :count] = torch.from_numpy(item["unit_y"])
        unit_mask[row, :count] = torch.from_numpy(item["unit_mask"])
    batch["unit_y"], batch["unit_mask"] = unit_y, unit_mask
    batch["share"] = _pad([item["share"] for item in items], n_tokens, torch.float32)
    batch["controls"] = torch.from_numpy(np.stack([item["controls"] for item in items]))
    assert batch["controls"].shape[1] == N_CONTROLS
    batch["label_rel"] = _pad([item["rel"] for item in items], batch["label"].shape[1], torch.long)
    batch["id"] = [item["id"] for item in items]
    return batch


# ============================================================================================
# Sampler
# ============================================================================================


def _pack(
    order: Sequence[int], lengths: Sequence[int], budget: int, max_batch: int
) -> list[list[int]]:
    """Cut indices (by increasing length) into batches: ``phrases × longest <= budget``.

    A batch grows while it has fewer than ``max_batch`` phrases and the next phrase (also the
    longest) fits the budget together with those already taken; a batch's first phrase always
    fits.
    """
    ordered = list(order)
    cuts = [0]
    for position in range(1, len(ordered)):
        taken = position - cuts[-1]
        if taken == max_batch or (taken + 1) * lengths[ordered[position]] > budget:
            cuts.append(position)
    cuts.append(len(ordered))
    return [ordered[a:b] for a, b in zip(cuts, cuts[1:], strict=False) if b > a]


def eval_batches(lengths: Sequence[int], budget: int, max_batch: int) -> list[list[int]]:
    """Deterministic evaluation batches: the whole dataset once, by increasing length."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return _pack(order, lengths, budget, max_batch)


class BucketSampler:
    """Infinite batch sampler under a padded-duration budget.

    An epoch is a permutation of the dataset; it is cut into pools of ``pool`` phrases, each
    pool is sorted by length and split into batches so that ``phrases × longest phrase <=
    budget`` (in frames) and there are at most ``max_batch`` phrases; batch order within a pool
    is random. A phrase longer than the budget forms its own batch. With ``fold_p > 0`` a batch
    is a list of ``(index, fold_yo)`` pairs, with ``drop_p > 0`` of ``(index, fold_yo,
    drop_pauses)`` triples (hide audio-derived pause classes).

    All randomness is derived from ``(seed, epoch, position)``; there is no stateful generator.
    ``state(consumed)`` returns the state right after batch number ``consumed``: a loader with
    worker processes prefetches batches, so the "current" state would run ahead.

    Replay: with ``fixed``, an epoch is the first ``fixed`` items (main dataset) plus ``quota``
    pool items (the rest), taken in a cycle: the pool is reshuffled on every cycle.
    """

    pending: list[list[int]]  # batches of the current pool; yielded from the end

    def __init__(
        self,
        lengths: Sequence[int],
        budget: int,
        max_batch: int,
        seed: int,
        *,
        pool: int = 512,
        fold_p: float = 0.0,
        drop_p: float = 0.0,
        history: int = 1024,
        fixed: int | None = None,
        quota: int = 0,
    ) -> None:
        if not lengths or budget < 1 or max_batch < 1 or pool < 1:
            raise ValueError("empty dataset or non-positive budget / max_batch / pool")
        if fixed is not None and not (0 < fixed < len(lengths) and quota > 0):
            raise ValueError("replay: need 0 < fixed < dataset size and quota > 0")
        self.lengths = [int(length) for length in lengths]
        self.fixed, self.quota = fixed, int(quota)
        self.size = len(self.lengths) if fixed is None else fixed + self.quota
        self.budget, self.max_batch, self.seed = int(budget), int(max_batch), int(seed)
        self.pool, self.fold_p, self.drop_p = int(pool), float(fold_p), float(drop_p)
        self.epoch = self.cursor = self.drawn = 0
        self.pending = []
        self._order: tuple[int, np.ndarray] | None = None
        self._history: deque[dict[str, Any]] = deque([self._snapshot()], maxlen=history)

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, *key])

    def _members(self, epoch: int) -> np.ndarray:
        """Epoch items: the whole dataset, or (replay) the main one plus the next pool chunk."""
        if self.fixed is None:
            return np.arange(len(self.lengths))
        pool = len(self.lengths) - self.fixed
        taken: list[np.ndarray] = []
        position, end = epoch * self.quota, (epoch + 1) * self.quota
        while position < end:
            lap, offset = divmod(position, pool)
            step = min(pool - offset, end - position)
            taken.append(self._rng(4, lap).permutation(pool)[offset : offset + step])
            position += step
        return np.concatenate([np.arange(self.fixed), self.fixed + np.concatenate(taken)])

    def _refill(self) -> None:
        if self.cursor >= self.size:
            self.epoch, self.cursor = self.epoch + 1, 0
        if self._order is None or self._order[0] != self.epoch:
            members = self._members(self.epoch)
            order = members[self._rng(0, self.epoch).permutation(len(members))]
            self._order = (self.epoch, order)
        chunk = self._order[1][self.cursor : self.cursor + self.pool].tolist()
        rng = self._rng(1, self.epoch, self.cursor)
        self.cursor += len(chunk)
        batches = _pack(
            sorted(chunk, key=lambda i: (self.lengths[i], i)),
            self.lengths,
            self.budget,
            self.max_batch,
        )
        self.pending = [batches[i] for i in rng.permutation(len(batches))]

    def _decorate(self, batch: list[int]) -> list[Any]:
        """Batch indices with flags ``fold_yo`` and ``drop_pauses`` (pause classes), or bare."""
        if self.fold_p <= 0.0 and self.drop_p <= 0.0:
            return batch
        columns: list[list[Any]] = [batch]
        columns.append((self._rng(2, self.drawn).random(len(batch)) < self.fold_p).tolist())
        if self.drop_p > 0.0:
            columns.append((self._rng(3, self.drawn).random(len(batch)) < self.drop_p).tolist())
        return list(zip(*columns, strict=True))

    def next(self) -> list[Any]:
        if len(self.pending) == 0:
            self._refill()
        out = self._decorate(self.pending.pop())
        self.drawn += 1
        self._history.append(self._snapshot())
        return out

    def __iter__(self) -> Iterator[list[Any]]:
        while True:
            yield self.next()

    def _snapshot(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "size": len(self.lengths),
            "epoch_size": self.size,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "drawn": self.drawn,
            "pending": [list(batch) for batch in self.pending],
        }

    def state(self, consumed: int | None = None) -> dict[str, Any]:
        """State after ``consumed`` yielded batches (by default, after all yielded ones)."""
        if consumed is None:
            return self._snapshot()
        for snapshot in self._history:
            if snapshot["drawn"] == consumed:
                return {**snapshot, "pending": [list(batch) for batch in snapshot["pending"]]}
        raise ValueError(f"state at batch {consumed} was already evicted from the sampler history")

    def load_state(self, state: Mapping[str, Any]) -> None:
        if state["seed"] != self.seed or state["size"] != len(self.lengths):
            raise ValueError("sampler state was saved with a different seed or dataset")
        if state.get("epoch_size", len(self.lengths)) != self.size:
            raise ValueError("sampler state was saved with a different replay share")
        self.epoch, self.cursor, self.drawn = state["epoch"], state["cursor"], state["drawn"]
        self.pending = [list(batch) for batch in state["pending"]]
        self._history.clear()
        self._history.append(self._snapshot())


def replay_quota(dataset: SpeechDataset, cfg: Config) -> dict[str, int]:
    """Sampler ``fixed`` / ``quota`` arguments for ``data.replay`` (empty: no replay).

    The pool portion per epoch is enough rows of the pool's mean length for its frame share in
    the epoch to be ``replay``; at most the whole pool.
    """
    share = cfg.data.replay
    pool = len(dataset.lengths) - dataset.fixed
    if not share or dataset.split != "train" or pool <= 0:
        return {}
    main = float(sum(dataset.lengths[: dataset.fixed]))
    mean = float(np.mean(dataset.lengths[dataset.fixed :]))
    quota = int(round(main * share / (1.0 - share) / max(mean, 1.0)))
    return {"fixed": dataset.fixed, "quota": max(1, min(quota, pool))}


def make_loader(
    dataset: SpeechDataset,
    cfg: Config,
    *,
    train: bool = True,
    seed: int | None = None,
    num_workers: int | None = None,
) -> DataLoader[dict[str, Any]]:
    """Batch loader over ``SpeechDataset``.

    ``train=True`` is infinite: a ``BucketSampler`` (available as ``loader.batch_sampler``, with
    ``state`` / ``load_state``) with budget ``train.batch_seconds`` and «ё» substitution with
    probability ``train.yo_fold_p`` (and, with ``pause_classes``, hiding of audio-derived pause
    classes with probability ``data.pause_class_drop``). ``train=False`` is one pass over the
    dataset without randomness.
    """
    budget = int(cfg.train.batch_seconds * cfg.audio.frame_rate)
    sampler: Any
    if train:
        sampler = BucketSampler(
            dataset.lengths,
            budget,
            cfg.train.max_batch,
            cfg.train.seed if seed is None else seed,
            fold_p=cfg.train.yo_fold_p,
            drop_p=cfg.data.pause_class_drop if cfg.model.pause_classes else 0.0,
            **replay_quota(dataset, cfg),
        )
    else:
        sampler = eval_batches(dataset.lengths, budget, cfg.train.max_batch)
    workers = cfg.train.num_workers if num_workers is None else num_workers
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=partial(collate, cfg=cfg),
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
