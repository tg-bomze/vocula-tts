"""``vocula-speak``: text → wav, and the ``Synthesizer`` class for code."""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .config import TEXT_PASSES, TEXT_PASSES_HELP, Config
from .export.runtime import (
    FRONTEND_CACHE,
    MAX_TEXT_CHARS,
    FrontendCache,
    check_text_size,
    frontend_key,
    known_languages,
    prefetch,
)
from .frontend import STRESS_MODES, encode, resolve_stress_mode
from .frontend.language import language_modes
from .frontend.userdict import UserDict, resolve
from .homograph.choice import HOMOGRAPHS_HELP, Setting
from .homograph.choice import parse as parse_homographs
from .homograph.choice import use as use_homographs
from .lang.ru import NothingToPronounce
from .markup import FocusTracker, pad_prosody
from .model.text import build_text_batch
from .model.vocula import Vocula
from .textpool import FrontendPool, split_utterances, text_sentences
from .types import CONTROL_NAMES, Utterance
from .units import build_layout

FloatArray = NDArray[np.float32]

PAUSE_SECONDS = 0.1  # silence between sentences on top of what the model draws itself
BATCH_SIZE_CUDA = 16  # utterances per speak() batch on CUDA
BATCH_SIZE_CPU = 4  # on CPU padding costs real FLOPs: value set before rtf.xrt_texts measurements
# default torch threads on CPU: more do not make this small model faster, and with one thread per
# core synthesis slows down tens of times as soon as another program takes a core
CPU_THREADS = 4
MAX_BATCH_TOKENS = 4096  # cap on "utterances × longest one" per batch: memory [B,F,T], [B,F·hop]
ENGINES: tuple[str, ...] = ("eager", "graph")
COMPILE_MODES: tuple[str, ...] = ("off", "dsp", "full")
# what compile_model replaces: (path to the object from the model, method name)
_COMPILED_DSP: tuple[tuple[str, str], ...] = (("renderer", "excitation"), ("renderer", "_shape"))
_COMPILED_FULL: tuple[tuple[str, str], ...] = (
    ("", "_plan_tokens"),
    ("", "_plan_frames"),
    ("", "_render"),
)
_SEED_RANGE = 2**31 - 1
_CONTROL = re.compile(r"^\s*([a-z0-9_]+)\s*(:?=)\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*$")


@dataclass
class Spoken:
    """One synthesized utterance together with what the model decided about it."""

    wave: FloatArray  # [N], N = frames · hop
    utt: Utterance
    dur: NDArray[np.int64]  # [T] frames per token
    f0_hz: FloatArray  # [F] excitation F0
    probs: FloatArray  # [W, K] stress hypothesis probabilities
    controls: FloatArray  # [n_controls] controls in z-units
    seed: int

    @property
    def choice(self) -> NDArray[np.int64]:
        """The chosen stress hypothesis of each word."""
        return self.probs.argmax(-1).astype(np.int64)


def sentence_seed(seed: int, text: str) -> int:
    """Sentence noise seed: global seed + text fingerprint (independent of position in the text)."""
    return (int(seed) + zlib.crc32(text.encode("utf-8"))) % _SEED_RANGE


def parse_controls(spec: str) -> tuple[dict[str, float], dict[str, float]]:
    """Parse ``tempo=+0.5,f0_range:=1`` into ``(values, shifts)`` in z-units.

    ``name=x`` — a shift of the model-predicted control, ``name:=x`` — the value itself.
    """
    values: dict[str, float] = {}
    shifts: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        match = _CONTROL.match(item)
        if match is None or match.group(1) not in CONTROL_NAMES:
            raise ValueError(f"control {item!r}: expected name=±number, names: {CONTROL_NAMES}")
        (values if match.group(2) == ":=" else shifts)[match.group(1)] = float(match.group(3))
    return values, shifts


def join_waves(waves: Sequence[FloatArray], gap_samples: int) -> FloatArray:
    """Join utterances with a silence of ``gap_samples`` samples."""
    gap = np.zeros(max(0, gap_samples), dtype=np.float32)
    parts: list[FloatArray] = []
    for index, wave in enumerate(waves):
        if index and gap.size:
            parts.append(gap)
        parts.append(wave)
    return np.concatenate(parts).astype(np.float32, copy=False)


PIPELINE_FIRST = 32  # first group of the speak pipeline: the GPU starts while the rest is parsed


def _groups(items: Iterable[Utterance], size: int, first: int) -> Iterator[list[Utterance]]:
    """Utterances in groups as they arrive: the first is ``first``, each next one twice as big,
    but no bigger than ``size``."""
    group: list[Utterance] = []
    target = max(1, min(first, size))
    for item in items:
        group.append(item)
        if len(group) >= target:
            yield group
            group = []
            target = min(size, 2 * target)
    if group:
        yield group


def default_batch_size(device: str | torch.device) -> int:
    """Default ``speak()`` batch: ``BATCH_SIZE_CUDA`` on CUDA, otherwise ``BATCH_SIZE_CPU``."""
    return BATCH_SIZE_CUDA if torch.device(device).type == "cuda" else BATCH_SIZE_CPU


def limit_threads(threads: int = 0) -> None:
    """Set the torch threads of a process that only synthesizes: ``threads``, or at most
    ``CPU_THREADS`` if 0. The library never does it itself: the setting is global."""
    torch.set_num_threads(threads if threads > 0 else min(CPU_THREADS, torch.get_num_threads()))


def batch_groups(
    lengths: Sequence[int], batch_size: int, max_batch_tokens: int | None = MAX_BATCH_TOKENS
) -> list[list[int]]:
    """Split utterances into batches: by increasing length (less padding), at most
    ``batch_size`` utterances and at most ``max_batch_tokens`` padded tokens per batch (one
    utterance is always a valid batch). Returns utterance indices."""
    cap = max(1, int(batch_size))
    limit = math.inf if max_batch_tokens is None else max_batch_tokens
    groups: list[list[int]] = []
    for index in sorted(range(len(lengths)), key=lengths.__getitem__):
        # utterances go by increasing length: the new one is the longest in the open batch
        cost = max(1, int(lengths[index]))
        tail = groups[-1] if groups else None
        if tail is not None and len(tail) < cap and (len(tail) + 1) * cost <= limit:
            tail.append(index)
        else:
            groups.append([index])
    return groups


def write_wav_stream(path: str | Path, chunks: Iterable[FloatArray], sample_rate: int) -> int:
    """Write a waveform chunk by chunk to a 16-bit wav; return the sample count.

    On any error (and on interruption) the incomplete file is deleted: a "half-file" with a valid
    header would look like a finished result.
    """
    import soundfile as sf

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    samples = 0
    try:
        with sf.SoundFile(
            str(target), "w", samplerate=sample_rate, channels=1, subtype="PCM_16"
        ) as out:
            for chunk in chunks:
                out.write(np.clip(chunk, -1.0, 1.0))
                samples += len(chunk)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return samples


def compile_model(model: Vocula, mode: str) -> Vocula:
    """``torch.compile`` (Inductor, ``dynamic=True``) of synthesis hot spots; the model is the same.

    Synthesis is long chains of small elementwise operations: each one goes through all memory
    again and pays for a kernel launch. Inductor fuses them into a few kernels (Triton on GPU,
    C++ with OpenMP and vectorization on CPU). Measured (RTX 4090 and Xeon Icelake):
    excitation on GPU 63.6 → 1.0 ms per batch of 256, single-thread CPU synthesis ~1.6× faster.

    * ``"dsp"`` — renderer DSP only: ``Renderer.excitation`` (hash noise and the pulse train over
      all samples) and ``Renderer._shape`` (STFT · gains → iSTFT). Compilation ~10–40 s;
    * ``"full"`` — the three synthesis stages ``_plan_tokens``, ``_plan_frames`` and ``_render``
      in full. Compilation ~1 min on CPU; on GPU with graph-engine buckets, minutes (the on-disk
      Inductor cache shortens a restart);
    * ``"off"`` — nothing.

    Shapes are dynamic: utterances of different lengths do not recompile. Numbers match up to
    rounding: Inductor fuses multiply and add (FMA); at the very pulses (division by a small sine
    in the Dirichlet kernel) a pulse sample may deviate by ~1e-2, the waveform by ~1e-3
    (SNR ~90 dB). Streaming runs the same code as full synthesis and matches it as before.
    Replacement is via instance attributes; ``strip_compiled`` restores the original methods
    (needed before ``copy.deepcopy``: compiled functions are bound to their object).
    CPU requires a C++ compiler (Inductor).

    Recompiling ``full`` takes 40–160 s, and synthesis stalls all that time. Hence the global
    Dynamo settings are changed (``_dynamic_settings``): no "duck" sizing and a larger limit on
    the number of variants. The remaining variants (batch 1 and more, one windowed-attention
    block and more, render chunk branches) must be covered by warmup (``serve``: ``TTS.warm``).
    """
    if mode not in COMPILE_MODES:
        raise ValueError(f"compile {mode!r}; available: {COMPILE_MODES}")
    if mode == "off":
        return model
    _dynamic_settings()
    strip_compiled(model)
    for path, name in _COMPILED_DSP if mode == "dsp" else _COMPILED_FULL:
        owner = getattr(model, path) if path else model
        setattr(owner, name, torch.compile(getattr(owner, name), dynamic=True))
    return model


def _dynamic_settings() -> None:
    """Global Dynamo settings for ``compile_model`` (process-wide).

    * ``use_duck_shape = False``. Otherwise axes equal at the first compilation (the warmup
      utterance has several axes of 64) get one symbol, and the first request where they differ
      triggers a recompilation. On an RTX 4090 that is 5 stalls of 40–160 s in the first
      400 batches.
    * ``recompile_limit`` 8 → 64. Beyond the limit Dynamo silently runs the function uncompiled.
      A stage can have more than 8 variants: batch 1 and more × attention blocks 1 and more ×
      render chunk branches.
    """
    import torch._dynamo.config as dynamo_config
    import torch.fx.experimental._config as fx_config

    fx_config.use_duck_shape = False
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, 64)
    dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, 4096)


def strip_compiled(model: Vocula) -> Vocula:
    """Remove ``compile_model`` replacements: the model has its original methods again."""
    for path, name in (*_COMPILED_DSP, *_COMPILED_FULL):
        owner = getattr(model, path) if path else model
        owner.__dict__.pop(name, None)
    return model


def _numpy(wave: Tensor) -> FloatArray:
    # the clamp is elementwise: it can be applied to chunks, unlike peak normalization
    wave = wave.detach().float().clamp(-1.0, 1.0)
    if wave.is_cuda:
        # pinned host memory (torch's caching allocator): the transfer is many times faster than
        # to ordinary pageable memory (a batch of 256 is ~80 MB of waveform)
        host = torch.empty(wave.shape, dtype=torch.float32, pin_memory=True)
        host.copy_(wave)
        return host.numpy()
    return wave.cpu().numpy().astype(np.float32, copy=False)


class Synthesizer:
    """A checkpoint (``vocula.checkpoint`` directory) or a ready model → speech."""

    def __init__(
        self,
        model: str | Path | Vocula,
        device: str | torch.device = "cpu",
        *,
        allow_frontend_mismatch: bool = False,
        enhance: bool = False,
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        frontend_cache: int = FRONTEND_CACHE,
        engine: str = "eager",
        pitch_smoothing: int | None = None,
        compile: str = "off",
        frontend_workers: int = 0,
        homographs: Setting | None = None,
        text_passes: int | None = None,
    ) -> None:
        """``userdict`` — user dictionary (object, mapping, path; ``None`` — the process
        dictionary); ``homographs`` — read homographs with a model, off by default:
        a language with a published one (``"ru"``) or a model by language (``{"ru": "large"}``,
        ``{"ru": directory or repository}``; ``vocula.homograph.choice``; ``None`` — the
        ``VOCULA_HOMOGRAPHS`` variable, otherwise off);
        ``frontend_cache`` — utterances in the frontend LRU (0 — no cache);
        ``engine`` — ``"eager"`` or ``"graph"`` (``vocula.engine.GraphEngine``: CUDA graphs on
        CUDA); ``pitch_smoothing`` — F0 smoothing window instead of the one saved in the
        checkpoint (``ModelConfig.pitch_smoothing``; ``None`` — as in the checkpoint);
        ``text_passes`` — how many times the text part may read a phrase, 4, 2 or 1: fewer is
        faster (``ModelConfig.text_passes``; ``None`` — as in the checkpoint, usually 4);
        ``compile`` — ``"off"``, ``"dsp"`` or ``"full"`` (``compile_model``; compilation happens
        on the first synthesis). A ready ``Vocula`` model with ``compile`` is changed in place.
        ``frontend_workers`` — frontend processes (``vocula.textpool.FrontendPool``; 0 — parse in
        this process): ``speak`` and ``sentences`` parse the sentences of a long text in
        parallel, and ``speak`` synthesizes ready batches while the next ones are parsed.
        Processes live until ``close``."""
        if engine not in ENGINES:
            raise ValueError(f"engine {engine!r}; available: {ENGINES}")
        if compile not in COMPILE_MODES:
            raise ValueError(f"compile {compile!r}; available: {COMPILE_MODES}")
        self.meta: dict[str, Any] = {}
        self.enhance = bool(enhance)  # soft F0 limit and minimum pauses
        self.userdict: UserDict | None = None if userdict is None else resolve(userdict)
        self.cache = FrontendCache(frontend_cache)
        self.homographs = None if homographs is None else parse_homographs(homographs)
        self.pool: FrontendPool | None = None
        if frontend_workers:  # before the model: see vocula/README.md
            if isinstance(model, Vocula):
                text_language, languages = model.cfg.model.language, model.cfg.model.languages
            else:
                from .checkpoint import text_language as saved_language

                text_language, languages = saved_language(model)
            self.pool = FrontendPool(
                frontend_workers, self.userdict, homographs=self.homographs,
                language=text_language, languages=languages,
            )  # fmt: skip
        if isinstance(model, Vocula):
            self.model = model.to(device).eval()
        else:
            from .checkpoint import load

            self.model, _, _, self.meta = load(
                model, device, allow_frontend_mismatch=allow_frontend_mismatch, deploy=True
            )
        if pitch_smoothing is not None:
            self.model.set_pitch_smoothing(pitch_smoothing)
        if text_passes is not None:
            self.model.set_text_passes(text_passes)
        self.compile = compile
        compile_model(self.model, compile)  # before the engine: its CUDA graphs capture Inductor
        self.cfg: Config = self.model.cfg
        self.device = torch.device(device)
        self.sample_rate: int = self.cfg.audio.sample_rate
        self.hop: int = self.cfg.audio.hop
        self.engine: Any = None
        if engine == "graph":
            from .engine import GraphEngine

            self.engine = GraphEngine(self.model)

    # ----------------------------------------------------------------------------------------
    # text
    # ----------------------------------------------------------------------------------------

    def encode(
        self,
        text: str,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        normalize: bool = True,
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        language: str = "auto",
    ) -> Utterance:
        """Frontend with the model's number of hypotheses. For a model without an accentor,
        the "full" mode places stress with the frontend's external accentor
        (``resolve_stress_mode``). ``language`` — the text language (``"auto"`` — the model's
        ``model.language``, or detect); text in a language the model does not know
        (``model.languages``) is a ``ValueError``.

        ``userdict`` — dictionary for this call (otherwise the synthesizer's dictionary, and
        without it the process dictionary). Repeated utterances come from ``self.cache`` (not
        with a non-empty dictionary).
        """
        words = self.userdict if userdict is None else resolve(userdict)
        mode = resolve_stress_mode(stress_mode, self.cfg.model.smp)
        max_cand = self.cfg.model.max_cand
        language = self.cfg.model.text_language(language)
        key = frontend_key(
            text, stressed=stressed, stress_mode=mode, max_cand=max_cand, normalize=normalize,
            userdict=words, language=language,
        )  # fmt: skip

        def make() -> Utterance:
            with use_homographs(self.homographs):
                utt = encode(
                    text,
                    stressed=stressed,
                    stress_mode=mode,
                    max_cand=max_cand,
                    normalize=normalize,
                    userdict=words,
                    language=language,
                    languages=self.cfg.model.languages,
                )
            return known_languages(utt, self.cfg.model.languages)

        return make() if key is None else self.cache.get(key, make)

    def iter_sentences(
        self,
        text: str,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        language: str = "auto",
    ) -> Iterator[Utterance]:
        """Sentences of the text one by one: the first is ready before the whole text is parsed."""
        sentences = text_sentences(text)
        words = None if userdict is None else resolve(userdict)  # the file is read once

        def encoder(piece: str, normalize: bool) -> Utterance:
            return self.encode(
                piece, stressed=stressed, stress_mode=stress_mode, normalize=normalize,
                userdict=words, language=language,
            )  # fmt: skip

        count = 0
        for sentence in sentences:
            for utt in split_utterances(sentence, not stressed, encoder, self.cfg.data.max_tokens):
                count += 1
                yield utt
        if not count:
            raise NothingToPronounce("nothing to pronounce in the text")

    def _pooled(
        self, text: str, *, stressed: bool, stress_mode: str, language: str = "auto"
    ) -> Iterator[Utterance] | None:
        """Utterances of the text from the frontend process pool, in order, as they become ready;
        ``None`` — there is no pool or only one sentence (nothing to share among processes)."""
        pool = self.pool
        if pool is None:
            return None
        sentences = text_sentences(text)
        if len(sentences) < 2:
            return None
        futures = pool.submit(
            sentences,
            normalize=not stressed,
            stressed=stressed,
            stress_mode=resolve_stress_mode(stress_mode, self.cfg.model.smp),
            max_cand=self.cfg.model.max_cand,
            limit=self.cfg.data.max_tokens,
            language=self.cfg.model.text_language(language),
            languages=self.cfg.model.languages,
        )

        def ordered() -> Iterator[Utterance]:
            count = 0
            for utt in pool.utterances(futures):
                count += 1
                yield known_languages(utt, self.cfg.model.languages)
            if not count:
                raise NothingToPronounce("nothing to pronounce in the text")

        return ordered()

    def close(self) -> None:
        """Stop the frontend processes (if any)."""
        if self.pool is not None:
            self.pool.close()

    def sentences(
        self,
        text: str,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        language: str = "auto",
    ) -> list[Utterance]:
        """Text of any length → utterances of at most ``cfg.data.max_tokens`` tokens (in
        parallel with a frontend pool and no per-call dictionary)."""
        pooled = None
        if userdict is None:
            pooled = self._pooled(
                text, stressed=stressed, stress_mode=stress_mode, language=language
            )
        if pooled is not None:
            return list(pooled)
        return list(
            self.iter_sentences(
                text,
                stressed=stressed,
                stress_mode=stress_mode,
                userdict=userdict,
                language=language,
            )  # fmt: skip
        )

    # ----------------------------------------------------------------------------------------
    # synthesis
    # ----------------------------------------------------------------------------------------

    def speaker_index(self, speaker: str | int) -> int:
        names = self.cfg.model.speakers
        if isinstance(speaker, str):
            if speaker not in names:
                raise ValueError(f"no speaker {speaker!r}; available: {names}")
            return names.index(speaker)
        if not 0 <= int(speaker) < len(names):
            raise ValueError(f"speaker index {speaker} out of range 0..{len(names) - 1}")
        return int(speaker)

    def _batch(self, utts: Sequence[Utterance], speaker: str | int) -> dict[str, Tensor]:
        index = self.speaker_index(speaker)
        batch = build_text_batch(
            utts,
            [index] * len(utts),
            self.cfg.model.plan_unit,
            focus=self.cfg.model.marks_questions,
        )
        return {key: value.to(self.device) for key, value in batch.items()}

    def _options(
        self,
        temperature: float,
        speed: float,
        controls: Mapping[str, float] | None,
        shift: Mapping[str, float] | None,
    ) -> dict[str, Any]:
        if not speed > 0.0:
            raise ValueError("speed must be > 0")

        def vector(values: Mapping[str, float] | None, fill: float) -> Tensor | None:
            if not values:
                return None
            unknown = sorted(set(values) - set(CONTROL_NAMES))
            if unknown:
                raise ValueError(f"unknown controls {unknown}; available: {CONTROL_NAMES}")
            out = torch.full((len(CONTROL_NAMES),), fill)
            for name, value in values.items():
                out[CONTROL_NAMES.index(name)] = float(value)
            return out

        return {
            "temperature": float(temperature),
            "speed": float(speed),
            "controls": vector(controls, float("nan")),  # NaN — keep the predicted value
            "control_shift": vector(shift, 0.0),
            "enhance": self.enhance,
        }

    def _prosody(
        self, rows: Sequence[FloatArray | None] | None, batch: dict[str, Tensor]
    ) -> Tensor | None:
        """Utterance prosody rows ``[U_i, 3]`` → batch tensor ``[B, U, 3]`` (or ``None``)."""
        if rows is None:
            return None
        table = pad_prosody(rows, int(batch["unit_nucleus"].shape[1]))
        return None if table is None else torch.from_numpy(table).to(self.device)

    def focus_rows(self, tracker: FocusTracker, utt: Utterance) -> FloatArray | None:
        """Unit prosody of an utterance from focus markup (``None`` — no focus in it)."""
        if not tracker.active:
            return None
        layout = build_layout(utt, self.cfg.model.plan_unit)
        return tracker.prosody(utt, layout.unit_nucleus)

    @torch.inference_mode()
    def synthesize(
        self,
        utts: Sequence[Utterance],
        *,
        seed: int = 0,
        seeds: Sequence[int] | None = None,
        temperature: float = 0.0,
        speed: float = 1.0,
        controls: Mapping[str, float] | None = None,
        shift: Mapping[str, float] | None = None,
        speaker: str | int = 0,
        batch_size: int = 1,
        prosody: Sequence[FloatArray | None] | None = None,
        max_batch_tokens: int | None = MAX_BATCH_TOKENS,
    ) -> list[Spoken]:
        """Synthesis of ready utterances. An utterance's seed is ``seeds[i]`` or
        ``sentence_seed(seed, text)``.

        ``controls`` — control values in z-units, ``shift`` — shifts to the predicted ones.
        ``prosody[i] [U_i, 3]`` — per-word unit prosody of the utterance (``vocula.markup``) or
        ``None``. Seeds are per utterance, so the result does not depend on ``batch_size`` or
        order. A batch is at most ``batch_size`` utterances and ``max_batch_tokens`` padded
        tokens (``batch_groups``); a batch result goes to the host in one transfer.
        """
        if seeds is None:
            seeds = [sentence_seed(seed, utt.text) for utt in utts]
        if len(seeds) != len(utts):
            raise ValueError("seeds and utts differ in length")
        if prosody is not None and len(prosody) != len(utts):
            raise ValueError("prosody and utts differ in length")
        options = self._options(temperature, speed, controls, shift)
        run = self.model.synthesize if self.engine is None else self.engine.synthesize
        if self.engine is not None:
            batch_size = min(max(1, batch_size), self.engine.max_batch)
        groups = batch_groups([len(utt) for utt in utts], batch_size, max_batch_tokens)
        out: list[Spoken | None] = [None] * len(utts)
        for rows in groups:
            batch = self._batch([utts[i] for i in rows], speaker)
            result = run(
                batch,
                seed=torch.tensor([int(seeds[i]) for i in rows], dtype=torch.long),
                prosody=self._prosody(
                    None if prosody is None else [prosody[i] for i in rows], batch
                ),
                **options,
            )
            # one transfer per batch, then numpy slices
            frames = result["n_frames"].tolist()
            # to the host only up to the end of the longest utterance (engine waves are bucket-long)
            wave = _numpy(result["wave"][:, : max(frames, default=0) * self.hop])
            dur = result["dur"].cpu().numpy().astype(np.int64, copy=False)
            f0_hz = result["f0_hz"].float().cpu().numpy()
            probs = result["probs"].float().cpu().numpy()
            values = result["controls"].float().cpu().numpy()
            for b, i in enumerate(rows):
                utt, count = utts[i], int(frames[b])
                out[i] = Spoken(
                    wave=wave[b, : count * self.hop].copy(),
                    utt=utt,
                    dur=dur[b, : len(utt)].copy(),
                    f0_hz=f0_hz[b, :count].copy(),
                    probs=probs[b, : utt.n_words].copy(),
                    controls=values[b].copy(),
                    seed=int(seeds[i]),
                )
        return [item for item in out if item is not None]

    @torch.inference_mode()
    def speak(
        self,
        text: str,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        language: str = "auto",
        seed: int = 0,
        temperature: float = 0.0,
        speed: float = 1.0,
        controls: Mapping[str, float] | None = None,
        shift: Mapping[str, float] | None = None,
        speaker: str | int = 0,
        pause_seconds: float = PAUSE_SECONDS,
        focus: bool = True,
        focus_strength: float = 1.0,
        batch_size: int | None = None,
        max_text_chars: int | None = MAX_TEXT_CHARS,
    ) -> FloatArray:
        """Text of any length → waveform ``float32 [N]`` at ``sample_rate``.

        ``language`` — the text language, as in ``encode`` (``"auto"`` — detect). ``focus`` —
        parse ``^слово`` focus markup with strength ``focus_strength``; text without "^" sounds
        the same as without parsing. ``batch_size`` — utterances per batch (default
        ``default_batch_size``; the sound does not depend on it up to rounding). Text
        longer than ``max_text_chars`` characters is a ``ValueError``: the whole waveform is
        held in memory; use ``stream`` for long texts.
        """
        check_text_size(text, max_text_chars)
        if batch_size is None:
            batch_size = default_batch_size(self.device)
        tracker = FocusTracker(
            text,
            normalize=not stressed,
            strength=focus_strength,
            language=self.cfg.model.text_language(language),
            languages=self.cfg.model.languages,
        )
        source = tracker.text if focus else text
        pooled = self._pooled(source, stressed=stressed, stress_mode=stress_mode, language=language)
        if pooled is None:
            groups: Iterable[list[Utterance]] = [
                self.sentences(
                    source, stressed=stressed, stress_mode=stress_mode, language=language
                )
            ]
        else:  # pipeline: a batch is synthesized while the processes parse the next sentences
            groups = _groups(pooled, max(1, batch_size), PIPELINE_FIRST)
        waves: list[FloatArray] = []
        for utts in groups:
            rows = [self.focus_rows(tracker, utt) for utt in utts] if focus else None
            spoken = self.synthesize(
                utts,
                prosody=rows,
                seed=seed,
                temperature=temperature,
                speed=speed,
                controls=controls,
                shift=shift,
                speaker=speaker,
                batch_size=batch_size,
            )
            waves.extend(item.wave for item in spoken)
        return join_waves(waves, round(pause_seconds * self.sample_rate))

    @torch.inference_mode()
    def stream_utterance(
        self,
        utt: Utterance,
        chunk_frames: int,
        *,
        prosody: FloatArray | None = None,
        seed: int | None = None,
        temperature: float = 0.0,
        speed: float = 1.0,
        controls: Mapping[str, float] | None = None,
        shift: Mapping[str, float] | None = None,
        speaker: str | int = 0,
        chunk_growth: float = 1.0,
        max_chunk_frames: int | None = None,
    ) -> Iterator[FloatArray]:
        """One ready utterance → waveform in chunks, as in ``stream``. ``prosody`` — its unit
        prosody (``focus_rows``); ``seed`` — by default ``sentence_seed(0, utt.text)``."""
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        options = self._options(temperature, speed, controls, shift)
        batch = self._batch([utt], speaker)
        table = self._prosody([prosody], batch)
        number = sentence_seed(0, utt.text) if seed is None else int(seed)
        seeds = torch.tensor([number], dtype=torch.long)
        if self.engine is not None:  # plan and first chunk via graphs (GraphEngine.stream)
            chunks = self.engine.stream(
                batch, chunk_frames, growth=chunk_growth, max_chunk=max_chunk_frames,
                seed=seeds, prosody=table, **options,
            )  # fmt: skip
        else:
            plan = self.model.plan(batch, seed=seeds, prosody=table, **options)
            chunks = self.model.stream(
                plan, chunk_frames, growth=chunk_growth, max_chunk=max_chunk_frames
            )
        for chunk in chunks:
            yield _numpy(chunk[0])

    @torch.inference_mode()
    def stream(
        self,
        text: str,
        chunk_frames: int,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        language: str = "auto",
        seed: int = 0,
        temperature: float = 0.0,
        speed: float = 1.0,
        controls: Mapping[str, float] | None = None,
        shift: Mapping[str, float] | None = None,
        speaker: str | int = 0,
        pause_seconds: float = PAUSE_SECONDS,
        focus: bool = True,
        focus_strength: float = 1.0,
        chunk_growth: float = 1.0,
        max_chunk_frames: int | None = None,
        prefetch_sentences: int = 0,
    ) -> Iterator[FloatArray]:
        """Same as ``speak``, but in chunks of ``chunk_frames`` frames; the joined chunks equal
        ``speak`` up to rounding. An utterance's plan is computed in full before its first chunk.

        ``chunk_growth`` — each next chunk of an utterance is this many times longer, up to
        ``max_chunk_frames`` (1 — all equal); ``prefetch_sentences`` — utterances
        the frontend prepares ahead in a separate thread (0 — off).
        """
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        self._options(temperature, speed, controls, shift)  # errors before the text is parsed
        gap = np.zeros(max(0, round(pause_seconds * self.sample_rate)), dtype=np.float32)
        tracker = FocusTracker(
            text,
            normalize=not stressed,
            strength=focus_strength,
            language=self.cfg.model.text_language(language),
            languages=self.cfg.model.languages,
        )
        source = tracker.text if focus else text
        sentences = self.iter_sentences(
            source, stressed=stressed, stress_mode=stress_mode, language=language
        )
        for index, utt in enumerate(prefetch(sentences, prefetch_sentences)):
            if index and gap.size:
                yield gap
            yield from self.stream_utterance(
                utt,
                chunk_frames,
                prosody=self.focus_rows(tracker, utt) if focus else None,
                seed=sentence_seed(seed, utt.text),
                temperature=temperature,
                speed=speed,
                controls=controls,
                shift=shift,
                speaker=speaker,
                chunk_growth=chunk_growth,
                max_chunk_frames=max_chunk_frames,
            )

    def save_wav_stream(
        self, text: str, path: str | Path, chunk_frames: int = 32, **options: Any
    ) -> int:
        """Synthesize text as a stream straight into a wav (``write_wav_stream``: the file is
        deleted on error); ``options`` — as in ``stream``. Returns the sample count."""
        return write_wav_stream(path, self.stream(text, chunk_frames, **options), self.sample_rate)


def write_wav(path: str | Path, wave: FloatArray, sample_rate: int) -> None:
    """Write a waveform to a 16-bit wav."""
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wave, -1.0, 1.0), sample_rate, subtype="PCM_16")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vocula-speak", description="Vocula: text → wav")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model", help="checkpoint: a directory or a Hugging Face repository owner/name[/dir]"
    )
    source.add_argument(
        "--onnx", metavar="DIR", help="vocula-export export: a directory or a Hub repository"
    )
    parser.add_argument("--text", required=True, help='text; "-" reads standard input')
    parser.add_argument("--output", required=True, help="output wav path")
    parser.add_argument("--stress-mode", choices=STRESS_MODES, default="lite")
    parser.add_argument(
        "--language",
        choices=language_modes(),
        default="auto",
        help="text language (auto: the model's own, or detect among its languages)",
    )
    parser.add_argument(
        "--stressed", action="store_true", help='text is normalized and stress-marked with "+"'
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--controls", default="", help="tempo=+0.5,f0_range=+1 (shift); := sets a value"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stream", type=int, default=0, metavar="CHUNK", help="chunk size in frames"
    )
    parser.add_argument(
        "--chunk-growth", type=float, default=1.0, help="stream chunk growth (1: constant)"
    )
    parser.add_argument("--max-chunk", type=int, default=None, help="limit of a growing chunk")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=0,
        help="phrases the frontend prepares ahead in a thread (stream)",
    )
    parser.add_argument("--speaker", default=None, help="speaker name (default: the first one)")
    parser.add_argument(
        "--pause", type=float, default=PAUSE_SECONDS, help="silence between phrases, s"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="phrases per batch (CUDA 16, CPU 4)"
    )
    parser.add_argument("--engine", choices=ENGINES, default="eager", help="graph: CUDA graphs")
    parser.add_argument(
        "--compile", choices=COMPILE_MODES, default="off", help="torch.compile: dsp or full"
    )
    parser.add_argument(
        "--frontend-workers", type=int, default=0, help="frontend processes (0: in this one)"
    )
    parser.add_argument("--int8", action="store_true", help="quantized graphs (with --onnx)")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help=f"torch or onnxruntime threads (0: at most {CPU_THREADS} for torch)",
    )
    parser.add_argument(
        "--lexicon", default=None, help="pronunciation dictionary (TSV or word=pron+unciation)"
    )
    parser.add_argument(
        "--homographs", default=None, metavar="LANG[=MODEL]", help=HOMOGRAPHS_HELP,
    )  # fmt: skip
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=MAX_TEXT_CHARS,
        help="text length limit without --stream",
    )
    parser.add_argument("--allow-frontend-mismatch", action="store_true")
    parser.add_argument(
        "--enhance", action="store_true", help="soft F0 limit and minimum pauses (off by default)"
    )
    parser.add_argument(
        "--focus-strength", type=float, default=1.0, help="strength of ^word focus (0: none)"
    )
    parser.add_argument("--no-focus", action="store_true", help='do not parse "^" markup')
    parser.add_argument(
        "--pitch-smoothing",
        type=int,
        default=None,
        metavar="N",
        help="F0 smoothing over N frames (0: off, odd 3–31; default: from the checkpoint)",
    )
    parser.add_argument("--text-passes", type=int, choices=TEXT_PASSES, help=TEXT_PASSES_HELP)
    args = parser.parse_args(argv)
    try:
        parse_homographs(args.homographs)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    from .hub import resolve_source

    try:
        directory = resolve_source(args.model if args.onnx is None else args.onnx)
    except FileNotFoundError as error:
        parser.error(str(error))

    text = sys.stdin.read() if args.text == "-" else args.text
    values, shifts = parse_controls(args.controls)
    lexicon = None if args.lexicon is None else UserDict.load(args.lexicon)
    options: dict[str, Any] = {
        "stressed": args.stressed,
        "stress_mode": args.stress_mode,
        "language": args.language,
        "seed": args.seed,
        "temperature": args.temperature,
        "speed": args.speed,
        "controls": values,
        "shift": shifts,
        "speaker": 0 if args.speaker is None else args.speaker,
        "pause_seconds": args.pause,
        "focus": not args.no_focus,
        "focus_strength": args.focus_strength,
    }
    stream_options = {
        "chunk_growth": args.chunk_growth,
        "max_chunk_frames": args.max_chunk,
        "prefetch_sentences": args.prefetch,
    }
    synth: Any
    if args.onnx is not None:
        if args.compile != "off":
            parser.error("--compile works only with --model (torch)")
        from .export.runtime import OnnxTTS

        synth = OnnxTTS(
            directory,
            int8=args.int8,
            threads=args.threads,
            userdict=lexicon,
            homographs=args.homographs,
            check_frontend=not args.allow_frontend_mismatch,
        )
        if args.enhance != synth.enhance:
            state = "on" if synth.enhance else "off"
            print(f"enhance is {state} in the export (vocula-export --enhance); "
                  "--enhance has no effect", file=sys.stderr)  # fmt: skip
        if args.pitch_smoothing is not None:
            print("F0 smoothing is baked into the export (vocula-export --pitch-smoothing); "
                  "--pitch-smoothing has no effect", file=sys.stderr)  # fmt: skip
        if args.text_passes is not None:
            print("text passes are baked into the export (vocula-export --text-passes); "
                  "--text-passes has no effect", file=sys.stderr)  # fmt: skip

        def speak(text: str) -> FloatArray:
            return synth.synthesize(text, max_text_chars=args.max_text_chars, **options)

        def stream(text: str) -> Iterator[FloatArray]:
            return synth.stream(text, args.stream, **stream_options, **options)
    else:
        if args.int8:
            parser.error("--int8 works only with --onnx")
        limit_threads(args.threads)
        synth = Synthesizer(
            directory,
            args.device,
            allow_frontend_mismatch=args.allow_frontend_mismatch,
            enhance=args.enhance,
            userdict=lexicon,
            engine=args.engine,
            pitch_smoothing=args.pitch_smoothing,
            compile=args.compile,
            frontend_workers=args.frontend_workers,
            homographs=args.homographs,
            text_passes=args.text_passes,
        )

        def speak(text: str) -> FloatArray:
            return synth.speak(
                text, batch_size=args.batch_size, max_text_chars=args.max_text_chars, **options
            )

        def stream(text: str) -> Iterator[FloatArray]:
            return synth.stream(text, args.stream, **stream_options, **options)

    started = time.perf_counter()
    first: list[float] = []
    if args.stream > 0:

        def timed(chunks: Iterable[FloatArray]) -> Iterator[FloatArray]:
            for chunk in chunks:
                if not first:
                    first.append(time.perf_counter() - started)
                yield chunk

        samples = write_wav_stream(args.output, timed(stream(text)), synth.sample_rate)
    else:
        wave = speak(text)
        write_wav(args.output, wave, synth.sample_rate)
        samples = len(wave)
    elapsed = time.perf_counter() - started
    seconds = samples / synth.sample_rate
    note = f", first audio after {first[0] * 1000.0:.0f} ms" if first else ""
    print(
        f"{args.output}: {seconds:.2f} s of audio in {elapsed:.2f} s "
        f"(RTF {elapsed / max(seconds, 1e-9):.3f}{note})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
