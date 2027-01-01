"""Reference runtime for an exported model: numpy and onnxruntime only, no torch."""

from __future__ import annotations

import copy
import json
import math
import threading
import zlib
from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..frontend.focus import question_mark
from ..homograph.choice import Setting
from ..homograph.choice import parse as parse_homographs
from ..homograph.choice import use as use_homographs
from ..symbols import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    PAUSABLE_IDS,
    SENT_TYPES,
    SP_ID,
    SPEECH_IDS,
    VOWEL_IDS,
)
from ..types import SRC_DICT_FIRST, Y_DIM, Utterance

if TYPE_CHECKING:
    from ..frontend.userdict import UserDict

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

FORMAT = 1
META_FILE = "vocula.json"
LEGACY_META_FILE = "tsss.json"  # exports made before the rename to Vocula
PLAN_FILE = "plan.onnx"
QUESTION_FILE = "plan-question.onnx"  # the plan of yes/no questions with a raised end
RENDER_FILE = "render.onnx"
PLAN_INT8_FILE = "plan.int8.onnx"
RENDER_INT8_FILE = "render.int8.onnx"
PAUSE_SECONDS = 0.1  # silence between sentences, as in vocula.infer
MAX_TEXT_CHARS = 50_000  # ≈ 1 h of speech; full synthesis holds the wave in memory
FRONTEND_CACHE = 4096  # phrases in the frontend LRU; 0 disables the cache
MAX_CHUNK_FRAMES = 256  # default cap on a growing chunk, ≈ 2.7 s

# Excitation constants: a copy of vocula.model.renderer (a test checks them against it).
BAND_LIMIT = 0.47
JITTER_DEPTH = 0.01
CREAK_DEPTH = 0.2
NOISE_AM_MAX = 0.5
FIX_BITS = 40
STREAM_NOISE, STREAM_JITTER, STREAM_CREAK, STREAM_PLANNER = 0, 1, 2, 3
_MASK32 = 0xFFFFFFFF
_SEED_RANGE = 2**31 - 1
_YES_NO = SENT_TYPES.index("yn_question")

_SPEECH = np.array(sorted(SPEECH_IDS), dtype=np.int64)
_VOWELS = np.array(sorted(VOWEL_IDS), dtype=np.int64)
_PUNCT = np.array(sorted(PAUSABLE_IDS - {BOS_ID, EOS_ID, SP_ID}), dtype=np.int64)
# Padding for empty axes (a phrase without words), as in build_text_batch.
_FILL: dict[str, int] = {
    "ids": PAD_ID,
    "var_ids": PAD_ID,
    "word": -1,
    "cand_char": -1,
    "char_word": -1,
    "label": -1,
    "unit_nucleus": -1,
    "unit_word": -1,
}
_UTT_KEYS: tuple[str, ...] = (
    "ids", "stress", "word", "word_pos", "punct_prev", "punct_next", "pause_class", "var_ids",
    "var_stress", "n_cand", "given", "cand_char", "cand_yo", "chars", "char_word",
)  # fmt: skip


# ============================================================================================
# Text → "plan" graph inputs
# ============================================================================================


def _row(values: Any, fill: int) -> IntArray:
    """Phrase array → ``int64 [1, max(L, 1), ...]``; an empty axis gets one padding row."""
    array = np.asarray(values, dtype=np.int64)
    if array.shape[0] == 0:
        array = np.full((1, *array.shape[1:]), fill, dtype=np.int64)
    return array[None]


def unit_layout(utt: Utterance, kind: str) -> dict[str, IntArray]:
    """Prosody-unit layout over tokens: a torch-free copy of ``vocula.units.build_layout``.

    A unit is a run of consecutive sounding tokens of one syllable (``"syllable"``) or a single
    sounding token (``"phoneme"``); pause frames are carried by the first punctuation mark in a
    run of silent tokens, or by the run's first token if it has no punctuation. Arrays are
    ``[T]`` and ``[U]`` without a batch axis.
    """
    if kind not in ("syllable", "phoneme"):
        raise ValueError(f"unit kind: {kind!r}")
    ids = np.asarray(utt.ids, dtype=np.int64)
    n_tok = ids.shape[0]
    pos = np.arange(n_tok)
    speech = np.isin(ids, _SPEECH)
    if kind == "phoneme":
        start = speech.copy()
    else:
        syll = np.asarray(utt.syll, dtype=np.int64)
        prev_speech = np.concatenate([[False], speech[:-1]])
        prev_syll = np.concatenate([[-1], syll[:-1]])
        start = speech & (~prev_speech | (syll != prev_syll) | (syll < 0))
    before = np.cumsum(start)
    n_units = int(start.sum())
    tok_unit = np.where(speech, before - 1, -1).astype(np.int64)

    first = np.flatnonzero(start)
    last = np.zeros(n_units, dtype=np.int64)
    np.maximum.at(last, tok_unit[speech], pos[speech])
    score = 2 * (np.asarray(utt.nucleus) > 0) + np.isin(ids, _VOWELS)
    unit_nucleus = np.zeros(n_units, dtype=np.int64)
    for u in range(n_units):
        s = score[first[u] : last[u] + 1]
        unit_nucleus[u] = first[u] + (int(np.argmax(s)) if s.max() > 0 else len(s) // 2)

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
    punct = gap & np.isin(ids, _PUNCT)
    first_punct = np.full(n_runs, n_tok, dtype=np.int64)
    np.minimum.at(first_punct, run[punct], pos[punct])
    carrier = np.zeros(n_tok, dtype=np.int64)
    carrier[np.where(first_punct < n_tok, first_punct, first_any)] = 1
    return {
        "tok_unit": tok_unit,
        "unit_nucleus": unit_nucleus,
        "unit_word": np.asarray(utt.word, dtype=np.int64)[unit_nucleus],
        "gap_unit": gap_unit,
        "gap_side": gap_side,
        "carrier": carrier,
    }


def text_feeds(
    utt: Utterance, speaker: int = 0, kind: str = "syllable", *, focus: bool = False
) -> dict[str, IntArray]:
    """Phrase → text inputs of the "plan" graph, all ``int64`` with batch axis 1.

    Same keys and values as ``vocula.model.text.build_text_batch`` for a one-phrase batch;
    there are no lengths (``n_tokens`` etc.): the graph takes them from shapes. An unreliable
    homograph label (``SRC_DICT_FIRST``) becomes -1, ``given`` is 0/1. ``focus=True`` finds the
    word a question asks about.
    """
    feeds = {key: _row(getattr(utt, key), _FILL.get(key, 0)) for key in _UTT_KEYS}
    feeds["label"] = _row(np.where(utt.label_source == SRC_DICT_FIRST, -1, utt.label), -1)
    for key, values in unit_layout(utt, kind).items():
        feeds[key] = _row(values, _FILL.get(key, 0))
    feeds["sent_type"] = np.array([int(utt.sent_type)], dtype=np.int64)
    feeds["focus"] = np.array([question_mark(utt) if focus else -1], dtype=np.int64)
    feeds["speaker"] = np.array([int(speaker)], dtype=np.int64)
    return feeds


def _needs_rise(feeds: Mapping[str, NDArray[Any]]) -> bool:
    """A yes/no question without a focus word (``vocula.model.question.needs_rise``)."""
    if int(feeds["sent_type"][0]) != _YES_NO:
        return False
    return "focus" not in feeds or int(feeds["focus"][0]) < 0


def sentence_seed(seed: int, text: str) -> int:
    """Sentence seed: global seed + text hash (as in ``vocula.infer.sentence_seed``)."""
    return (int(seed) + zlib.crc32(text.encode("utf-8"))) % _SEED_RANGE


# ============================================================================================
# Shared synthesis helpers: frontend cache, chunks, prefetch
# ============================================================================================

_T = TypeVar("_T")


class FrontendCache:
    """Thread-safe LRU of finished frontend phrases.

    The key is the raw phrase text plus all reading settings; the result is a deep copy of the
    ``Utterance``, so the caller may modify arrays in place without corrupting the cache. Errors
    (``NothingToPronounce`` and others) are not cached. ``size=0`` disables the cache. With a
    non-empty user dictionary nothing is cached at all: the dictionary has no version, so a
    cached result could go stale.
    """

    def __init__(self, size: int = FRONTEND_CACHE) -> None:
        if size < 0:
            raise ValueError("frontend cache size must be >= 0")
        self.size = int(size)
        self.hits = 0
        self.misses = 0
        self._items: OrderedDict[Hashable, Utterance] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def get(self, key: Hashable, make: Callable[[], Utterance]) -> Utterance:
        """The cached phrase, or ``make()`` (whose result is cached)."""
        if self.size <= 0:
            return make()
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
                self.hits += 1
                return copy.deepcopy(found)
        utt = make()
        with self._lock:
            self.misses += 1
            self._items[key] = copy.deepcopy(utt)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return utt


def frontend_key(
    text: str,
    *,
    stressed: bool,
    stress_mode: str,
    max_cand: int,
    normalize: bool,
    userdict: UserDict | None,
    language: str = "auto",
) -> tuple[Any, ...] | None:
    """``FrontendCache`` key, or ``None`` if the phrase must not be cached (a non-empty user
    dictionary applies to unmarked text). ``userdict=None`` means the process dictionary."""
    if not stressed:
        from ..frontend import userdict as _userdict

        words = _userdict.active() if userdict is None else userdict
        if len(words):
            return None
    key = (text, bool(stressed), stress_mode, int(max_cand), bool(normalize))
    return key if language == "auto" else (*key, language)


def known_languages(utt: Utterance, languages: Sequence[str]) -> Utterance:
    """Check that a model with languages ``languages`` knows every token of the phrase;
    otherwise raise ``ValueError`` (text in a language the model was never shown)."""
    from ..symbols import LANGUAGES, inventory

    size = inventory(tuple(languages))
    if int(utt.ids.max(initial=0)) >= size.vocab_size or int(utt.langs.max(initial=0)) >= len(
        size.languages
    ):
        found = sorted({LANGUAGES[int(i)] for i in np.unique(utt.langs)})
        raise ValueError(f"text is in {found}, but the model knows only {list(size.languages)}")
    return utt


def chunk_spans(
    total: int, first: int, growth: float = 1.0, max_chunk: int | None = None
) -> Iterator[tuple[int, int]]:
    """Chunk bounds ``[start, end)`` for a phrase of ``total`` frames.

    The first chunk has ``first`` frames (small, for a fast first sound); each next one is
    ``growth`` times longer, capped at ``max_chunk`` (default ``MAX_CHUNK_FRAMES``, at least
    ``first``). ``growth=1`` makes every chunk ``first`` frames. Each chunk is rendered with
    decoder field margins, so larger chunks are cheaper per frame, and the joined output does
    not depend on the bounds.
    """
    if first < 1:
        raise ValueError("chunk_frames must be >= 1")
    if not growth >= 1.0:
        raise ValueError("chunk_growth must be >= 1")
    cap = max(first, MAX_CHUNK_FRAMES if max_chunk is None else int(max_chunk))
    size, start = int(first), 0
    while start < total:
        end = min(total, start + size)
        yield start, end
        start = end
        if growth > 1.0:
            size = min(cap, max(size + 1, round(size * growth)))


def prefetch(items: Iterable[_T], depth: int = 1) -> Iterator[_T]:
    """Pull ``items`` ``depth`` steps ahead in a separate thread.

    While the consumer synthesizes the current phrase, the frontend prepares the next ones:
    torch and onnxruntime release the GIL. Order and values are unchanged; exceptions surface
    in the consumer at the point where it would have reached that item. ``depth=0`` means no
    thread.
    """
    iterator = iter(items)
    if depth <= 0:
        yield from iterator
        return
    from concurrent.futures import Future, ThreadPoolExecutor

    done = object()

    def step() -> Any:
        return next(iterator, done)

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vocula-frontend")
    pending: deque[Future[Any]] = deque(pool.submit(step) for _ in range(depth))
    try:
        while True:
            item = pending.popleft().result()
            if item is done:
                return
            pending.append(pool.submit(step))
            yield item
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True)


def check_text_size(text: str, limit: int | None) -> None:
    """Raise ``ValueError`` if the text exceeds ``limit`` characters (``None``: no limit)."""
    if limit is not None and isinstance(text, str) and len(text) > limit:
        raise ValueError(
            f"text of {len(text)} characters exceeds the {limit} limit for whole synthesis: "
            "use stream() (vocula-speak --stream) or max_text_chars=None"
        )


# ============================================================================================
# Counter-based generator, planner noise, excitation
# ============================================================================================


def _hash32(x: Any) -> Any:
    """Mix a 32-bit counter, computed in ``uint32`` (multiplication modulo 2³² is the same as
    ``& 0xFFFFFFFF`` after int64 multiplication in ``vocula.model.renderer``). Input: integers
    in ``[0, 2³²)``; output: ``uint32``."""
    x = np.asarray(x).astype(np.uint32)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x21F0AAAD)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x735A2D97)
    x ^= x >> np.uint32(15)
    return x


def _keys(seed: int) -> Any:
    """Phrase stream keys: noise, jitter, creak, planner noise (``uint32``)."""
    return _hash32((np.int64(int(seed)) * 4 + np.arange(4, dtype=np.int64)) & _MASK32)


def _uniform(key: Any, index: Any) -> FloatArray:
    """Uniform noise on ``[-1, 1)`` from a (key, index) pair; 24 bits, exact in float32.
    Index plus key is taken modulo 2³²."""
    bits = _hash32(np.asarray(index).astype(np.uint32) + np.uint32(key)) >> np.uint32(8)
    out = bits.astype(np.float32)
    out *= np.float32(2.0**-23)
    out -= np.float32(1.0)
    return out


def planner_noise(seed: int, n_units: int) -> FloatArray:
    """Standard normal planner noise ``[1, U, Y_DIM]`` (the graph's ``noise`` input).

    Box–Muller over the counter-based generator: a value depends only on the seed and the
    element index, so a host in any language gets the same noise. PyTorch without an external
    generator draws the same noise (``vocula.model.planner.counter_noise``):
    ``Vocula.synthesize`` with ``temperature > 0`` matches the runtime without passing
    ``noise`` by hand.
    """
    key = _keys(seed)[STREAM_PLANNER]
    index = 2 * np.arange(n_units * Y_DIM, dtype=np.int64)
    first = ((_hash32((index + key) & _MASK32) >> 8) + 1).astype(np.float64) * 2.0**-24
    second = (_hash32((index + 1 + key) & _MASK32) >> 8).astype(np.float64) * 2.0**-24
    normal = np.sqrt(-2.0 * np.log(first)) * np.cos(2.0 * math.pi * second)
    return normal.astype(np.float32).reshape(1, n_units, Y_DIM)


class _Upsample:
    """Frames → samples, linear between frame centers, edges hold the edge frame; indices and
    weights are computed once per phrase and serve every contour.

    The float32 operation order matches
    ``F.interpolate(mode="linear", align_corners=False)``: the accumulated pulse phase depends
    on it.
    """

    def __init__(self, frames: int, hop: int) -> None:
        index = np.arange(frames * hop, dtype=np.float32)
        source = np.float32(1.0 / hop) * (index + np.float32(0.5)) - np.float32(0.5)
        source = np.maximum(source, np.float32(0.0))
        self.left = source.astype(np.int64)
        self.right = np.minimum(self.left + 1, frames - 1)
        self.weight = source - self.left.astype(np.float32)
        self.rest = np.float32(1.0) - self.weight

    def __call__(self, x: Any) -> FloatArray:
        x = np.asarray(x, dtype=np.float32)
        out: FloatArray = self.rest * x[self.left]
        out += self.weight * x[self.right]
        return out


def _fixed(inc: FloatArray) -> IntArray:
    """Phase increment as an integer in units of 2⁻⁴⁰ of a period."""
    return np.round(inc * np.float32(2.0**FIX_BITS)).astype(np.int64)


def _accumulate(inc: FloatArray, total: IntArray | None = None) -> tuple[IntArray, FloatArray]:
    """Integer phase in units of 2⁻⁴⁰ of a period → (whole periods, fractional part).
    ``total`` is an already accumulated phase (otherwise the ``cumsum`` of the ``inc`` steps)."""
    if total is None:
        total = np.cumsum(_fixed(inc))
    frac = ((total >> (FIX_BITS - 24)) & 0xFFFFFF).astype(np.float32) * np.float32(2.0**-24)
    return total >> FIX_BITS, frac


def _dirichlet(frac: FloatArray, inc: FloatArray) -> FloatArray:
    """Band-limited unit-power pulse (closed-form Dirichlet kernel)."""
    harmonics = np.maximum(np.float32(BAND_LIMIT) / inc, np.float32(1.0))
    whole = np.floor(harmonics)
    part = harmonics - whole
    theta = np.float32(2.0 * math.pi) * frac
    half = np.sin(np.float32(0.5) * theta)
    near = np.abs(half) < np.float32(1e-4)
    safe = np.where(near, np.float32(1.0), half)
    ratio = np.sin((whole + np.float32(0.5)) * theta) / (np.float32(2.0) * safe)
    core = np.where(near, whole, ratio - np.float32(0.5))
    wave = core + part * np.cos((whole + np.float32(1.0)) * theta)
    return (wave * np.sqrt(np.float32(2.0) / (whole + part * part))).astype(np.float32)


def _pulse_train(
    inc: FloatArray,
    depth: FloatArray | float | None,
    key: Any,
    total: IntArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Pulse train at frequency ``inc`` (periods per sample) with period jitter ``depth``, and
    its phase in periods (0 is the pulse). ``total`` is the accumulated phase (``_accumulate``):
    with it the train can be computed on any subset of samples."""
    count, frac = _accumulate(inc, total)
    if depth is not None:
        depth = np.asarray(depth, dtype=np.float32)
        late = frac >= np.float32(0.5)
        period = count + late
        pos = frac + np.float32(0.5) - late.astype(np.float32)
        # jitter noise changes once per period: hash period indices, not sample indices
        low = int(period.min()) if period.size else 0
        table = _uniform(key, np.arange(low, int(period.max(initial=low)) + 2))
        left = table[period - low]
        slope = table[period + 1 - low] - left
        inc = inc * (np.float32(1.0) + depth * slope)
        frac = frac + depth * (left + slope * pos)
        frac = frac - np.floor(frac)
    return _dirichlet(frac, inc), frac


def excitation(
    f0_hz: FloatArray,
    creak: FloatArray,
    jitter: FloatArray,
    seed: int,
    spec: Mapping[str, Any],
    n_frames: int | None = None,
    noise_am: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Unit-power pulses and noise ``[F·hop]``: ``Renderer.excitation`` for one phrase.

    ``f0_hz``, ``creak``, ``jitter`` are ``[F]`` from the "plan" graph; ``spec`` is the
    ``excitation`` section of ``vocula.json``; beyond ``n_frames`` (default ``F``) all zeros.
    ``noise_am [F]`` is the noise AM depth (a fraction of ``NOISE_AM_MAX``), read only for a
    model with ``spec["noise_am"]``.
    """
    hop, rate = int(spec["hop"]), int(spec["sample_rate"])
    keys = _keys(seed)
    f0_hz = np.asarray(f0_hz, dtype=np.float32)
    upsample = _Upsample(f0_hz.shape[0], hop)  # one set of indices and weights for all contours
    inc = np.clip(upsample(f0_hz), np.float32(spec["f0_low"]), np.float32(spec["f0_high"]))
    inc /= np.float32(rate)
    samples = inc.shape[0]
    depth = None
    if spec["jitter"]:
        amount = np.clip(upsample(jitter), np.float32(0.0), np.float32(1.0))
        depth = np.float32(JITTER_DEPTH) * amount
    pulse, phase = _pulse_train(inc, depth, keys[STREAM_JITTER])
    if spec["creak"]:
        gate = np.clip(upsample(creak), np.float32(0.0), np.float32(1.0))
        gate *= np.float32(0.5 * math.pi)
        # the rough train is needed only where creak is on: with a zero gate the mix is pulse.
        # Its frequency is constant, so the accumulated phase is (i + 1)·step, no cumsum.
        active = np.flatnonzero(gate > np.float32(0.0))
        if active.size:
            slow = np.full(active.size, spec["creak_hz"] / rate, dtype=np.float32)
            total = (active.astype(np.int64) + 1) * _fixed(slow[:1])[0]
            rough, _ = _pulse_train(slow, CREAK_DEPTH, keys[STREAM_CREAK], total)
            g = gate[active]
            pulse[active] = np.cos(g) * pulse[active] + np.sin(g) * rough
    noise = _uniform(keys[STREAM_NOISE], np.arange(samples, dtype=np.uint32))
    noise *= np.float32(math.sqrt(3.0))
    if spec.get("noise_am") and noise_am is not None:
        amount = np.clip(upsample(noise_am), np.float32(0.0), np.float32(1.0))
        depth_am = np.float32(NOISE_AM_MAX) * amount
        swing = np.float32(1.0) + depth_am * np.cos(np.float32(2.0 * math.pi) * phase)
        scale = np.sqrt(np.float32(1.0) + np.float32(0.5) * depth_am * depth_am)
        noise = noise * swing / scale
    if n_frames is not None:
        valid = max(0, int(n_frames) * hop)
        pulse[valid:] = 0.0
        noise[valid:] = 0.0
    return pulse.astype(np.float32, copy=False), noise.astype(np.float32, copy=False)


# ============================================================================================
# Phrase plan and chunk geometry
# ============================================================================================


@dataclass
class OnnxPlan:
    """All the "render" graph needs for any phrase span (like ``vocula.model.vocula.Plan``)."""

    h: FloatArray  # [1,T,enc_dim] encoder states
    c: FloatArray  # [1,ctrl_dim] condition vector
    dur: IntArray  # [1,T] frames per token
    tok_unit: IntArray  # [1,T] token's unit; < 0: the token is silent
    prosody: FloatArray  # [1,F,5] decoder input ([1,F,6] with noise_am)
    pulse: FloatArray  # [F·hop] pulse train
    noise: FloatArray  # [F·hop] noise
    f0_hz: FloatArray  # [F] excitation F0
    unit_y: FloatArray  # [U,7] unit vectors
    probs: FloatArray  # [W,K] stress hypothesis probabilities
    controls: FloatArray  # [n_controls] controls in z-units
    seed: int = 0

    @property
    def frames(self) -> int:
        """F, the number of frames in the phrase."""
        return int(self.prosody.shape[1])


def _segment(source: FloatArray, low: int, high: int) -> FloatArray:
    """Excitation samples ``[low, high)``, zeros beyond the phrase; ``float32 [1, high−low]``."""
    out = np.zeros((1, high - low), dtype=np.float32)
    lo, hi = max(low, 0), min(high, source.shape[0])
    if hi > lo:
        out[0, lo - low : hi - low] = source[lo:hi]
    return out


def render_feeds(
    spec: Mapping[str, Any], plan: OnnxPlan, start: int, end: int
) -> dict[str, NDArray[Any]]:
    """Inputs of the "render" graph for frames ``[start, end)``; ``spec`` is the ``render``
    section of the meta.

    The filter needs parameters for frames ``[start−m, end+m)`` (beyond the phrase edges the
    graph repeats the edge frame itself), and for those the decoder needs input ``[lo, hi)``
    with a ``field`` margin on each side. Filter branches get excitation with headroom for the
    window: sub-frames ``[start·per − reach, end·per + reach]``, plus half a window at each
    edge.
    """
    total, hop = plan.frames, int(spec["hop"])
    if not 0 <= start < end <= total:
        raise ValueError(f"chunk [{start}, {end}) is outside a phrase of {total} frames")
    margin, field = int(spec["margin"]), int(spec["field"])
    lo = max(0, max(0, start - margin) - field)
    hi = min(total, min(total, end + margin) + field)
    feeds: dict[str, NDArray[Any]] = {
        "h": plan.h,
        "c": plan.c,
        "dur": plan.dur,
        "tok_unit": plan.tok_unit,
        "prosody": plan.prosody[:, lo:hi],
        "span": np.array([lo, start, end, total], dtype=np.int64),
    }
    for name, source in (("pulse", plan.pulse), ("noise", plan.noise)):
        size, sub_hop = int(spec[name]["win"]), int(spec[name]["hop"])
        reach = (size // 2 - 1) // sub_hop
        low = (start * (hop // sub_hop) - reach) * sub_hop - size // 2
        high = (end * (hop // sub_hop) + reach) * sub_hop + size // 2
        feeds[name] = _segment(source, low, high)
    return feeds


# ============================================================================================
# Runtime
# ============================================================================================


def read_meta(path: str | Path) -> dict[str, Any]:
    """Read ``vocula.json`` from an export directory and check its format."""
    source = Path(path) / META_FILE
    if not source.is_file() and (Path(path) / LEGACY_META_FILE).is_file():
        source = Path(path) / LEGACY_META_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source}: no export description (vocula-export writes it)")
    meta: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{source}: export format {meta.get('format')!r}, expected {FORMAT}")
    return meta


class OnnxTTS:
    """Export directory (``vocula-export``) → speech via onnxruntime.

    ``int8=True`` uses the quantized graphs (if they were made); ``plan_file``/``render_file``
    pick a specific graph file (this is how the quantization report measures graphs
    separately); ``threads`` is the number of onnxruntime intra-op threads (0 lets it decide;
    inter-op is always one thread, since ORT's sequential mode has no other option); ``spin``
    makes ORT threads spin-wait for work between operators (ORT's default). Here it is off by
    default and threads sleep: otherwise, on small graphs and in a container with a CPU quota
    they waste cores, and streaming render calls the graph in chunks.
    ``userdict`` is the user dictionary (object, mapping or path; ``None`` means the process
    dictionary); ``frontend_cache`` is the number of phrases in the frontend LRU
    (0 disables it); ``homographs`` switches homograph models on: ``"ru"``,
    ``{"ru": "large"}`` (``vocula.homograph.choice``; off by default).
    Frontend fingerprints are checked by ``vocula.frontend.fingerprint.check``:
    a different token contract is an error (a warning with ``check_frontend=False``), different
    frontend code with the same contract is only a warning.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        int8: bool = False,
        threads: int = 0,
        spin: bool = False,
        providers: Sequence[str] | None = None,
        plan_file: str | None = None,
        render_file: str | None = None,
        check_frontend: bool = True,
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        frontend_cache: int = FRONTEND_CACHE,
        homographs: Setting | None = None,
    ) -> None:
        import onnxruntime as ort

        from ..frontend.fingerprint import check
        from ..frontend.userdict import resolve

        self.path = Path(path)
        self.meta = read_meta(self.path)
        check(
            self.meta,
            str(self.path),
            allow_mismatch=not check_frontend,
            hint="check_frontend=False loads it anyway",
        )
        self.userdict: UserDict | None = None if userdict is None else resolve(userdict)
        self.homographs = None if homographs is None else parse_homographs(homographs)
        self.cache = FrontendCache(frontend_cache)
        self.threads = int(threads)
        graphs = self.meta["graphs"]
        if int8:
            if "int8" not in self.meta:
                raise FileNotFoundError(f"{self.path}: no quantized graphs (vocula-export --int8)")
            graphs = self.meta["int8"]["graphs"]
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
        chosen: list[Any] = list(providers or ("CPUExecutionProvider",))
        if "CUDAExecutionProvider" in chosen:
            # onnxruntime-gpu[cuda,cudnn] ships CUDA and cuDNN as Python packages: load them
            # before the session (older versions have no preload_dlls)
            preload = getattr(ort, "preload_dlls", None)
            if preload is not None:
                preload()
            # TF32 (on by default in the CUDA EP) moves the plan by ~1e-3, and the F0 drift
            # shifts the pulse train: the waveform no longer matches CPU and torch
            chosen = [
                ("CUDAExecutionProvider", {"use_tf32": "0"})
                if item == "CUDAExecutionProvider"
                else item
                for item in chosen
            ]

        def session(name: str, override: str | None) -> Any:
            file = self.path / (override or graphs[name]["file"])
            return ort.InferenceSession(str(file), sess_options=options, providers=chosen)

        self._plan = session("plan", plan_file)
        # loaded with the first phrase that needs it; exports without the file have no rise or
        # keep it in the plan graph
        self._question: Any = None
        self._load_question = (lambda: session("question", None)) if "question" in graphs else None
        self._render = session("render", render_file)
        self._plan_inputs = tuple(item.name for item in self._plan.get_inputs())
        self._plan_outputs = tuple(item.name for item in self._plan.get_outputs())
        self._render_inputs = tuple(item.name for item in self._render.get_inputs())
        self.text: dict[str, Any] = self.meta["text"]
        self.sample_rate = int(self.meta["render"]["sample_rate"])
        self.hop = int(self.meta["render"]["hop"])
        prosody = list(self.meta["render"]["prosody"])
        self._creak, self._jitter = prosody.index("creak"), prosody.index("jitter")
        self._noise_am = prosody.index("noise_am") if "noise_am" in prosody else None
        # inference hygiene is baked into the "plan" graph at export
        self.enhance = bool(self.meta.get("enhance", False))

    # ----------------------------------------------------------------------------------------
    # text
    # ----------------------------------------------------------------------------------------

    def speaker_index(self, speaker: str | int) -> int:
        names = list(self.text["speakers"])
        if isinstance(speaker, str):
            if speaker not in names:
                raise ValueError(f"no speaker {speaker!r}; available: {names}")
            return names.index(speaker)
        if not 0 <= int(speaker) < len(names):
            raise ValueError(f"speaker index {speaker} out of range 0..{len(names) - 1}")
        return int(speaker)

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
        """Frontend with the model's number of hypotheses (for a model without an accentor the
        "full" mode uses the frontend's external accentor, as in ``Synthesizer.encode``).
        ``userdict`` is a dictionary for this call (otherwise the runtime's dictionary, and
        without one the process dictionary); ``language`` is the text language (``"auto"``:
        the model's own, or detected, ``frontend.language``). Repeated phrases come from
        ``self.cache``. Text in a language the model does not know raises ``ValueError``."""
        from ..frontend import encode, resolve_stress_mode
        from ..frontend.userdict import resolve

        words = self.userdict if userdict is None else resolve(userdict)
        from ..frontend.fingerprint import languages_of

        mode = resolve_stress_mode(stress_mode, str(self.text.get("smp", "soft")))
        max_cand = int(self.text["max_cand"])
        if language == "auto":
            language = str(self.text.get("language", "auto"))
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
                    languages=languages_of(self.meta),
                )
            return known_languages(utt, languages_of(self.meta))

        return make() if key is None else self.cache.get(key, make)

    def sentences(
        self,
        text: str,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        userdict: UserDict | Mapping[str, str] | str | Path | None = None,
        language: str = "auto",
    ) -> Iterator[Utterance]:
        """Text of any length → phrases of at most ``max_tokens`` tokens, one at a time."""
        from ..frontend.language import split_sentences
        from ..lang.ru import NothingToPronounce
        from ..lang.ru.phrase import ensure_terminal_punctuation, split_clause

        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty text")
        limit = int(self.text["max_tokens"])
        if userdict is not None:
            from ..frontend.userdict import resolve

            userdict = resolve(userdict)  # the file is read once per text

        def pieces(piece: str, normalize: bool) -> Iterator[Utterance]:
            try:
                utt = self.encode(
                    piece, stressed=stressed, stress_mode=stress_mode, normalize=normalize,
                    userdict=userdict, language=language,
                )  # fmt: skip
            except NothingToPronounce:
                return
            # normalization may expand an abbreviation into a sentence end: split again
            parts = split_sentences(utt.text) if normalize else [piece]
            if len(parts) > 1:
                for part in parts:
                    yield from pieces(part, False)
            elif len(utt) <= limit:
                yield utt
            else:
                halves = split_clause(utt.text)
                if not halves:
                    raise ValueError(f"word too long to synthesize: {piece[:40]!r}")
                for part in halves:
                    yield from pieces(part, False)

        count = 0
        for sentence in split_sentences(ensure_terminal_punctuation(text)):
            for utt in pieces(sentence, not stressed):
                count += 1
                yield utt
        if not count:
            raise NothingToPronounce("nothing to pronounce in the text")

    # ----------------------------------------------------------------------------------------
    # plan and render
    # ----------------------------------------------------------------------------------------

    def _vector(self, values: Mapping[str, float] | None, fill: float) -> FloatArray:
        names = list(self.text["controls"])
        out = np.full((1, len(names)), fill, dtype=np.float32)
        for name, value in (values or {}).items():
            if name not in names:
                raise ValueError(f"no control {name!r}; available: {names}")
            out[0, names.index(name)] = float(value)
        return out

    def plan_feeds(
        self,
        utt: Utterance,
        *,
        speaker: str | int = 0,
        seed: int = 0,
        temperature: float = 0.0,
        speed: float = 1.0,
        controls: Mapping[str, float] | None = None,
        shift: Mapping[str, float] | None = None,
        noise: FloatArray | None = None,
        prosody: FloatArray | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Inputs of the "plan" graph for a phrase (only those the graph actually reads).

        ``prosody [U, 3]`` is per-word unit prosody (``vocula.markup.unit_prosody``,
        ``FocusTracker``): duration multiplier, semitones, log-RMS shift; neutral by default.
        A graph from an older export without the ``unit_prosody`` input does not accept it.
        """
        if not speed > 0.0:
            raise ValueError("speed must be > 0")
        feeds: dict[str, NDArray[Any]] = dict(
            text_feeds(
                utt,
                self.speaker_index(speaker),
                self.text["plan_unit"],
                focus="focus" in self._plan_inputs,
            )
        )
        n_units = feeds["unit_nucleus"].shape[1]
        if noise is None:
            # at zero temperature the noise is multiplied by zero: skip the generator
            noise = planner_noise(seed, n_units) if temperature > 0.0 else None
        if noise is None:
            noise = np.zeros((1, n_units, Y_DIM), dtype=np.float32)
        feeds["noise"] = np.asarray(noise, dtype=np.float32).reshape(1, n_units, Y_DIM)
        feeds["temperature"] = np.array(temperature, dtype=np.float32)
        feeds["speed"] = np.array(speed, dtype=np.float32)
        feeds["controls"] = self._vector(controls, float("nan"))  # NaN keeps the predicted value
        feeds["control_shift"] = self._vector(shift, 0.0)
        rows = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (1, n_units, 1))
        if prosody is not None:
            given = np.asarray(prosody, dtype=np.float32).reshape(-1, 3)
            if given.shape[0] != n_units:
                raise ValueError(f"prosody for {given.shape[0]} units, the phrase has {n_units}")
            if "unit_prosody" not in self._plan_inputs:
                raise ValueError(f"{self.path}: the plan graph has no unit_prosody input")
            rows = given[None]
        feeds["unit_prosody"] = rows
        return {name: feeds[name] for name in self._plan_inputs}

    def plan(self, utt: Utterance, *, seed: int = 0, **options: Any) -> OnnxPlan:
        """Phrase → plan: the "plan" graph plus excitation for the whole phrase.

        ``options`` are as in ``plan_feeds``: ``speaker``, ``temperature``, ``speed``,
        ``controls`` (z-unit values keyed by ``CONTROL_NAMES``), ``shift`` (offsets to the
        predicted values), ``noise`` (custom planner noise), ``prosody`` (unit prosody).
        ``seed`` drives planner noise, excitation noise and jitter.
        """
        feeds = self.plan_feeds(utt, seed=seed, **options)
        if (feeds["tok_unit"] < 0).all():
            raise ValueError("the phrase has no sounding tokens")
        graph = self._plan
        if self._load_question is not None and _needs_rise(feeds):
            if self._question is None:
                self._question = self._load_question()
            graph = self._question
        out = dict(zip(self._plan_outputs, graph.run(None, feeds), strict=True))
        prosody: FloatArray = out["prosody"]
        pulse, noise = excitation(
            out["f0_hz"][0],
            prosody[0, :, self._creak],
            prosody[0, :, self._jitter],
            seed,
            self.meta["excitation"],
            n_frames=int(out["dur"].sum()),
            noise_am=None if self._noise_am is None else prosody[0, :, self._noise_am],
        )
        return OnnxPlan(
            h=out["h"],
            c=out["c"],
            dur=out["dur"],
            tok_unit=feeds["tok_unit"],
            prosody=prosody,
            pulse=pulse,
            noise=noise,
            f0_hz=out["f0_hz"][0],
            unit_y=out["unit_y"][0],
            probs=out["probs"][0],
            controls=out["control_values"][0],
            seed=int(seed),
        )

    def render_feeds(self, plan: OnnxPlan, start: int, end: int) -> dict[str, NDArray[Any]]:
        """Inputs of the "render" graph for frames ``[start, end)``."""
        feeds = render_feeds(self.meta["render"], plan, start, end)
        return {name: feeds[name] for name in self._render_inputs}

    def render(self, plan: OnnxPlan, start: int, end: int) -> FloatArray:
        """Frames ``[start, end)`` → waveform ``float32 [(end − start)·hop]``; stateless."""
        wave: FloatArray = self._render.run(["wave"], self.render_feeds(plan, start, end))[0]
        return wave[0]

    def chunks(
        self,
        plan: OnnxPlan,
        chunk_frames: int,
        *,
        growth: float = 1.0,
        max_chunk: int | None = None,
    ) -> Iterator[FloatArray]:
        """Phrase waveform in chunks: the first has ``chunk_frames`` frames, each next is
        ``growth`` times longer up to ``max_chunk`` (``chunk_spans``; ``growth=1``: all equal)."""
        for start, end in chunk_spans(plan.frames, chunk_frames, growth, max_chunk):
            yield self.render(plan, start, end)

    # ----------------------------------------------------------------------------------------
    # text → audio
    # ----------------------------------------------------------------------------------------

    def stream(
        self,
        text: str,
        chunk_frames: int = 32,
        *,
        stressed: bool = False,
        stress_mode: str = "lite",
        language: str = "auto",
        seed: int = 0,
        pause_seconds: float = PAUSE_SECONDS,
        focus: bool = True,
        focus_strength: float = 1.0,
        chunk_growth: float = 1.0,
        max_chunk_frames: int | None = None,
        prefetch_sentences: int = 0,
        **options: Any,
    ) -> Iterator[FloatArray]:
        """Text of any length → waveform in chunks of ``chunk_frames`` frames (``float32``, ±1).

        Sentences are synthesized one by one with ``pause_seconds`` of silence between them;
        the sentence seed is ``sentence_seed(seed, text)``. ``options`` are as in ``plan``. The
        joined chunks equal ``synthesize`` up to rounding. Clipping to ±1 is element-wise:
        global loudness normalization would need the whole waveform. ``focus`` parses ``^word``
        focus markup (``vocula.markup``) with strength ``focus_strength``; text without "^"
        sounds the same as without parsing. ``chunk_growth`` and ``max_chunk_frames`` enable
        growing chunks within a phrase (``chunk_spans``, off by default);
        ``prefetch_sentences`` is how many phrases the frontend prepares ahead in a separate
        thread (0 disables it).
        """
        from ..frontend.fingerprint import languages_of
        from ..markup import FocusTracker

        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        tracker = FocusTracker(
            text,
            normalize=not stressed,
            strength=focus_strength,
            language=str(self.text.get("language", "auto")) if language == "auto" else language,
            languages=languages_of(self.meta),
        )
        if focus:
            text = tracker.text
        gap = np.zeros(max(0, round(pause_seconds * self.sample_rate)), dtype=np.float32)
        sentences = self.sentences(
            text, stressed=stressed, stress_mode=stress_mode, language=language
        )
        for index, utt in enumerate(prefetch(sentences, prefetch_sentences)):
            if index and gap.size:
                yield gap
            if focus and tracker.active:
                layout = unit_layout(utt, self.text["plan_unit"])
                options["prosody"] = tracker.prosody(utt, layout["unit_nucleus"])
            plan = self.plan(utt, seed=sentence_seed(seed, utt.text), **options)
            spans = self.chunks(plan, chunk_frames, growth=chunk_growth, max_chunk=max_chunk_frames)
            for chunk in spans:
                yield np.clip(chunk, -1.0, 1.0).astype(np.float32, copy=False)

    def synthesize(
        self, text: str, *, max_text_chars: int | None = MAX_TEXT_CHARS, **options: Any
    ) -> FloatArray:
        """Text of any length → waveform ``float32 [N]`` at ``sample_rate``.

        Arguments are as in ``stream``; each phrase is rendered as one chunk. Text longer than
        ``max_text_chars`` characters raises ``ValueError`` (the whole waveform is held in
        memory; use ``stream`` for long text).
        """
        check_text_size(text, max_text_chars)
        options.setdefault("chunk_frames", 1 << 30)
        return np.concatenate(list(self.stream(text, **options)))
