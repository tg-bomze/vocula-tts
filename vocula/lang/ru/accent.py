"""External accentor: places "+" in normalized Russian text."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import Any

from ..common.assets import locate
from .assets import ACCENT_MODEL
from .lexicon import (
    CLITICS,
    NE_STRESSED,
    STRESS,
    VOWELS,
    apply,
    canonical,
    content_parts,
    fold,
    implied,
    stress_lexicon,
)
from .shift import shifted, stressed_preposition

# Word: Russian letters and "+", hyphenated parts («кто-то», «Ростов-на-Дону»).
_LETTER = "[а-яё+]"
WORD = re.compile(f"{_LETTER}+(?:-{_LETTER}+)*", re.IGNORECASE)

# --- model for out-of-dictionary words ----------------------------------------------------
# accent.onnx character vocabulary in id order: four special tokens, punctuation, Latin "c"
# and "e", the combining acute U+0301 and the Russian alphabet.
_SPECIAL_TOKENS = ("[pad]", "[unk]", "[bos]", "[eos]")
ACCENT_VOCAB: tuple[str, ...] = (
    *_SPECIAL_TOKENS,
    *"'-.?`cé",
    *"абвгдежзийклмнопрстуфхцчшщъыьэюяё",
)
_UNK_ID, _BOS_ID, _EOS_ID = 1, 2, 3
_CHAR_ID: dict[str, int] = {token: index for index, token in enumerate(ACCENT_VOCAB)}
# The model has 60 positional embeddings; [bos] and [eos] take two of them.
ACCENT_MAX_LETTERS = 58
_PRIMARY = 1  # the "primary stress" output class


def accent_input_ids(word: str) -> list[int]:
    """``accent.onnx`` input: [bos], ids of the lower-cased letters ([unk] for foreign), [eos]."""
    ids = [_BOS_ID]
    ids.extend(_CHAR_ID.get(char, _UNK_ID) for char in word.lower())
    ids.append(_EOS_ID)
    return ids


def _primary_probability(row: Sequence[float]) -> float:
    """Primary stress probability from the logits of one position (softmax of the class logit)."""
    logits = [float(value) for value in row]
    anchor = logits[_PRIMARY]
    return 1.0 / sum(math.exp(value - anchor) for value in logits)


def stress_from_logits(word: str, logits: Sequence[Sequence[float]]) -> str:
    """Put "+" before the vowel with the highest stress probability; no vowels — ``word``.

    Row ``logits[i + 1]`` belongs to letter ``i`` (row zero is [bos]). On ties the leftmost
    vowel wins.
    """
    winner: int | None = None
    top = -1.0
    for at, char in enumerate(word.lower()):
        if char not in VOWELS:
            continue
        chance = _primary_probability(logits[at + 1])
        if chance > top:
            winner, top = at, chance
    if winner is None:
        return word
    return f"{word[:winner]}{STRESS}{word[winner:]}"


@cache
def accent_session() -> Any:
    """onnxruntime session for ``accent.onnx`` (one thread; the model is downloaded on first
    use, ``assets.ACCENT_MODEL``); ``None`` with a warning without onnxruntime."""
    try:
        import onnxruntime
    except ImportError:
        warnings.warn(
            "onnxruntime is not installed: Russian words outside the dictionary get no stress "
            "(pip install onnxruntime)",
            stacklevel=2,
        )
        return None
    model = locate(ACCENT_MODEL)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        model.read_bytes(), options, providers=["CPUExecutionProvider"]
    )


@cache
def predict_stress(word: str) -> str | None:
    """Word stress from ``accent.onnx``: ``word`` with one "+". ``None`` if there is no model,
    the word is longer than ``ACCENT_MAX_LETTERS`` or has no vowels."""
    if len(word) > ACCENT_MAX_LETTERS or all(char not in VOWELS for char in word):
        return None
    session = accent_session()
    if session is None:
        return None
    import numpy as np

    ids = np.asarray([accent_input_ids(word)], dtype=np.int64)
    feed = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "token_type_ids": np.zeros_like(ids),
    }
    (logits,) = session.run(["logits"], feed)
    return stress_from_logits(word, logits[0])


# --- accentors ------------------------------------------------------------------------------


class NoStress:
    """Adds nothing: marks already in the text stay as they are."""

    name: str = "none"

    def accentuate(self, text: str) -> str:
        return text


Spans = Mapping[tuple[int, int], str]


@dataclass(frozen=True)
class _Segment:
    """A piece of a word that is stressed as a whole.

    ``content`` is the lower-case text, or an empty string for a function part. ``entry`` holds
    dictionary readings if the piece is a whole hyphenated word found in the dictionary as is.
    """

    start: int
    text: str
    content: str
    entry: tuple[str, ...] = ()

    @property
    def bounds(self) -> tuple[int, int]:
        return self.start, self.start + len(self.text)


class LiteStress:
    """Dictionary, function-word rules and ``accent.onnx`` for out-of-dictionary words.

    ``predict`` replaces the model for out-of-dictionary words (a stub in tests); it takes the
    lower-case word and returns it with "+" or ``None``. A subclass can swap the dictionary by
    overriding the ``lexicon`` property.
    """

    name: str = "lite"

    def __init__(self, predict: Callable[[str], str | None] | None = None) -> None:
        self._guess: Callable[[str], str | None] = predict_stress if predict is None else predict

    @property
    def lexicon(self) -> Mapping[str, tuple[str, ...]]:
        return stress_lexicon()

    # --- readings of a single word --------------------------------------------------------

    def readings(self, word: str) -> list[str]:
        """Lower-case readings of the word (frequent first); empty for a function word and for a
        word with no clear stress. If the word has «ё», only readings with «ё» in the same
        place qualify."""
        bare = word.lower().replace(STRESS, "")
        if bare in CLITICS:
            return []
        found = list(self.lexicon.get(fold(bare), ()))
        if "ё" in bare:
            found = [reading for reading in found if reading.replace(STRESS, "") == bare]
        if found:
            return found
        guess = implied(bare)
        return [guess] if guess is not None else []

    def homograph_readings(self, word: str) -> list[str]:
        """Homograph readings spelled exactly like ``word``; empty for a non-homograph."""
        bare = word.lower().replace(STRESS, "")
        options = [r for r in self.readings(bare) if STRESS in r and r.replace(STRESS, "") == bare]
        return options if len(options) > 1 else []

    # --- text parsing ------------------------------------------------------------------------

    def _segments(self, start: int, word: str) -> list[_Segment]:
        """Word pieces with text offsets: the whole word if it is hyphenated and in the dictionary
        as a whole, otherwise the parts between hyphens."""
        if "-" in word:
            entry = self.lexicon.get(fold(word))
            if entry:
                return [_Segment(start, word, word.lower(), tuple(entry))]
        segments: list[_Segment] = []
        offset = start
        for piece, content in zip(word.split("-"), content_parts(word), strict=True):
            segments.append(_Segment(offset, piece, content))
            offset += len(piece) + 1
        return segments

    def homographs(self, text: str) -> list[tuple[int, int, list[str]]]:
        """Homographs in the text: ``(start, end, readings)``. Words with "+" are skipped, and so
        are function parts."""
        out: list[tuple[int, int, list[str]]] = []
        for match in WORD.finditer(text):
            if STRESS in match.group():
                continue
            for segment in self._segments(match.start(), match.group()):
                options = self.homograph_readings(segment.content) if segment.content else []
                if options:
                    out.append((*segment.bounds, options))
        return out

    def stress_readings(self, text: str) -> list[tuple[int, int, tuple[str, ...]]]:
        """``Language.stress_readings``: homographs with all their readings and the words with a
        single dictionary reading spelled as in the text ("ё" without "+" gets it). Words with
        "+", function parts and words whose readings differ in spelling («сестры»/«сёстры») are
        skipped."""
        out: list[tuple[int, int, tuple[str, ...]]] = []
        for match in WORD.finditer(text):
            if STRESS in match.group():
                continue
            for segment in self._segments(match.start(), match.group()):
                if not segment.content:
                    continue
                options = self.homograph_readings(segment.content)
                if not options:
                    found = list(segment.entry) or self.readings(segment.content)
                    if len(found) != 1:
                        continue
                    reading = found[0]
                    if STRESS not in reading and "ё" in reading:
                        reading = reading.replace("ё", STRESS + "ё", 1)
                    if STRESS not in reading or reading.replace(STRESS, "") != segment.content:
                        continue
                    options = [reading]
                out.append((*segment.bounds, tuple(options)))
        return out

    # --- placement --------------------------------------------------------------------------

    def accentuate(self, text: str) -> str:
        return self.accentuate_with(text, {})

    def accentuate_with(self, text: str, overrides: Spans) -> str:
        """Stress ``text``; ``overrides[(start, end)]`` is the chosen homograph reading."""
        matches = list(WORD.finditer(text))
        words = [_tidy(self._stress_word(m.start(), m.group(), overrides)) for m in matches]
        _ne_rule(text, matches, words)
        for i in shifted(text, [m.span() for m in matches]):
            words[i] = stressed_preposition(matches[i].group())
            words[i + 1] = matches[i + 1].group()
        replacement = iter(words)
        return WORD.sub(lambda _: next(replacement), text)

    def _stress_word(self, start: int, word: str, overrides: Spans) -> str:
        if STRESS in word:
            return word
        pieces: list[str] = []
        for segment in self._segments(start, word):
            if segment.entry:
                return apply(word, overrides.get(segment.bounds) or segment.entry[0])
            pieces.append(self._stress_piece(segment, overrides))
        return "-".join(pieces)

    def _stress_piece(self, segment: _Segment, overrides: Spans) -> str:
        if not segment.content:
            return segment.text
        reading = overrides.get(segment.bounds) or self._first_reading(segment.content)
        if not reading:
            reading = self._guess(segment.content)
        if reading and fold(reading) == fold(segment.text):
            return apply(segment.text, reading)
        return segment.text

    def _first_reading(self, word: str) -> str | None:
        found = self.readings(word)
        return found[0] if found else None


def _tidy(word: str) -> str:
    """Output policy: "+" is removed from function parts and before «ё»."""
    flags = content_parts(word.replace(STRESS, ""))
    return "-".join(
        canonical(piece) if content else piece.replace(STRESS, "")
        for piece, content in zip(word.split("-"), flags, strict=True)
    )


def _ne_rule(text: str, matches: Sequence[re.Match[str]], words: list[str]) -> None:
    """«не был/было/были» separated by spaces, unmarked in the source → «н+е» and an
    unstressed verb. Modifies ``words`` in place."""
    for i, (left, right) in enumerate(pairwise(matches), start=1):
        gap = text[left.end() : right.start()]
        if not gap.isspace() or STRESS in left.group() or STRESS in right.group():
            continue
        if fold(words[i - 1]) == "не" and fold(words[i]) in NE_STRESSED:
            words[i - 1] = apply(left.group(), "н+е")
            words[i] = words[i].replace(STRESS, "")
