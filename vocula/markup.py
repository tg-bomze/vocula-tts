"""Inline markup of input text outside the frontend: focus ``^слово`` and per-word prosody."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .symbols import PHONOLOGIES
from .types import Utterance

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

FOCUS_SEMITONES = 1.5
FOCUS_ENERGY = 0.15
FOCUS_DURATION = 1.04
FOCUS_MAX_DURATION = 1.05
NEUTRAL_PROSODY: tuple[float, float, float] = (1.0, 0.0, 0.0)

_ACUTE = "́"
_GRAVE = "̀"
# "^" before a letter (possibly via "+" or a stress sign), not after a letter and not after "+"/"^"
_FOCUS = re.compile(rf"(?<![^\W_]|[+^])\^(?=[+{_ACUTE}]?[^\W\d_])")
_WORD_AT = re.compile(rf"(?:[^\W_]|[+{_ACUTE}{_GRAVE}'’-])*[^\W_][{_ACUTE}{_GRAVE}]?")
_PLAIN_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_VOWELS = frozenset("".join(item.vowel_letters for item in PHONOLOGIES))
# search window for the next utterance among marked words: utterance length plus this margin
_LOOKAHEAD = 16


@dataclass(frozen=True)
class Segment:
    """A piece of input text; ``focus`` — it is a highlighted word."""

    text: str
    focus: bool = False


def parse(text: str) -> list[Segment]:
    """Split text at focus marks: ``"а ^Маша ушла"`` → ``а ``, ``Маша`` (focus), `` ушла``.

    The "^" sign is removed; otherwise the text is unchanged down to the character. Marked text
    is converted to NFC (otherwise decomposed "й"/"ё" break a word); text without marks is
    returned as is.
    """
    if not has_focus(text):
        return [Segment(text)] if text else []
    text = unicodedata.normalize("NFC", text)
    segments: list[Segment] = []
    done = 0
    for match in _FOCUS.finditer(text):
        if match.start() < done:
            continue
        if match.start() > done:
            segments.append(Segment(text[done : match.start()]))
        word = _WORD_AT.match(text, match.end())
        if word is None:  # the focus regex guarantees a letter — just in case
            done = match.end()
            continue
        segments.append(Segment(word.group(0), focus=True))
        done = word.end()
    if done < len(text):
        segments.append(Segment(text[done:]))
    return segments


def strip(text: str) -> str:
    """Text without focus markup."""
    return "".join(segment.text for segment in parse(text))


def has_focus(text: str) -> bool:
    """Whether the text contains a focus mark."""
    return _FOCUS.search(unicodedata.normalize("NFC", text)) is not None


def focus_prosody(strength: float = 1.0) -> tuple[float, float, float]:
    """Prosody row of a highlighted word: ``(×duration, semitones, log-RMS)``."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("focus strength must be finite and non-negative")
    duration = min(1.0 + (FOCUS_DURATION - 1.0) * strength, FOCUS_MAX_DURATION)
    return (duration, FOCUS_SEMITONES * strength, FOCUS_ENERGY * strength)


def words(text: str) -> list[str]:
    """Words for matching: lowercase, without "+" and stress signs, "ё" → "е"."""
    clean = unicodedata.normalize("NFC", text).lower().replace("+", "")
    clean = clean.replace(_ACUTE, "").replace(_GRAVE, "").replace("ё", "е")
    return _PLAIN_WORD.findall(clean)


def unit_prosody(unit_word: ArrayLike, values: ArrayLike) -> FloatArray:
    """Per-word prosody → unit rows ``[U, 3]``.

    ``unit_word [U]`` — the phonetic word of each unit (``UnitLayout.unit_word`` or
    ``runtime.unit_layout``), ``values [W, 3]`` — per word ``(×duration, semitones, log-RMS)``.
    Units outside words (fillers) and words past the end of ``values`` are neutral ``(1, 0, 0)``.
    """
    index = np.asarray(unit_word, dtype=np.int64)
    table = np.asarray(values, dtype=np.float32).reshape(-1, 3)
    out = np.tile(np.asarray(NEUTRAL_PROSODY, dtype=np.float32), (index.shape[0], 1))
    ok = (index >= 0) & (index < table.shape[0])
    out[ok] = table[index[ok]]
    return out


def _focused_units(
    utt: Utterance, unit_nucleus: IntArray, focused: set[tuple[int, int]]
) -> NDArray[np.bool_]:
    """Units of highlighted words. A phonetic word ("а не три") is split into written words
    by the number of vowel letters: if that matches the number of syllables, only the
    corresponding piece is highlighted, otherwise the whole phonetic word."""
    nucleus = np.asarray(unit_nucleus, dtype=np.int64)
    token_word = np.asarray(utt.word, dtype=np.int64)
    token_syll = np.asarray(utt.syll, dtype=np.int64)
    unit_word = token_word[nucleus] if nucleus.size else np.zeros(0, dtype=np.int64)
    unit_syll = token_syll[nucleus] if nucleus.size else np.zeros(0, dtype=np.int64)
    mask = np.zeros(nucleus.shape[0], dtype=bool)
    for index, written in enumerate(utt.words):
        parts = words(written)
        chosen = [k for k in range(len(parts)) if (index, k) in focused]
        if not chosen:
            continue
        in_word = unit_word == index
        sylls = np.unique(token_syll[(token_word == index) & (token_syll >= 0)])
        vowels = [sum(char in _VOWELS for char in part) for part in parts]
        if sum(vowels) != sylls.size:
            mask |= in_word
            continue
        owner = np.repeat(np.arange(len(parts)), vowels)  # syllable → written word
        picked = sylls[np.isin(owner, chosen)]
        mask |= in_word & np.isin(unit_syll, picked)
    return mask


class FocusTracker:
    """Focus markup of one text and its transfer onto synthesis utterances, in order.

    ``text`` — user text with "^"; ``tracker.text`` — the same text without markup, which is
    what goes to synthesis. For each finished utterance (in synthesis order) ``prosody(utt,
    unit_nucleus)`` returns unit prosody rows ``[U, 3]``, or ``None`` if nothing in it is
    highlighted (synthesis is then bit-identical to no markup). ``normalize`` — whether to expand
    highlighted pieces with the normalizer as synthesis does (not for "+"-marked text);
    ``language`` and ``languages`` — the text language and the model's languages, as in ``encode``.
    """

    def __init__(
        self,
        text: str,
        *,
        normalize: bool = True,
        strength: float = 1.0,
        language: str = "auto",
        languages: Sequence[str] | None = None,
    ) -> None:
        self.row = focus_prosody(strength)
        segments = parse(text)
        self.text = "".join(segment.text for segment in segments)
        self.active = any(segment.focus for segment in segments) and strength > 0
        self._marks: list[tuple[str, bool]] = []
        if self.active:
            if normalize and language == "auto":
                language, languages = self._detect(self.text, languages)
            for segment in segments:
                spoken = self._spoken(segment.text, normalize, language, languages)
                self._marks.extend((word, segment.focus) for word in spoken)
        self._position = 0

    @staticmethod
    def _detect(text: str, languages: Sequence[str] | None) -> tuple[str, Sequence[str] | None]:
        """The language of the whole text and the languages to choose from: a marked word alone
        is too short to tell. ``"auto"`` only for a mix, and then among the languages in it."""
        from .frontend.language import segment

        codes = sorted({span.language for span in segment(text, "auto", languages)})
        return (codes[0], languages) if len(codes) == 1 else ("auto", codes)

    @staticmethod
    def _spoken(
        piece: str, normalize: bool, language: str, languages: Sequence[str] | None
    ) -> list[str]:
        """Words of a piece as synthesis will see them; if the normalizer fails, as written."""
        if normalize and piece.strip():
            from .frontend import spoken_text

            try:
                return words(spoken_text(piece, language, languages))
            except Exception:  # a piece without words (", "), digits without context, etc.
                pass
        return words(piece)

    def focused(self, utt: Utterance) -> set[tuple[int, int]]:
        """Highlighted words of an utterance: pairs ``(phonetic word, written word within it)``."""
        if not self.active:
            return set()
        spoken = [(index, k, word) for index, text in enumerate(utt.words)
                  for k, word in enumerate(words(text))]  # fmt: skip
        window = self._marks[self._position : self._position + len(spoken) + _LOOKAHEAD]
        matcher = SequenceMatcher(
            None, [word for word, _ in window], [word for _, _, word in spoken], autojunk=False
        )
        out: set[tuple[int, int]] = set()
        last = 0
        for left, right, size in matcher.get_matching_blocks():
            for step in range(size):
                if window[left + step][1]:
                    index, k, _ = spoken[right + step]
                    out.add((index, k))
            if size:
                last = left + size
        self._position += last if last else len(spoken)
        return out

    def prosody(self, utt: Utterance, unit_nucleus: ArrayLike) -> FloatArray | None:
        """Unit prosody rows of an utterance ``[U, 3]``, or ``None`` if it has no focus."""
        chosen = self.focused(utt)
        if not chosen:
            return None
        nucleus = np.asarray(unit_nucleus, dtype=np.int64)
        mask = _focused_units(utt, nucleus, chosen)
        if not mask.any():
            return None
        out = np.tile(np.asarray(NEUTRAL_PROSODY, dtype=np.float32), (nucleus.shape[0], 1))
        out[mask] = np.asarray(self.row, dtype=np.float32)
        return out


def pad_prosody(rows: Sequence[FloatArray | None], n_units: int) -> FloatArray | None:
    """Prosody rows of a batch's utterances → ``[B, U, 3]`` with neutral padding; ``None`` if
    no utterance has prosody (synthesis is then the same as without it)."""
    if all(row is None for row in rows):
        return None
    out = np.tile(np.asarray(NEUTRAL_PROSODY, dtype=np.float32), (len(rows), n_units, 1))
    for index, row in enumerate(rows):
        if row is not None:
            out[index, : row.shape[0]] = row
    return out
