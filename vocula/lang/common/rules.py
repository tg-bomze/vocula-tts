"""Stress and graphemes for rule-based languages."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ...types import SRC_MARK, SRC_NONE, SRC_RULE
from ..base import WordReading

Phones = list[tuple[str, int]]


def units(reading: str, graphemes: Sequence[str] = ()) -> list[tuple[str, bool]]:
    """Graphemes of a reading: ``(grapheme, stressed)``; ``graphemes`` — multi-letter graphemes."""
    ordered = sorted(graphemes, key=len, reverse=True)
    out: list[tuple[str, bool]] = []
    stress = False
    i = 0
    while i < len(reading):
        if reading[i] == "+":
            stress = True
            i += 1
            continue
        piece = next((g for g in ordered if reading.startswith(g, i)), reading[i])
        out.append((piece, stress))
        stress = False
        i += len(piece)
    return out


def mark(word: str, index: int) -> str:
    """The word with "+" before letter number ``index``."""
    return word[:index] + "+" + word[index:]


def read_words(
    parts: Sequence[str],
    stressed: bool,
    stress: Callable[[str], str],
    phones: Callable[[str], Phones],
) -> list[WordReading]:
    """Readings of a phrase's words: ``stress(word)`` places "+" by the language rule,
    ``phones(reading)`` gives phonemes with stress level."""
    out: list[WordReading] = []
    for part in parts:
        if "+" in part:
            reading, source = part, SRC_MARK
        elif stressed:
            reading, source = part, SRC_NONE
        else:
            reading = stress(part)
            source = SRC_RULE if "+" in reading else SRC_NONE
        out.append(WordReading(reading, source, tuple(phones(reading))))
    return out


def emit(out: Phones, phones: Sequence[str], stressed: bool, vowels: frozenset[str]) -> None:
    """Append a grapheme's ``phones``; in a stressed grapheme the vowels get level 1."""
    out.extend((phone, int(stressed and phone in vowels)) for phone in phones)


# Voicing pairs: voiceless → voiced (for word-internal assimilation).
VOICED_PAIR: dict[str, str] = {
    "p": "b",
    "pʲ": "bʲ",
    "t": "d",
    "tʲ": "dʲ",
    "k": "ɡ",
    "kʲ": "ɡʲ",
    "f": "v",
    "fʲ": "vʲ",
    "s": "z",
    "sʲ": "zʲ",
    "ʂ": "ʐ",
    "ts": "dz",
    "tsʲ": "dzʲ",
    "tʃ": "dʒ",
    "ɕ": "ʑ",
    "tɕ": "dʑ",
    "q": "ʁ",
}
VOICELESS_PAIR: dict[str, str] = {voiced: voiceless for voiceless, voiced in VOICED_PAIR.items()}
_OBSTRUENTS = frozenset(VOICED_PAIR) | frozenset(VOICELESS_PAIR)


def voicing(
    phones: Phones,
    *,
    final: bool,
    devoice: bool = True,
    voice: bool = True,
    pairs: dict[str, str] | None = None,
    transparent: frozenset[str] = frozenset({"v", "vʲ"}),
) -> Phones:
    """Obstruent voicing inside a word: ``final`` — word-final devoicing; before an obstruent a
    consonant takes its voicing (right to left, chains included). ``devoice=False`` — voicing
    only (voiceless before voiced), ``voice=False`` — devoicing only. ``transparent`` —
    obstruents that do not trigger it themselves (в). ``pairs`` — extra voiceless → voiced pairs
    (x → ɣ)."""
    to_voiced = dict(VOICED_PAIR) | dict(pairs or {})
    to_voiceless = {voiced: voiceless for voiceless, voiced in to_voiced.items()}
    obstruents = frozenset(to_voiced) | frozenset(to_voiceless)
    out = list(phones)
    if final and out and out[-1][0] in to_voiceless:
        out[-1] = (to_voiceless[out[-1][0]], out[-1][1])
    for i in range(len(out) - 2, -1, -1):
        phone, following = out[i][0], out[i + 1][0]
        if phone not in obstruents or following not in obstruents or following in transparent:
            continue
        if following in to_voiceless:  # before a voiced one
            if voice:
                out[i] = (to_voiced.get(phone, phone), out[i][1])
        elif devoice:
            out[i] = (to_voiceless.get(phone, phone), out[i][1])
    return out


# Soft counterpart of a consonant (if the inventory has it).
SOFT: dict[str, str] = {
    "p": "pʲ",
    "b": "bʲ",
    "m": "mʲ",
    "f": "fʲ",
    "v": "vʲ",
    "t": "tʲ",
    "d": "dʲ",
    "s": "sʲ",
    "z": "zʲ",
    "n": "nʲ",
    "l": "lʲ",
    "r": "rʲ",
    "k": "kʲ",
    "ɡ": "ɡʲ",
    "x": "xʲ",
    "ts": "tsʲ",
    "dz": "dzʲ",
}
