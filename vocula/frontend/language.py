"""The language of each piece of text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from functools import cache

from ..lang.base import Span, opening
from ..lang.ru.phrase import split_sentences as core_split_sentences
from ..symbols import CHAR_LETTERS
from . import languages as _languages


def segment(
    text: str, language: str = "auto", languages: Sequence[str] | None = None
) -> list[Span]:
    """Split raw ``text`` into per-language pieces (before normalization); empty text — ``[]``.

    ``languages`` — the model's language codes (candidates for ``"auto"``); ``None`` — all."""
    if language not in language_modes():
        raise ValueError(f"language {language!r}; allowed {language_modes()}")
    if language != "auto":
        spec = _languages.get(language)
        if not text.strip():
            return []
        if spec.segment is not None:
            return spec.segment(text, True)
        return [Span(text, spec.code)]
    if not text.strip():
        return []
    core = _languages.core()
    allowed = _candidates(languages)
    mixers = [_languages.get(code) for code in allowed if _languages.get(code).segment]
    if mixers:
        mixer = min(mixers, key=lambda spec: _languages.language_id(spec.code))
        assert mixer.segment is not None
        spans = mixer.segment(text, False)
    else:
        spans = [Span(text, core.code)]
    if languages is not None and all(span.language == core.code for span in spans):
        latin = by_script(text, allowed)
        if latin is not None:
            return segment(text, latin)
    return spans


def _candidates(languages: Sequence[str] | None) -> list[str]:
    """Registered languages among ``languages`` (all if ``None``), in id order."""
    codes = [code for code in _languages.codes() if languages is None or code in languages]
    return sorted(codes, key=_languages.language_id)


def _script(char: str) -> str:
    name = unicodedata.name(char, "")
    if name.startswith("LATIN"):
        return "Latn"
    if name.startswith("CYRILLIC"):
        return "Cyrl"
    if name.startswith("HANGUL"):
        return "Hang"
    return ""


def by_script(text: str, codes: Sequence[str]) -> str | None:
    """Script-detected language among ``codes`` for text without Cyrillic (Hangul first if
    present, otherwise Latin-script languages); ``None`` if the text has Cyrillic or no matching
    language in ``codes``. Several Latin candidates: the one whose own letters occur in the text
    if it is the only such, otherwise the first of ``codes``."""
    scripts = {_script(char) for char in text if char.isalpha()}
    if "Cyrl" in scripts:
        return None
    if "Hang" in scripts:
        hang = [code for code in codes if _languages.get(code).script == "Hang"]
        if hang:
            return hang[0]
    if "Latn" not in scripts:
        return None
    latin = [code for code in codes if _languages.get(code).script == "Latn"]
    if len(latin) <= 1:
        return latin[0] if latin else None
    lower = text.lower()
    marked = [code for code in latin if set(_languages.get(code).own_letters) & set(lower)]
    return marked[0] if len(marked) == 1 else latin[0]


def language_modes() -> tuple[str, ...]:
    """Allowed ``language`` values: ``"auto"`` and the registry's language codes."""
    return ("auto", *_languages.codes())


@cache
def _sentence_break(codes: tuple[str, ...]) -> re.Pattern[str]:
    capitals = re.escape("".join(sorted({char.upper() for char in CHAR_LETTERS})))
    nouns = sorted({word for code in codes for word in _languages.get(code).after_number})
    # an ordinal has up to three digits (a year has four) or is a Roman numeral: II. Weltkrieg
    number = r"(?:(?<!\d\d\d\d\.)(?<=\d\.)|(?<=[IVX][IVX]\.))"
    ordinal = rf"(?!{number}\s+(?:{'|'.join(map(re.escape, nouns))})\b)" if nouns else ""
    return re.compile(
        rf"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]»“])){ordinal}\s+(?=["'(\[«„]?\+?[A-Z{capitals}\uac00-\ud7a30-9])"""
    )


@cache
def _abbreviations(codes: tuple[str, ...]) -> re.Pattern[str] | None:
    """A sentence head ending in an abbreviation of languages ``codes`` or in a scale after a
    number («5 Mio.»); for a dotted one («z.b») its beginnings too, so «z. B.» is not split after
    «z.»."""
    words: set[str] = set()
    for code in codes:
        for word in _languages.get(code).abbreviations:
            pieces = word.lower().split(".")
            words.update(".".join(pieces[:end]) for end in range(1, len(pieces) + 1))
    parts = [r"\.\s?".join(map(re.escape, word.split("."))) for word in words]
    found = [rf"(?i:\b(?:{'|'.join(sorted(parts, key=len, reverse=True))}))"] if parts else []
    scales = _collected(codes, "scales")
    if scales:
        found.append(rf"(?<=\d)\s?(?:{scales})")
    return re.compile(rf"(?:{'|'.join(found)})\.$") if found else None


def _collected(codes: tuple[str, ...], name: str) -> str:
    """Regex alternatives of the field ``name`` of all languages, the longest first."""
    words = {word for code in codes for word in getattr(_languages.get(code), name)}
    return "|".join(re.escape(word) for word in sorted(words, key=lambda word: (-len(word), word)))


@cache
def _numbered(codes: tuple[str, ...]) -> re.Pattern[str] | None:
    """A sentence head ending in an abbreviation that needs a number: «No. 5»."""
    words = _collected(codes, "before_number")
    return re.compile(rf"(?<![\w.])(?:{words})\.$") if words else None


@cache
def _openings(codes: tuple[str, ...]) -> re.Pattern[str] | None:
    """The gap before a word that surely opens a sentence, where the core sees an initial or an
    abbreviation: «vitamin C. It», «the U.S. The», «5 p.m. Then», «5 Mio. Das»."""
    words = [word for code in codes for word in _languages.get(code).openers]
    if not words:
        return None
    scales = _collected(codes, "scales") or r"(?!)"
    letter = r"(?:(?<=\w )[A-Z]|(?<![\w.])(?:[A-Z]\.){1,4}[A-Z])"  # not «A. The first option»
    short = rf"(?:(?:(?<=\d)|(?<![\w.]))[aApP]\.\s?[mM]|(?<=\d)\s?(?:{scales}))"
    gap = r"""\.["')\]»“]?(?P<%s>\s+)(?=["'(\[«„]?%s)"""
    return re.compile(
        f"{letter}{gap % ('letter', opening(words, True))}"
        f"|{short}{gap % ('short', opening(words, False))}"
    )


def split_sentences(text: str) -> list[str]:
    """Split text (in any inventory language or a mix) into sentences; no break after
    abbreviations (the core's, ``Language.abbreviations`` and, before a digit,
    ``Language.before_number``) and initials, unless a word that opens a sentence follows."""
    codes = _languages.codes()
    rules = (_sentence_break(codes), _abbreviations(codes), _numbered(codes))
    openings = _openings(codes)
    out: list[str] = []
    start = 0
    for found in openings.finditer(text) if openings else ():
        gap = found.lastgroup or ""
        out += core_split_sentences(text[start : found.start(gap)], *rules)
        start = found.end(gap)
    return out + core_split_sentences(text[start:], *rules)
