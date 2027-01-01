"""Context around a number or abbreviation: preposition before, word after, sentence end."""

from __future__ import annotations

import re

from .nouns import plain
from .tables import LETTER, NOT_NOUNS, PREPOSITIONS, UPPER, VERB_ENDINGS

# Last word before the position: starts with a letter after a space, "(" or '"'.
_LAST_WORD = re.compile(r"(?:^|(?<=[\s(\"]))([^\W\d_][\w+-]*)\s+$")
_SKIPPED = frozenset(("минус", "плюс"))  # «в минус 5 градусов»: the preposition is earlier
_NEXT_WORD = re.compile(rf"\s+([{LETTER}+]+)")
_SENTENCE_END = re.compile(rf"\s*$|\s+[{UPPER}A-Z\"(—]")
_LETTERS_BEFORE = re.compile(rf"([{LETTER}]+)\s+$")
_NOUN_BEFORE = re.compile(rf"(?<![\w+-])([{LETTER}+]{{3,}})[ \t]+$")


def preposition_before(text: str, start: int) -> str:
    """Preposition right before ``start`` (skipping «минус»/«плюс») or an empty string."""
    head = text[:start]
    while (found := _LAST_WORD.search(head)) is not None:
        word = plain(found[1])
        if word not in _SKIPPED:
            return word if word in PREPOSITIONS else ""
        head = head[: found.start()]
    return ""


def next_word_match(text: str, end: int) -> re.Match[str] | None:
    """Russian word right after ``end`` (skipping spaces)."""
    return _NEXT_WORD.match(text, end)


def next_word(text: str, end: int) -> str:
    """Next Russian word, lowercase without stress marks, or an empty string."""
    found = _NEXT_WORD.match(text, end)
    return plain(found[1]) if found else ""


def at_sentence_end(text: str, end: int) -> bool:
    """``end`` is followed by end of text or a new sentence (capital, quote, dash)."""
    return _SENTENCE_END.match(text, end) is not None


def letters_before(text: str, start: int) -> str | None:
    """Russian word right before ``start`` (skipping spaces), as is, or ``None``."""
    found = _LETTERS_BEFORE.search(text[:start])
    return found[1] if found else None


def after_noun(text: str, start: int) -> bool:
    """``start`` is preceded by a noun («весной 1990 г.»), not a verb or function word."""
    found = _NOUN_BEFORE.search(text[:start])
    if found is None:
        return False
    word = plain(found[1])
    return word not in NOT_NOUNS and not word.endswith(VERB_ENDINGS)
