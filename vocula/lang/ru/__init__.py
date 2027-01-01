"""Vocula's Russian phonetic core: inventory, cleaning, numerals, stress, phonetics, phrase."""

from __future__ import annotations

from .errors import NothingToPronounce, NotNormalized
from .phonetics import phrase_phones
from .phrase import PhoneSequence, encode_marked, is_phone, pieces_of, tokenize


def phonemize_marked(text: str) -> PhoneSequence:
    """Normalized text with "+"/«ё» stress marks → tokens. A word without a mark is unstressed."""
    return encode_marked(text, phrase_phones)


def phonemize(text: str, *, stress: str = "lite") -> PhoneSequence:
    """Written text → tokens: the Vocula normalizer, then ``stress``.

    ``"lite"`` — dictionary plus a stress model for unknown words; ``"none"`` — no stress
    (the "+" and «ё» marks already in the text are kept).
    """
    from .accent import LiteStress, NoStress
    from .normalizer import normalize

    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty text")
    if stress not in ("lite", "none"):
        raise ValueError(f"unknown stress mode: {stress!r}")
    accentuator = LiteStress() if stress == "lite" else NoStress()
    return tokenize(pieces_of(accentuator.accentuate(normalize(text)), phrase_phones))


__all__ = [
    "NotNormalized",
    "NothingToPronounce",
    "PhoneSequence",
    "is_phone",
    "phonemize",
    "phonemize_marked",
    "phrase_phones",
    "pieces_of",
    "tokenize",
]
