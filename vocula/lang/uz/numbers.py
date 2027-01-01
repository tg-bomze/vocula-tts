"""Uzbek numerals (Latin script): cardinals and ordinals as words."""

from __future__ import annotations

from ..common.numerals import turkic

_ONES = ("nol", "bir", "ikki", "uch", "toʻrt", "besh", "olti", "yetti", "sakkiz", "toʻqqiz")
_TENS = ("", "oʻn", "yigirma", "oʻttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "toʻqson")

_words = turkic(_ONES, _TENS, "yuz", ("ming", "million", "milliard", "trillion"))


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "ikki ming yigirma besh"."""
    return _words(number)


def ordinal(number: int) -> str:
    """Ordinal number as words: 5 → "beshinchi", 2 → "ikkinchi"."""
    words = cardinal(number)
    return f"{words}nchi" if words[-1] in "aeiou" else f"{words}inchi"
