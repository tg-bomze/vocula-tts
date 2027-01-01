"""Kyrgyz numerals: cardinals and ordinals as words (up to trillions)."""

from __future__ import annotations

from ..common.numerals import turkic

_ONES = ("нөл", "бир", "эки", "үч", "төрт", "беш", "алты", "жети", "сегиз", "тогуз")
_TENS = ("", "он", "жыйырма", "отуз", "кырк", "элүү", "алтымыш", "жетимиш", "сексен", "токсон")
# last vowel → vowel of the ordinal suffix
_HARMONY = dict(zip("аыеэиоуөү", "ыыиииууүү", strict=True))

_words = turkic(_ONES, _TENS, "жүз", ("миң", "миллион", "миллиард", "триллион"))


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → «эки миң жыйырма беш»."""
    return _words(number)


def ordinal(number: int) -> str:
    """Ordinal number as words: 5 → «бешинчи», 3 → «үчүнчү»."""
    words = cardinal(number)
    last = next(char for char in reversed(words) if char in _HARMONY)
    vowel = _HARMONY[last]
    return f"{words}нч{vowel}" if words.endswith(last) else f"{words}{vowel}нч{vowel}"
