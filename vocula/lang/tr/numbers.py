"""Turkish numerals: cardinals and ordinals as words."""

from __future__ import annotations

from ..common.numerals import turkic

_ONES = ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
# last vowel → vowel of the ordinal suffix
_HARMONY = dict(zip("aıeiouöü", "ııiiuuüü", strict=True))

_words = turkic(_ONES, _TENS, "yüz", ("bin", "milyon", "milyar", "trilyon"))


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "iki bin yirmi beş"."""
    return _words(number)


def ordinal(number: int) -> str:
    """Ordinal number as words: 5 → "beşinci", 4 → "dördüncü"."""
    words = cardinal(number)
    if words.endswith("dört"):
        words = words[:-1] + "d"
    last = next(char for char in reversed(words) if char in _HARMONY)
    vowel = _HARMONY[last]
    return f"{words}nc{vowel}" if words.endswith(last) else f"{words}{vowel}nc{vowel}"
