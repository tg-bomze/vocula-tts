"""Uzbek (Latin script): letters → phonemes and stress."""

from __future__ import annotations

from ..common.rules import Phones, emit, mark, units

VOWEL_LETTERS = "aeiou"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɵ"})
_DIGRAPHS = ("sh", "ch", "ng", "oʻ", "gʻ")
_SIMPLE: dict[str, tuple[str, ...]] = {
    "a": ("a",),
    "e": ("e",),
    "i": ("i",),
    "o": ("o",),
    "u": ("u",),
    "oʻ": ("ɵ",),
    "b": ("b",),
    "c": ("ts",),
    "d": ("d",),
    "f": ("f",),
    "g": ("ɡ",),
    "gʻ": ("ʁ",),
    "h": ("h",),
    "j": ("dʒ",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "ng": ("ŋ",),
    "p": ("p",),
    "q": ("q",),
    "r": ("r",),
    "s": ("s",),
    "sh": ("ʂ",),
    "ch": ("tʃ",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("x",),
    "y": ("j",),
    "z": ("z",),
}
UNSTRESSED: frozenset[str] = frozenset(
    ("mi", "chi", "ku", "da", "u", "va", "ham", "yoki", "bilan", "uchun", "esa", "ekan")
)

# Uzbek Cyrillic → Latin (е, ё, ю, я get y word-initially and after a vowel).
_CYRILLIC: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "ж": "j",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "x",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "sh",
    "ъ": "ʻ",
    "ь": "",
    "ы": "i",
    "э": "e",
    "ў": "oʻ",
    "қ": "q",
    "ғ": "gʻ",
    "ҳ": "h",
    "ё": "yo",
    "ю": "yu",
    "я": "ya",
}
_CYRILLIC_VOWELS = frozenset("аеёиоуыэюяў")


def latin(text: str) -> str:
    """Uzbek Cyrillic → Latin (the case is kept on the first letter of a replacement)."""
    out: list[str] = []
    previous = ""
    for char in text:
        low = char.lower()
        if low == "е":
            initial = not previous.isalpha() or previous.lower() in _CYRILLIC_VOWELS | {"ъ", "ь"}
            value = "ye" if initial else "e"
        else:
            value = _CYRILLIC.get(low)
        if value is None:
            out.append(char)
        else:
            out.append(value[:1].upper() + value[1:] if char != low and value else value)
        previous = char
    return "".join(out)


def stress(word: str) -> str:
    """Word with «+» before the vowel of the last syllable (particles: no «+»)."""
    if word in UNSTRESSED:
        return word
    last = max((i for i, char in enumerate(word) if char in VOWEL_LETTERS), default=-1)
    return word if last < 0 else mark(word, last)


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    out: Phones = []
    for piece, stressed in units(reading, _DIGRAPHS):
        emit(out, _SIMPLE.get(piece, ()), stressed, _VOWELS)
    return out
