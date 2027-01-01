"""Kyrgyz: letters → phonemes and stress."""

from __future__ import annotations

from ..common.rules import Phones, emit, mark, units

VOWEL_LETTERS = "аеёиоөуүыэюя"
_BACK = frozenset("аоуыёюя")
_LONG = tuple(v + v for v in "аэоөуүыи")
_VOWELS = frozenset({"a", "e", "i", "o", "ɵ", "u", "ʏ", "ɨ"})
_SIMPLE: dict[str, tuple[str, ...]] = {
    "а": ("a",),
    "э": ("e",),
    "и": ("i",),
    "о": ("o",),
    "ө": ("ɵ",),
    "у": ("u",),
    "ү": ("ʏ",),
    "ы": ("ɨ",),
    "ё": ("j", "o"),
    "ю": ("j", "u"),
    "я": ("j", "a"),
    "б": ("b",),
    "в": ("v",),
    "д": ("d",),
    "ж": ("dʒ",),
    "з": ("z",),
    "й": ("j",),
    "л": ("l",),
    "м": ("m",),
    "н": ("n",),
    "ң": ("ŋ",),
    "п": ("p",),
    "р": ("r",),
    "с": ("s",),
    "т": ("t",),
    "ф": ("f",),
    "х": ("x",),
    "ц": ("ts",),
    "ч": ("tʃ",),
    "ш": ("ʂ",),
    "щ": ("ɕ",),
    "ъ": (),
    "ь": (),
}
# Particles and enclitic conjunctions: unstressed.
UNSTRESSED: frozenset[str] = frozenset(
    ("да", "де", "та", "те", "бы", "би", "бу", "бү", "пы", "пи", "пу", "пү", "го", "ко", "гө")
    + ("кө", "чы", "чи", "эле", "ле", "жана", "же", "менен")
)


def stress(word: str) -> str:
    """Word with «+» before the vowel of the last syllable (particles: no «+»)."""
    if word in UNSTRESSED:
        return word
    last = max((i for i, char in enumerate(word) if char in VOWEL_LETTERS), default=-1)
    if last < 0:
        return word
    if last > 0 and word[last - 1] == word[last]:  # long vowel: «+» before the first letter
        last -= 1
    return mark(word, last)


def _back(letters: list[str], index: int) -> bool:
    following = next((c for c in letters[index + 1 :] if c in VOWEL_LETTERS), None)
    if following is None:
        following = next((c for c in reversed(letters[:index]) if c in VOWEL_LETTERS), "")
    return following in _BACK


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading, _LONG)
    letters = [piece for piece, _ in parts]
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        if piece in _LONG:
            emit(out, _SIMPLE[piece[0]] * 2, stressed, _VOWELS)
        elif piece == "е":
            initial = i == 0 or letters[i - 1][-1] in VOWEL_LETTERS
            emit(out, ("j", "e") if initial else ("e",), stressed, _VOWELS)
        elif piece == "к":
            emit(out, ("q",) if _back(letters, i) else ("k",), stressed, _VOWELS)
        elif piece == "г":
            after_vowel = i > 0 and letters[i - 1][-1] in VOWEL_LETTERS
            emit(out, ("ʁ",) if after_vowel and _back(letters, i) else ("ɡ",), stressed, _VOWELS)
        elif piece in _SIMPLE:
            emit(out, _SIMPLE[piece], stressed, _VOWELS)
    return out
