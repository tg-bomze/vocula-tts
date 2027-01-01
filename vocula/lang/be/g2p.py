"""Belarusian: letters → phonemes and stress."""

from __future__ import annotations

from ..common.lexicon import StressLexicon
from ..common.rules import SOFT, Phones, emit, mark, units, voicing

VOWEL_LETTERS = "аеёіоуыэюя"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɨ"})
_IOTATED = {"е": "e", "ё": "o", "ю": "u", "я": "a"}
_SOFTENING = frozenset("ьіеёюя")
_ALWAYS_HARD = frozenset({"r", "ʐ", "ʂ", "tʃ", "dʒ"})
_DIGRAPHS = ("дж", "дз")
_STRESS_ONLY = frozenset("оёэ")
_SIMPLE: dict[str, tuple[str, ...]] = {
    "а": ("a",),
    "о": ("o",),
    "у": ("u",),
    "ы": ("ɨ",),
    "э": ("e",),
    "і": ("i",),
    "б": ("b",),
    "в": ("v",),
    "г": ("ɣ",),
    "ґ": ("ɡ",),
    "д": ("d",),
    "дж": ("dʒ",),
    "дз": ("dz",),
    "ж": ("ʐ",),
    "з": ("z",),
    "й": ("j",),
    "к": ("k",),
    "л": ("l",),
    "м": ("m",),
    "н": ("n",),
    "п": ("p",),
    "р": ("r",),
    "с": ("s",),
    "т": ("t",),
    "ў": ("w",),
    "ф": ("f",),
    "х": ("x",),
    "ц": ("ts",),
    "ч": ("tʃ",),
    "ш": ("ʂ",),
}
UNSTRESSED: frozenset[str] = frozenset(
    ("і", "й", "у", "ў", "з", "са", "ад", "да", "на", "не", "ні", "па", "пры", "без", "для")
    + ("за", "пад", "над", "праз", "аб", "ля", "ж", "жа", "б", "бы", "ці", "то", "ды")
)


def _nuclei(word: str) -> list[int]:
    """Positions of vowel letters (each one is a syllable)."""
    return [i for i, char in enumerate(word) if char in VOWEL_LETTERS]


# Stress dictionary (``STRESSES.use(path)``: ``word<TAB>w+ord`` or ``word<TAB>IPA``).
STRESSES = StressLexicon(_nuclei)


def stress(word: str) -> str:
    """Word with «+»: о/ё/э, otherwise the penultimate syllable (function words: no «+»)."""
    if word in UNSTRESSED:
        return word
    known = STRESSES.stress(word)
    if known is not None:
        return known
    vowels = _nuclei(word)
    if not vowels:
        return word
    marked = next((i for i in vowels if word[i] in _STRESS_ONLY), None)
    if marked is None:
        marked = vowels[-2] if len(vowels) > 1 else vowels[0]
    return mark(word, marked)


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading, _DIGRAPHS)
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        before = parts[i - 1][0] if i else ""
        after = parts[i + 1][0] if i + 1 < len(parts) else ""
        if piece in _IOTATED:
            if not before or before[-1] in VOWEL_LETTERS or before in "ьʼў":
                emit(out, ("j", _IOTATED[piece]), stressed, _VOWELS)
            else:
                emit(out, (_IOTATED[piece],), stressed, _VOWELS)
        elif piece == "і" and before and (before == "ʼ" or before in VOWEL_LETTERS):
            emit(out, ("j", "i"), stressed, _VOWELS)
        elif piece in _SIMPLE:
            sound = _SIMPLE[piece]
            last = sound[-1]
            if after in _SOFTENING and last in SOFT and last not in _ALWAYS_HARD:
                sound = (*sound[:-1], SOFT[last])
            emit(out, sound, stressed, _VOWELS)
    return voicing(out, final=True, pairs={"x": "ɣ"})
