"""Ukrainian: letters → phonemes and stress."""

from __future__ import annotations

import re

from ..common.lexicon import StressLexicon
from ..common.rules import SOFT, Phones, emit, mark, units, voicing

VOWEL_LETTERS = "аеєиіїоуюя"
_VOWELS = frozenset({"a", "e", "ɪ", "i", "o", "u"})
_IOTATED = {"є": "e", "ю": "u", "я": "a"}
_SOFTENING = frozenset("ьієюя")
_DIGRAPHS = ("дж", "дз")
# д of a prefix and ж з of the root are two sounds: підземний, надзвичайно (but піджак, піджачок)
_PREFIXED = re.compile(r"(?:в\+?ід|п\+?ід|н\+?ад|пер\+?ед(?!зв))(?=з|ж(?!\+?а[кч]))")
_SIMPLE: dict[str, tuple[str, ...]] = {
    "а": ("a",),
    "е": ("e",),
    "и": ("ɪ",),
    "і": ("i",),
    "ї": ("j", "i"),
    "о": ("o",),
    "у": ("u",),
    "б": ("b",),
    "г": ("ɦ",),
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
    "ф": ("f",),
    "х": ("x",),
    "ц": ("ts",),
    "ч": ("tʃ",),
    "ш": ("ʂ",),
    "щ": ("ʂ", "tʃ"),
}
UNSTRESSED: frozenset[str] = frozenset(
    ("і", "й", "та", "в", "у", "з", "зі", "із", "зо", "до", "на", "не", "ні", "же", "ж", "б")
    + ("би", "то", "по", "за", "від", "під", "над", "без", "для", "про", "при", "чи", "ще")
)


def _nuclei(word: str) -> list[int]:
    """Positions of vowel letters (each one is a syllable)."""
    return [i for i, char in enumerate(word) if char in VOWEL_LETTERS]


# Stress dictionary (``STRESSES.use(path)``: ``word<TAB>w+ord`` or ``word<TAB>IPA``).
STRESSES = StressLexicon(_nuclei)


def stress(word: str) -> str:
    """Word with «+»: penultimate syllable (the only one if monosyllabic; function words: none)."""
    if word in UNSTRESSED:
        return word
    known = STRESSES.stress(word)
    if known is not None:
        return known
    vowels = _nuclei(word)
    if not vowels:
        return word
    return mark(word, vowels[-2] if len(vowels) > 1 else vowels[0])


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    # сміється [сʲ м і й е цʲ цʲ а], смієшся [сʲ сʲ а]
    reading = re.sub(r"ться$", "цьця", re.sub(r"шся$", "сься", reading))
    prefix = _PREFIXED.match(reading)
    border = prefix.end() if prefix else 0
    parts = units(reading[:border], _DIGRAPHS) + units(reading[border:], _DIGRAPHS)
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        before = parts[i - 1][0] if i else ""
        after = parts[i + 1][0] if i + 1 < len(parts) else ""
        if piece in _IOTATED:
            if not before or before[-1] in VOWEL_LETTERS or before in "ьʼ":
                emit(out, ("j", _IOTATED[piece]), stressed, _VOWELS)
            else:
                emit(out, (_IOTATED[piece],), stressed, _VOWELS)
        elif piece == "в":
            coda = (
                before and before[-1] in VOWEL_LETTERS and (not after or after not in VOWEL_LETTERS)
            )
            emit(out, ("w",) if coda else ("v",), stressed, _VOWELS)
        elif piece in _SIMPLE:
            sound = _SIMPLE[piece]
            if after in _SOFTENING and sound[-1] in SOFT and piece != "щ":
                sound = (*sound[:-1], SOFT[sound[-1]])
            emit(out, sound, stressed, _VOWELS)
    return voicing(out, final=False, devoice=False, pairs={"x": "ɦ"})
