"""Russian phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology
from .inventory import PHONES

# Features of consonants with a soft pair (the soft one has the same features plus ``soft``).
_PAIRED: dict[str, str] = {
    "p": "labial stop",
    "b": "labial stop voiced",
    "t": "dental stop",
    "d": "dental stop voiced",
    "k": "velar stop",
    "ɡ": "velar stop voiced",
    "f": "labial fricative",
    "v": "labial fricative voiced",
    "s": "dental fricative sibilant",
    "z": "dental fricative sibilant voiced",
    "x": "velar fricative",
    "m": "labial nasal sonorant voiced",
    "n": "dental nasal sonorant voiced",
    "l": "dental lateral sonorant voiced",
    "r": "dental trill sonorant voiced",
}
_UNPAIRED: dict[str, str] = {
    "ʂ": "postalveolar fricative sibilant",
    "ʐ": "postalveolar fricative sibilant voiced",
    "ɕ": "postalveolar palatal fricative sibilant soft",
    "ts": "dental affricate sibilant",
    "tɕ": "postalveolar palatal affricate sibilant soft",
    "j": "palatal sonorant voiced soft",
}
_VOWELS: dict[str, str] = {
    "a": "low",
    "o": "back rounded",
    "e": "front",
    "i": "high front",
    "u": "high back rounded",
    "ɨ": "high",
    "ɐ": "low reduced",
    "ə": "reduced",
}


def _features() -> dict[str, str]:
    specs: dict[str, str] = {}
    for phone, spec in _PAIRED.items():
        specs[phone] = f"consonant {spec}"
        specs[phone + "ʲ"] = f"consonant soft {spec}"
    for phone, spec in _UNPAIRED.items():
        specs[phone] = f"consonant {spec}"
    for phone, spec in _VOWELS.items():
        specs[phone] = f"vowel voiced {spec}"
    return {phone: specs[phone] for phone in PHONES}  # inventory order


PHONOLOGY = Phonology(
    code="ru",
    index=0,
    phones=_features(),
    letters="абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    vowel_letters="аеёиоуыэюя",
    # hesitations: "almost a pause" plus a rough description of the sound
    fillers={
        "<эм>": "pause vowel voiced nasal front",
        "<мм>": "pause consonant voiced labial nasal sonorant",
        "<ну>": "pause consonant vowel voiced nasal high back rounded",
        "<а>": "pause vowel voiced low",
    },
    aligner_labels={
        "a": "ɑ",
        "ɐ": "a",
        "ə": "ʌ",
        "ɨ": "y",
        "l": "ɭ",
        "lʲ": "ɭʲ",
        "ʂ": "ʃ",
        "ʐ": "ʒ",
        "tɕ": "tʃʲ",
        "zʲ": "z",
        "fʲ": "f",
        "xʲ": "x",
        "ɡʲ": "ɡ",
    },
    filler_phones={"<эм>": ("e", "m"), "<мм>": ("m",), "<ну>": ("n", "u"), "<а>": ("a",)},
)
