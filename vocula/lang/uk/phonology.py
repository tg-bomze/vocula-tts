"""Ukrainian phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="uk",
    index=3,
    phones={
        "ɦ": "consonant fricative voiced glottal",
        "dz": "consonant dental affricate sibilant voiced",
        "dzʲ": "consonant soft dental affricate sibilant voiced",
        "tsʲ": "consonant soft dental affricate sibilant",
    },
    letters="ґєїʼ",
    vowel_letters="єї",
    new_features=("glottal",),
    aligner_spare={"ɦ": ("h", "x"), "dz": ("z", "d"), "dzʲ": ("dz", "zʲ"), "tsʲ": ("ts",)},
    phone_donors={
        "ɦ": ("ɡ", "x"),
        "dz": ("d", "z"),
        "dzʲ": ("dʲ", "zʲ"),
        "tsʲ": ("ts", "sʲ"),
    },
    letter_donors={"ґ": "г", "є": "е", "ї": "і", "ʼ": "ъ"},
)
