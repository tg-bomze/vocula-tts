"""Polish phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="pl",
    index=9,
    phones={
        "ʑ": "consonant postalveolar palatal fricative sibilant soft voiced",
        "dʑ": "consonant postalveolar palatal affricate sibilant soft voiced",
    },
    letters="ąćęłńśźż",
    vowel_letters="ąę",
    aligner_spare={"ʑ": ("ʒ", "zʲ"), "dʑ": ("dʒ", "dʲ")},
    phone_donors={"ʑ": ("ɕ", "ʐ"), "dʑ": ("tɕ", "dʒ")},
    letter_donors={
        "ą": "a",
        "ć": "ч",
        "ę": "e",
        "ł": "w",
        "ń": "n",
        "ś": "s",
        "ź": "z",
        "ż": "ж",
    },
)
