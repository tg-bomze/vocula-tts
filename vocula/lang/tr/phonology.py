"""Turkish phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="tr",
    index=6,
    phones={"ɾ": "consonant dental sonorant voiced tap"},
    letters="çğıöşüâîû",
    vowel_letters="ıöüâîû",
    new_features=("tap",),
    max_onset=1,
    aligner_spare={"ɾ": ("r",)},
    phone_donors={"ɾ": ("r", "d")},
    letter_donors={
        "ç": "ч",
        "ğ": "ғ",
        "ı": "ы",
        "ö": "ө",
        "ş": "ш",
        "ü": "ү",
        "â": "a",
        "î": "i",
        "û": "u",
    },
)
