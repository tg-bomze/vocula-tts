"""Kyrgyz phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="ky",
    index=2,
    phones={
        "tʃ": "consonant postalveolar affricate sibilant",
        "dʒ": "consonant postalveolar affricate sibilant voiced",
    },
    max_onset=1,
    aligner_spare={"tʃ": ("tʃʲ", "ʃ"), "dʒ": ("ʒ", "d")},
    phone_donors={"tʃ": ("tɕ", "ʂ"), "dʒ": ("tɕ", "ʐ")},
)
