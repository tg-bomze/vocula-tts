"""French phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="fr",
    index=13,
    phones={
        "ɑ̃": "vowel voiced low nasal",
        "ɛ̃": "vowel voiced front nasal",
        "ɔ̃": "vowel voiced back rounded nasal",
    },
    letters="êôæœÿ",
    vowel_letters="êôæœÿ",
    aligner_spare={"ɑ̃": ("ɑ̃", "a"), "ɛ̃": ("ɛ̃", "e"), "ɔ̃": ("ɔ̃", "o")},
    phone_donors={"ɑ̃": ("a", "n"), "ɛ̃": ("e", "n"), "ɔ̃": ("o", "n")},
    letter_donors={"ê": "e", "ô": "o", "æ": "e", "œ": "ö", "ÿ": "i"},
)
