"""Portuguese phonology (Brazilian standard): its contribution to the model inventory."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="pt",
    index=14,
    phones={
        "ĩ": "vowel voiced high front nasal",
        "ũ": "vowel voiced high back rounded nasal",
    },
    letters="ãõ",
    vowel_letters="ãõ",
    aligner_spare={"ĩ": ("ĩ", "i"), "ũ": ("ũ", "u")},
    phone_donors={"ĩ": ("i", "ɛ̃"), "ũ": ("u", "ɔ̃")},
    letter_donors={"ã": "a", "õ": "o"},
)
