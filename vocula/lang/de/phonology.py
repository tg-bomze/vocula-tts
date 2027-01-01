"""German phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="de",
    index=11,
    phones={"ç": "consonant palatal fricative"},
    letters="äß",
    vowel_letters="ä",
    aligner_spare={"ç": ("ç", "x", "ʃ")},
    phone_donors={"ç": ("xʲ", "ɕ")},
    letter_donors={"ä": "e", "ß": "s"},
)
