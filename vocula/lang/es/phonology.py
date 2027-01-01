"""Spanish phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="es",
    index=7,
    phones={"ð": "consonant dental fricative voiced"},
    letters="áéíóúñ",
    vowel_letters="áéíóú",
    aligner_spare={"ð": ("d", "z")},
    phone_donors={"ð": ("d", "z")},
    letter_donors={"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ñ": "n"},
)
