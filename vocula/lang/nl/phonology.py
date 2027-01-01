"""Dutch phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="nl",
    index=12,
    phones={},
    letters="ëï",
    vowel_letters="ëï",
    letter_donors={"ë": "e", "ï": "i"},
)
