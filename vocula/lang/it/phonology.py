"""Italian phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="it",
    index=8,
    phones={},
    letters="àèìòù",
    vowel_letters="àèìòù",
    letter_donors={"à": "a", "è": "e", "ì": "i", "ò": "o", "ù": "u"},
)
