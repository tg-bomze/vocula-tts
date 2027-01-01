"""Belarusian phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="be",
    index=4,
    phones={"ɣ": "consonant velar fricative voiced"},
    letters="ў",
    aligner_spare={"ɣ": ("ɡ", "x")},
    phone_donors={"ɣ": ("ɡ", "x")},
    letter_donors={"ў": "у"},
)
