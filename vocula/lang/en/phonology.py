"""English phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="en",
    index=10,
    phones={
        "θ": "consonant dental fricative",
        "ɹ": "consonant postalveolar sonorant voiced",
    },
    aligner_spare={"θ": ("s", "f"), "ɹ": ("r",)},
    phone_donors={"θ": ("s", "f"), "ɹ": ("r", "w")},
)
