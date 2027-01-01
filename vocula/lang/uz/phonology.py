"""Uzbek phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="uz",
    index=5,
    phones={"h": "consonant fricative glottal"},
    letters="abcdefghijklmnopqrstuvwxyzʻ",
    vowel_letters="aeiou",
    max_onset=1,
    aligner_spare={"h": ("x",)},
    phone_donors={"h": ("x",)},
    letter_donors={
        "a": "а",
        "b": "б",
        "c": "ц",
        "d": "д",
        "e": "е",
        "f": "ф",
        "g": "г",
        "h": "х",
        "i": "и",
        "j": "й",
        "k": "к",
        "l": "л",
        "m": "м",
        "n": "н",
        "o": "о",
        "p": "п",
        "q": "қ",
        "r": "р",
        "s": "с",
        "t": "т",
        "u": "у",
        "v": "в",
        "w": "ў",
        "x": "х",
        "y": "й",
        "z": "з",
        "ʻ": "ъ",
    },
)
