"""Kazakh phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

PHONOLOGY = Phonology(
    code="kk",
    index=1,
    phones={
        "æ": "vowel voiced low front",
        "ɵ": "vowel voiced front rounded",
        "ʏ": "vowel voiced high front rounded",
        "ɪ": "vowel voiced high front reduced",
        "ʊ": "vowel voiced high back rounded reduced",
        "q": "consonant velar uvular stop",
        "ʁ": "consonant velar uvular fricative voiced",
        "ŋ": "consonant velar nasal sonorant voiced",
        "w": "consonant labial velar sonorant voiced rounded",
    },
    letters="әғқңөұүһі",
    vowel_letters="әөүұі",
    new_features=("uvular",),
    max_onset=1,
    aligner_labels={
        "æ": "ɛ",
        "ɵ": "ɵ",
        "ʏ": "y",
        "ɪ": "i",
        "ʊ": "u",
        "q": "q",
        "ʁ": "ʁ",
        "ŋ": "n",
        "w": "u",
    },
    aligner_spare={
        "æ": ("æ",),
        "ɵ": ("ø",),
        "ʏ": ("ʉ",),
        "ɪ": ("ɪ",),
        "ʊ": ("ʊ",),
        "q": ("k",),
        "ʁ": ("ɣ",),
        "ŋ": ("ŋ",),
        "w": ("w",),
    },
    # donors for a warm start from the Russian base model: equal shares; mix chosen by ear
    phone_donors={
        "æ": ("a", "e"),
        "ɵ": ("o", "e"),
        "ʏ": ("u", "i"),
        "ɪ": ("i", "ɨ"),
        "ʊ": ("u", "o"),
        "q": ("k",),
        "ʁ": ("ɡ", "x"),
        "ŋ": ("n", "ɡ"),
        "w": ("u", "v"),
    },
    # the Russian letter closest in sound or shape
    letter_donors={
        "ә": "а",
        "ғ": "г",
        "қ": "к",
        "ң": "н",
        "ө": "о",
        "ұ": "у",
        "ү": "у",
        "һ": "х",
        "і": "и",
    },
)
