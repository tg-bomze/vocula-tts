"""Portuguese (European norm): letters → phonemes and stress."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ..base import WordReading
from ..common.lexicon import Lexicon, ipa_table, stress_by_rule
from ..common.rules import Phones
from ..pt import g2p as _pt
from ..pt.g2p import EUROPEAN_VOWELS, VOWEL_LETTERS, Norm

LEXICON = Lexicon(
    EUROPEAN_VOWELS,
    {
        "o": "u",
        "os": "u ʂ",
        "a": "ɐ",
        "as": "ɐ ʂ",
        "e": "i",
        "é": "ˈe",
        "de": "d ɨ",
        "do": "d u",
        "da": "d ɐ",
        "dos": "d u ʂ",
        "das": "d ɐ ʂ",
        "que": "k ɨ",
        "se": "s ɨ",
        "me": "m ɨ",
        "te": "t ɨ",
        "lhe": "lʲ ɨ",
        "um": "ũ",
        "uma": "ˈu m ɐ",
        "em": "ɑ̃ j",
        "no": "n u",
        "na": "n ɐ",
        "com": "k ɔ̃",
        "por": "p u ɾ",
        "para": "p ɐ ɾ ɐ",
        "mas": "m ɐ ʂ",
        "eu": "ˈe u",
        "você": "v o s ˈe",
        "muito": "m ˈũ j t u",
        "bem": "b ˈɑ̃ j",
        "também": "t ɑ̃ b ˈɑ̃ j",
        "obrigado": "o b ɾ i ɡ ˈa d u",
        "obrigada": "o b ɾ i ɡ ˈa d ɐ",
    },
)
# IPA dictionary (``LEXICON.use(path, ipa=True)``): strong r — [ʁ], lenited b d g — [b d ɡ],
# ɛ ɔ — [e o] (shared table).
LEXICON.ipa = ipa_table(
    {
        "r": ("ʁ",),
        "ʀ": ("ʁ",),
        "χ": ("ʁ",),
        "ʊ": ("u",),
        "ɪ": ("i",),
        "β": ("b",),
        "ð": ("d",),
        "ɣ": ("ɡ",),
    }
)
UNSTRESSED: frozenset[str] = frozenset(
    word for word in LEXICON.entries if LEXICON.stressed_syllable(word) < 0
)
NORM = Norm(LEXICON, UNSTRESSED, european=True)

_VOICED = frozenset(("b", "d", "ɡ", "v", "z", "ʐ", "m", "n", "nʲ", "l", "lʲ", "ɾ", "ʁ"))
_LINKING = EUROPEAN_VOWELS | {"j", "w"}


def stress(word: str) -> str:
    """Word with «+» by the stress rules (function words: no «+»)."""
    return _pt.stress(word, NORM)


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    return _pt.phones(reading, NORM)


def phrase(parts: Sequence[str], read: Sequence[WordReading]) -> list[WordReading]:
    """Final s z of a word before the next word of the phrase: [z] before a vowel, [ʐ] before a
    voiced consonant; before a voiceless one and at the end of the phrase (a pause) — [ʂ]."""
    out = list(read)
    for k in range(len(out) - 1):
        word, following = out[k].phones, out[k + 1].phones
        spelling = parts[k].replace("+", "")
        if not word or not following or word[-1][0] != "ʂ" or not spelling.endswith(("s", "z")):
            continue
        first = following[0][0]
        phone = "z" if first in _LINKING else "ʐ" if first in _VOICED else "ʂ"
        if phone != "ʂ":
            out[k] = replace(out[k], phones=(*word[:-1], (phone, word[-1][1])))
    return out


# Transcription without «ˈ» (Wiktionary dictionaries): the stressed syllable follows the rules.
LEXICON.default_stress = stress_by_rule(stress, VOWEL_LETTERS, EUROPEAN_VOWELS)
