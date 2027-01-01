"""Uzbek as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzʻ"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("kim", "kimni", "kimga", "kimning", "nima", "nimani", "nimaga", "nimada", "nega"),
        *("qayer", "qayerda", "qayerga", "qayerdan", "qachon", "qanday", "qancha", "qaysi"),
        *("necha", "nechta", "nechanchi", "qani"),
    )
)

# Question stems with case, plural, possessive and personal endings: «qayerdasiz» (where are
# you), «nimalar», «kimlarga», «qachongacha». No vowel harmony in Uzbek: one suffix set. Not
# «-dir»: «nimadir», «kimdir» are indefinite (something, someone).
_UZ_SUFFIXES: frozenset[str] = frozenset(
    (
        *("ni", "ga", "ka", "qa", "da", "dan", "ning", "gacha", "dagi", "lik"),  # case
        *("lar", "im", "ing", "i", "si", "imiz", "ingiz", "lari"),  # plural, possessive
        *("man", "san", "miz", "siz", "chi", "nchi"),  # personal, particle, ordinal
    )
)
WH_STEMS: dict[str, frozenset[str]] = dict.fromkeys(
    ("qayer", "kim", "nima", "qachon", "qanday", "qancha", "qaysi", "nechta", "necha", "nega"),
    _UZ_SUFFIXES,
)


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Uzbek chunk of text → cleaned (and normalized) text."""
    text = typography(g2p.latin(text), apostrophe="ʻ")
    text = acute_to_plus(text, g2p.VOWEL_LETTERS + g2p.VOWEL_LETTERS.upper())
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("prof", "mln", "mlrd")
# the same after a digit
SCALES = ("mln", "mlrd")


LANGUAGE = Language(
    code="uz",
    name="Uzbek",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    scales=SCALES,
    prepare=prepare,
    words=words,
    own_letters="ʻ",
    wh_words=WH_WORDS,
    wh_stems=tuple(WH_STEMS.items()),
    samples=SAMPLES,
)
