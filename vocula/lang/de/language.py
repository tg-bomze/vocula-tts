"""German as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import AFTER_ORDINAL, OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzäöüß"

WH_WORDS: frozenset[str] = frozenset(
    ("wer", "wen", "wem", "wessen", "wohin", "woher", "wieso", "weshalb", "wieviel", "wozu")
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(
    ("was", "wo", "wann", "warum", "wie", "welche", "welcher", "welches", "welchen")
)


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """German chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text, apostrophe=""), "aeiouyäöüAEIOUYÄÖÜ")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = (
    "dr", "prof", "hr", "fr", "nr", "bzw", "vgl", "ca", "z.b", "d.h", "evtl", "ggf", "sog",
    "inkl", "str",
)  # fmt: skip
# the same if a digit follows
BEFORE_NUMBER = ("Nr", "S", "Kap", "Abs", "Art", "max")
# the same after a digit
SCALES = ("Tsd", "Mio", "Mrd")

LANGUAGE = Language(
    code="de",
    name="German",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    scales=SCALES,
    openers=OPENERS,
    after_number=AFTER_ORDINAL,
    prepare=prepare,
    words=words,
    own_letters="äß",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.LEXICON.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
