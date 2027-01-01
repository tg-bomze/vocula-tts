"""Italian as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzàèéìíòóùú"

WH_WORDS: frozenset[str] = frozenset(
    ("chi", "cosa", "quanto", "quanta", "quanti", "quante", "quale", "quali", "perché")
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(("che", "come", "quando", "dove", "perché"))


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Italian chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text, apostrophe=""), "aeiouAEIOU")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("sig", "sig.ra", "sig.na", "dott", "dott.ssa", "prof", "ing", "avv", "pag", "p.es")
# the same if a digit follows
BEFORE_NUMBER = ("n", "pag", "p", "art", "cap")

LANGUAGE = Language(
    code="it",
    name="Italian",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="àèìòù",
    wh_words=WH_WORDS | {"dove", "quando", "come"},
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.STRESSES.use(path),
    stress_readings=g2p.STRESSES.text_readings,
    samples=SAMPLES,
)
