"""Polish as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "aąbcćdeęfghijklłmnńoóprsśtuvwxyzźżq"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("kto", "kogo", "komu", "kim", "czego", "czym", "dlaczego", "czemu", "ile", "czyj"),
        *("czyja", "czyje", "dokąd", "skąd", "jaki", "jaka", "jakie", "jakim", "jakiego"),
    )
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(
    ("co", "gdzie", "kiedy", "jak", "który", "która", "które", "którzy")
)


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Polish chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text), "aeiouyAEIOUY")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one phrase (lowercase parts, «+» is the stress mark); voicing
    crosses word boundaries inside it (``g2p.phrase``)."""
    read = read_words(parts, stressed, g2p.stress, g2p.phones)
    joined = g2p.phrase(parts, [list(item.phones) for item in read])
    return [replace(item, phones=tuple(word)) for item, word in zip(read, joined, strict=True)]


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("np", "tzw", "dr", "prof", "ul", "al", "godz", "m.in", "wg", "inż", "mgr", "św")
# the same if a digit follows
BEFORE_NUMBER = ("ok", "godz", "str", "s")
# the same after a digit
SCALES = ("tys",)


LANGUAGE = Language(
    code="pl",
    name="Polish",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    scales=SCALES,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="ąćęłńśźż",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    samples=SAMPLES,
)
