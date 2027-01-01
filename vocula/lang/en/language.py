"""English as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p, lexicon
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import OPENERS, WRITTEN, contractions

LETTERS = "abcdefghijklmnopqrstuvwxyz"

WH_WORDS: frozenset[str] = frozenset(("who", "whom", "whose", "why", "which"))
WH_CONJUNCTIONS: frozenset[str] = frozenset(("what", "where", "when", "how"))


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """English chunk of text → cleaned (and normalized) text."""
    if normalize and not stressed:
        text = contractions(text)
    text = acute_to_plus(typography(text, apostrophe=""), "aeiouyAEIOUY")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = (
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "e.g", "i.e", "approx", "fig",
    "vol", "dept",
)  # fmt: skip
# the same if a digit follows
BEFORE_NUMBER = (
    *("No", "Nos", "Vol", "Fig", "Ch", "ch", "p", "pp", "Jan", "Feb", "Mar", "Apr", "Jun"),
    *("Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec"),
)

LANGUAGE = Language(
    code="en",
    name="English",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: lexicon.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
