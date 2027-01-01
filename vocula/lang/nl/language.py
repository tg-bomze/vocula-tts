"""Dutch as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzëïéè"

WH_WORDS: frozenset[str] = frozenset(("wie", "waarom", "hoeveel", "waarheen", "waarvandaan"))
WH_CONJUNCTIONS: frozenset[str] = frozenset(("wat", "waar", "wanneer", "hoe", "welke", "welk"))


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Dutch chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text, apostrophe=""), "aeiouyAEIOUY")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("dhr", "mevr", "dr", "prof", "bijv", "ca", "nr", "m.b.t", "i.p.v", "d.w.z", "blz")
# the same if a digit follows
BEFORE_NUMBER = ("nr", "blz", "p", "art", "max")
# the same after a digit
SCALES = ("mln", "mld")

LANGUAGE = Language(
    code="nl",
    name="Dutch",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    scales=SCALES,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="ëï",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.LEXICON.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
