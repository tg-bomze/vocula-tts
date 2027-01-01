"""Portuguese (Brazilian standard) as a rule-based frontend language."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from ..common.written import Written
from . import g2p
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzáâàãçéêíóôõúü"

WH_WORDS: frozenset[str] = frozenset(
    ("quem", "quanto", "quanta", "quantos", "quantas", "qual", "quais", "quê", "cadê")
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(("que", "onde", "quando", "como", "aonde"))


def prepare(text: str, stressed: bool, normalize: bool, written: Written = WRITTEN) -> str:
    """Portuguese chunk of text → cleaned (and normalized) text; ``written`` — the signs in
    words (another norm: ``vocula.lang.ptpt``)."""
    text = acute_to_plus(typography(text), "aeiouAEIOU")
    if normalize and not stressed:
        text = written.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("sr", "sra", "srta", "dr", "dra", "prof", "profa", "p.ex", "av", "pág", "aprox")
# the same if a digit follows
BEFORE_NUMBER = ("pág", "p", "art", "cap")

LANGUAGE = Language(
    code="pt",
    name="Portuguese",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="ãõ",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.LEXICON.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
