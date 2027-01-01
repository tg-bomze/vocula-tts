"""Belarusian as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.latin import cyrillic
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = "абвгґдеёжзійклмнопрстуўфхцчшыьэюяʼ"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("хто", "каго", "каму", "кім", "чаго", "чым", "навошта", "колькі", "чый", "чыя"),
        *("чыё", "чые", "адкуль", "якога", "якой", "якіх"),
    )
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(
    ("што", "як", "калі", "дзе", "куды", "чаму", "які", "якая", "якое", "якія")
)

# Russian letters of a transliterated foreign word → Belarusian ones
LATIN = {"и": "і", "щ": "шч", "ъ": ""}


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Belarusian chunk of text → cleaned (and normalized) text."""
    vowels = g2p.VOWEL_LETTERS + g2p.VOWEL_LETTERS.upper()
    text = acute_to_plus(typography(text, apostrophe="ʼ"), vowels)
    if normalize and not stressed:
        text = cyrillic(WRITTEN.speak(text), LATIN)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("тыс", "млн", "млрд", "вул", "праф", "дац", "напр", "гл", "г.зн", "вобл")
# the same if a digit follows
BEFORE_NUMBER = ("кв",)


LANGUAGE = Language(
    code="be",
    name="Belarusian",
    script="Cyrl",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    prepare=prepare,
    words=words,
    own_letters="ў",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.STRESSES.use(path),
    stress_readings=g2p.STRESSES.text_readings,
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
