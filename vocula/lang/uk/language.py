"""Ukrainian as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.latin import cyrillic
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюяʼ"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("хто", "кого", "кому", "ким", "чого", "чим", "навіщо", "нащо", "відколи", "доки"),
        *("скільки", "чий", "чия", "чиє", "чиї", "якого", "якої", "яких", "якому", "звідки"),
    )
)
# Question words that are conjunctions right after a comma.
WH_CONJUNCTIONS: frozenset[str] = frozenset(
    ("що", "як", "коли", "де", "куди", "чому", "який", "яка", "яке", "які")
)

# Russian letters of a transliterated foreign word → Ukrainian ones
LATIN = {"ы": "и", "и": "і", "э": "е", "ё": "йо", "ъ": "", "г": "ґ"}


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Ukrainian chunk of text → cleaned (and normalized) text."""
    vowels = g2p.VOWEL_LETTERS + g2p.VOWEL_LETTERS.upper()
    text = acute_to_plus(typography(text, apostrophe="ʼ"), vowels)
    if normalize and not stressed:
        text = cyrillic(WRITTEN.speak(text), LATIN)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = (
    "тис", "млн", "млрд", "грн", "коп", "вул", "просп", "див", "проф", "доц", "ім", "напр",
    "т.зв",
)  # fmt: skip
# the same if a digit follows
BEFORE_NUMBER = ("буд", "кв", "стор")

LANGUAGE = Language(
    code="uk",
    name="Ukrainian",
    script="Cyrl",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    prepare=prepare,
    words=words,
    own_letters="ґєї",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.STRESSES.use(path),
    stress_readings=g2p.STRESSES.text_readings,
    samples=SAMPLES,
)
