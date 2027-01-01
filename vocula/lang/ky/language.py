"""Kyrgyz as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.latin import cyrillic
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = "абвгдеёжзийклмнңоөпрстуүфхцчшщъыьэюя"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("ким", "кимди", "кимге", "кимдин", "кимден", "ким менен"),
        *("эмне", "эмнени", "эмнеге", "эмненин", "эмнеден", "эмнеси"),
        *("кайда", "кайдан", "кайсы", "качан", "кантип", "канча", "кандай", "нече", "неге"),
        *("канчанчы", "кайсыл"),
    )
)

# Question stems with case, plural, possessive and personal endings: «кайдасың» (where are
# you), «кимсиз», «качанкы», «канчадан». Suffixes follow vowel harmony: front stems get front
# variants, back stems back ones.
_KY_FRONT: frozenset[str] = frozenset(
    (
        *("ге", "кө", "е", "ө", "де", "дө", "те", "тө", "ден", "дөн", "тен", "төн", "нен"),
        *("нин", "нүн", "дин", "дүн", "тин", "ни", "нү", "ди", "дү", "ти", "тү"),
        *("лер", "лөр", "дер", "дөр", "тер", "си", "сү", "и", "ү", "ки", "ги"),
        *("мин", "мүн", "сиң", "сүң", "биз", "сиз", "сүз", "пин", "пиз", "нчи"),
    )
)
_KY_BACK: frozenset[str] = frozenset(
    (
        *("ка", "ко", "га", "го", "а", "о", "да", "до", "та", "то", "дан", "дон", "тан", "тон"),
        *("нан", "нын", "нун", "дын", "дун", "тын", "ны", "ну", "ды", "ду", "ты", "ту"),
        *("лар", "лор", "дар", "дор", "тар", "сы", "су", "ы", "у", "кы", "гы"),
        *("мын", "мун", "сың", "суң", "быз", "сыз", "суз", "пын", "пыз", "нчы", "ынчы"),
    )
)
WH_STEMS: dict[str, frozenset[str]] = {
    **dict.fromkeys(("ким", "эмне", "нече"), _KY_FRONT),
    **dict.fromkeys(("кайда", "кайсы", "качан", "кантип", "канча", "кандай"), _KY_BACK),
}


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Kyrgyz chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text), g2p.VOWEL_LETTERS + g2p.VOWEL_LETTERS.upper())
    if normalize and not stressed:
        text = cyrillic(WRITTEN.speak(text), {})
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


LANGUAGE = Language(
    code="ky",
    name="Kyrgyz",
    script="Cyrl",
    prepare=prepare,
    words=words,
    wh_words=WH_WORDS,
    wh_stems=tuple(WH_STEMS.items()),
    samples=SAMPLES,
)
