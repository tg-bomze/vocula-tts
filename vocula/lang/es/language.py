"""Spanish as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzáéíóúñü"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("qué", "quién", "quiénes", "dónde", "adónde", "cuándo", "cómo", "cuánto", "cuánta"),
        *("cuántos", "cuántas", "cuál", "cuáles"),
    )
)


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Spanish chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text), "aeiouAEIOU")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one phrase (lowercase parts, «+» is the stress mark); b d g
    soften across word boundaries inside it (``g2p.phrase``)."""
    read = read_words(parts, stressed, g2p.stress, g2p.phones)
    joined = g2p.phrase([list(item.phones) for item in read])
    return [replace(item, phones=tuple(word)) for item, word in zip(read, joined, strict=True)]


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = (
    "sr", "sra", "srta", "dr", "dra", "ud", "uds", "p.ej", "aprox", "núm", "pág", "av", "avda",
)  # fmt: skip
# the same if a digit follows
BEFORE_NUMBER = ("núm", "pág", "p", "art", "cap")
# the same after a digit
SCALES = ("mill",)

LANGUAGE = Language(
    code="es",
    name="Spanish",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    scales=SCALES,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="ñ",
    wh_words=WH_WORDS,
    samples=SAMPLES,
)
