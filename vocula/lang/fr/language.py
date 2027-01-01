"""French as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ...types import SRC_MARK, SRC_NONE, SRC_RULE
from ..base import Language, WordReading
from ..common.text import acute_to_plus, clean, typography
from . import g2p, liaison
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import OPENERS, WRITTEN

LETTERS = "abcdefghijklmnopqrstuvwxyzàâæçéèêëîïôœùûüÿ"

WH_WORDS: frozenset[str] = frozenset(
    ("pourquoi", "combien", "quoi", "quel", "quelle", "quels", "quelles", "lequel", "laquelle")
)
WH_CONJUNCTIONS: frozenset[str] = frozenset(("qui", "où", "quand", "comment"))


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """French chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text, apostrophe=""), "aeiouyAEIOUY")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one phrase: -ent after ils/elles is silent, stress word-final,
    then liaisons between the words (``liaison.apply``)."""
    readings: list[tuple[str, int]] = []
    sounds: list[list[tuple[str, int]]] = []
    previous = ""
    for part in parts:
        plain = part.replace("+", "")
        plural = g2p.plural_after(previous)
        if "+" in part:
            reading, source = part, SRC_MARK
        elif stressed:
            reading, source = part, SRC_NONE
        else:
            reading = g2p.stress(plain, plural)
            source = SRC_RULE if "+" in reading else SRC_NONE
        readings.append((reading, source))
        sounds.append(g2p.phones(reading, plural))
        previous = plain
    linked = liaison.apply(parts, sounds)
    return [
        WordReading(reading, source, tuple(phones))
        for (reading, source), phones in zip(readings, linked, strict=True)
    ]


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("mme", "mlle", "dr", "pr", "st", "ste", "cf", "p.ex", "env")
# the same if a digit follows
BEFORE_NUMBER = ("p", "art")


LANGUAGE = Language(
    code="fr",
    name="French",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    openers=OPENERS,
    prepare=prepare,
    words=words,
    own_letters="êôœ",
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.LEXICON.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
