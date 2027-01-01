"""Portuguese (European norm) as a rule-based frontend language."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..pt import language as _pt
from . import g2p
from .assets import DICTIONARY
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = _pt.LETTERS
WH_WORDS: frozenset[str] = _pt.WH_WORDS - {"cadê"}
WH_CONJUNCTIONS: frozenset[str] = _pt.WH_CONJUNCTIONS
ABBREVIATIONS = _pt.ABBREVIATIONS


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Portuguese chunk of text → cleaned (and normalized) text, European numerals."""
    return _pt.prepare(text, stressed, normalize, WRITTEN)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one phrase (lowercase parts, «+» is the stress mark)."""
    return g2p.phrase(parts, read_words(parts, stressed, g2p.stress, g2p.phones))


LANGUAGE = Language(
    code="ptpt",
    name="Portuguese (Portugal)",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    prepare=prepare,
    words=words,
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    dictionary=lambda path: g2p.LEXICON.use(path),
    dictionary_asset=DICTIONARY,
    samples=SAMPLES,
)
