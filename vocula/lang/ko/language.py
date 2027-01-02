"""Korean as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import clean, typography
from . import g2p
from .phonology import LETTERS, PHONOLOGY
from .samples import SAMPLES
from .written import speak as speak_written

# Fullwidth East Asian punctuation normalized before typography cleanup.
_CJK_PUNCT = str.maketrans(
    {
        "？": "?",
        "！": "!",
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "·": " ",
    }
)
# User-written "+" before a precomposed Hangul syllable ("+오늘", "오+늘") moves before its vowel
# once decomposed to NFD ("ᄋ+ᅩ늘", "오ᄂ+ᅳᆯ").
_PRECOMPOSED_PLUS = re.compile(r"\+([가-힣])")


def _nfd(word: str) -> str:
    return unicodedata.normalize("NFD", word)


def _decompose_with_plus(text: str) -> str:
    def move_plus(match: re.Match[str]) -> str:
        jamo = unicodedata.normalize("NFD", match[1])
        return jamo[0] + "+" + jamo[1:]

    text = _PRECOMPOSED_PLUS.sub(move_plus, text)
    return unicodedata.normalize("NFD", text)


WH_WORDS: frozenset[str] = frozenset(
    map(
        _nfd,
        (
            *("누구", "누가", "무엇", "뭐", "뭘", "뭔", "무슨", "어디", "언제", "어떻게", "어째서"),
            *("왜", "얼마", "얼마나", "어느", "어떤", "몇", "며칠"),
        ),
    )
)

_KO_WH_SUFFIXES: frozenset[str] = frozenset(
    map(
        _nfd,
        (
            *("가", "를", "을", "에", "에서", "에게", "한테", "로", "으로", "부터", "까지", "의"),
            *("도", "는", "은", "만", "랑", "와", "과", "서", "쯤", "인가요", "입니까", "예요"),
            *("이에요", "야", "니", "지", "요"),
        ),
    )
)
WH_STEMS: dict[str, frozenset[str]] = {
    _nfd(stem): _KO_WH_SUFFIXES
    for stem in ("누구", "무엇", "뭐", "어디", "언제", "얼마")
}


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Korean chunk of text → NFD Hangul cleaned (and normalized) text."""
    text = typography(text.translate(_CJK_PUNCT), apostrophe="")
    if normalize and not stressed:
        text = speak_written(text)
    text = _decompose_with_plus(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one phrase (NFD Hangul parts, «+» before a jungseong vowel)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


LANGUAGE = Language(
    code="ko",
    name="Korean",
    script="Hang",
    prepare=prepare,
    words=words,
    own_phones=tuple(PHONOLOGY.phones),
    own_letters=PHONOLOGY.letters,
    wh_words=WH_WORDS,
    wh_stems=tuple(WH_STEMS.items()),
    dictionary=lambda path: g2p.LEXICON.use(path),
    samples=SAMPLES,
)
