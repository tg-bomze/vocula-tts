"""Turkish as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

from collections.abc import Sequence

from ..base import Language, WordReading
from ..common.rules import read_words
from ..common.text import acute_to_plus, clean, typography
from . import g2p
from .samples import SAMPLES
from .written import WRITTEN

LETTERS = "abcçdefgğhıijklmnoöprsştuüvyzâîûqwx"

WH_WORDS: frozenset[str] = frozenset(
    (
        *("ne", "neyi", "neye", "neden", "nerede", "nereye", "nereden", "neresi", "nasıl"),
        *("kim", "kimi", "kime", "kimin", "kimden", "niçin", "niye", "hangi", "hangisi"),
        *("kaç", "kaçta", "ne zaman"),
    )
)

# Question stems with case, plural, possessive and personal endings: «neredesin»,
# «nerelisiniz», «kimsiniz», «kaçıncı», «nasılsınız», «hangisinde». Suffixes follow vowel
# harmony, so each stem gets its own variants: «kime», but «kimya» (chemistry) is not «kim».
_TR_FRONT: frozenset[str] = frozenset(
    (
        *("de", "te", "den", "ten", "e", "ye", "i", "yi", "ü", "yü", "in", "nin", "ün", "nün"),
        *("n", "ne", "nde", "nden", "ler", "si", "sü", "li", "lü", "im", "üm", "sin", "sün"),
        *("iz", "üz", "siniz", "sünüz", "dir", "dür", "tir", "tür", "ki", "inci", "üncü", "nci"),
        *("ncü",),
    )
)
_TR_BACK: frozenset[str] = frozenset(
    (
        *("da", "ta", "dan", "tan", "a", "ya", "ı", "yı", "u", "yu", "ın", "nın", "un", "nun"),
        *("n", "na", "nda", "ndan", "lar", "sı", "su", "lı", "lu", "ım", "um", "sın", "sun"),
        *("ız", "uz", "sınız", "sunuz", "dır", "dur", "tır", "tur", "ki", "ıncı", "uncu", "ncı"),
        *("ncu",),
    )
)
WH_STEMS: dict[str, frozenset[str]] = {
    **dict.fromkeys(("nere", "kim", "hangi", "niçin", "niye"), _TR_FRONT),
    **dict.fromkeys(("nasıl", "kaç"), _TR_BACK),
}


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """Turkish chunk of text → cleaned (and normalized) text."""
    text = acute_to_plus(typography(text), g2p.VOWEL_LETTERS + "AEIİOÖUÜ")
    if normalize and not stressed:
        text = WRITTEN.speak(text)
    return clean(text, LETTERS, g2p.VOWEL_LETTERS, lower=g2p.lower)


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of the words of one sentence (lowercase parts, «+» is the stress mark)."""
    return read_words(parts, stressed, g2p.stress, g2p.phones)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("dr", "prof", "doç", "sn", "örn", "bkz", "av")
# the same if a digit follows
BEFORE_NUMBER = ("No", "s", "Cad", "cad", "Mah", "mah")


LANGUAGE = Language(
    code="tr",
    name="Turkish",
    script="Latn",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    prepare=prepare,
    words=words,
    own_letters="ğış",
    wh_words=WH_WORDS,
    wh_stems=tuple(WH_STEMS.items()),
    after_number=("Dünya", "Yüzyıl", "Bölüm", "Lig", "Cadde", "Sokak"),
    samples=SAMPLES,
)
