"""Text cleanup: Unicode, typography, the stress sign, stray characters and spaces."""

from __future__ import annotations

import re
import unicodedata

from ..errors import NotNormalized
from ..inventory import PUNCTUATION

# Contents of regex character classes.
RU_LETTER = "а-яёА-ЯЁ"
RU_VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
KK_ONLY = "әғқңөұүһіӘҒҚҢӨҰҮҺІ"
KK_ONLY_VOWELS = "әөүұіӘӨҮҰІ"
LETTER = RU_LETTER + KK_ONLY
VOWELS = RU_VOWELS + KK_ONLY_VOWELS
# Diacritic letters of the 2021 Kazakh Latin alphabet: kept in such words.
KK_LATIN = "äöüğıñūşİÄÖÜĞÑŪŞ"
# Greek letters, with the micro sign.
GREEK = "\u0370-\u03ff\u1f00-\u1fffµ"
# Symbols the normalizer reads as words: none may remain after cleanup.
SPOKEN_SIGNS = "%$€₽£¥₴₸@&=№§°×~≈^"

_KK_LATIN_LETTERS = frozenset(KK_LATIN)
_LATIN_EXTENDED_FIRST, _LATIN_EXTENDED_LAST = "À", "ɏ"


def _typography() -> dict[int, str]:
    """``str.translate`` table: typographic variants → inventory characters."""
    groups = {
        '"': "«»„“”‟",
        "'": "‘’‚‛`´",
        "(": "[{",
        ")": "]}",
        "-": "−‐‑",
        "–": "‒",
        "—": "―",
        " ": "    ",
    }
    table = {ord(variant): target for target, variants in groups.items() for variant in variants}
    for sign, spelled in (("℃", "°C"), ("¼", "1/4"), ("½", "1/2"), ("¾", "3/4")):
        table[ord(sign)] = spelled
    table[ord("⅓")], table[ord("⅔")] = "1/3", "2/3"
    return table


_TYPOGRAPHY = _typography()
_ACCENTED = re.compile(rf"([{VOWELS}])[́̀]")
_COMBINING_MARK = re.compile(r"[̀-ͯ]")
_LATIN_RUN = re.compile(rf"[A-Za-z{_LATIN_EXTENDED_FIRST}-{_LATIN_EXTENDED_LAST}]+")
_THREE_DOTS = re.compile(r"\.{3,}")

_MARKS = "".join(re.escape(mark) for mark in PUNCTUATION)
_UNSPOKEN_CHAR = re.compile(rf"[0-9A-Za-z{KK_LATIN}{re.escape(SPOKEN_SIGNS)}]|\+(?![{VOWELS}])")
_TOKEN = re.compile(r"\S+")

# ``tidy`` steps in order.
_TIDY_STEPS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"-{2,}|–", "—"),  # "--" and en dash → em dash
        (rf"(?<![{LETTER}+])-|-(?![{LETTER}+])", " — "),  # a hyphen not between letters is a dash
        (rf"[^\s{LETTER}+\-{_MARKS}]", " "),  # everything outside the inventory
        (r"(?<=\S)—", " —"),  # dashes are surrounded by spaces
        (r"—(?=\S)", "— "),
        (r"(?<=[?!])\.\.(?!\.)", ""),  # "?.." → "?"
        (r"(?<!\.)\.\.(?!\.)", "."),  # ".." → "."
        (r"\s+", " "),
    )
)


def is_kazakh_latin(word: str) -> bool:
    """Word in Kazakh Latin: has a Kazakh diacritic letter and no other diacritics
    (``Türkıstan`` — yes, ``Qazaqstan`` and ``café`` — no)."""
    has_kazakh = False
    for char in word:
        if char in _KK_LATIN_LETTERS:
            has_kazakh = True
        elif char >= _LATIN_EXTENDED_FIRST:
            return False
    return has_kazakh


def _base_letter(char: str) -> str:
    if _LATIN_EXTENDED_FIRST <= char <= _LATIN_EXTENDED_LAST:
        return unicodedata.normalize("NFD", char)[0]
    return char


def strip_diacritics(word: str) -> str:
    """Latin letters with diacritics → base letters (``café`` → ``cafe``, ``ı`` → ``i``)."""
    return "".join(map(_base_letter, word)).replace("ı", "i")


def _fold_latin(match: re.Match[str]) -> str:
    word = match[0]
    return word if is_kazakh_latin(word) else strip_diacritics(word)


def unify(text: str) -> str:
    """Bring Unicode to a single form; Cyrillic (``ә ө й ё``) is left as is."""
    text = unicodedata.normalize("NFC", text).translate(_TYPOGRAPHY)
    text = _ACCENTED.sub(r"+\1", text)  # за́мок → з+амок
    text = _LATIN_RUN.sub(_fold_latin, text)
    text = _COMBINING_MARK.sub("", text)
    return _THREE_DOTS.sub("…", text)


def unspoken(text: str) -> list[str]:
    """Space-separated words that cannot be read without the normalizer."""
    return [token for token in _TOKEN.findall(text) if _UNSPOKEN_CHAR.search(token)]


def tidy(text: str) -> str:
    """Dashes, hyphens, stray characters and spaces."""
    for pattern, replacement in _TIDY_STEPS:
        text = pattern.sub(replacement, text)
    return text.strip()


def clean(text: str) -> str:
    """Clean already normalized text; ``NotNormalized`` on digits, Latin script and symbols."""
    text = unify(text)
    leftovers = unspoken(text)
    if leftovers:
        raise NotNormalized("a normalizer is needed: " + " ".join(leftovers))
    return tidy(text)
