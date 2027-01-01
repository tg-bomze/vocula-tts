"""Cleaning of already normalized Russian text before phonetics."""

from __future__ import annotations

import re
import unicodedata
from functools import cache

from .errors import NotNormalized
from .inventory import PUNCTUATION

RU_LETTERS = "а-яёА-ЯЁ"
RU_VOWEL_LETTERS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
# signs the normalizer can read out as words: they must not remain in cleaned text
SPOKEN_SIGNS = "%$€₽£¥₴@&=№§°×~≈^"

# single-character substitutions: typography → ASCII equivalents in the inventory
_SUBSTITUTE: dict[str, str] = {
    **dict.fromkeys("«»„“”‟", '"'),
    **dict.fromkeys("‘’‚‛`´", "'"),
    **dict.fromkeys("[{", "("),
    **dict.fromkeys("]}", ")"),
    **dict.fromkeys("−‐‑", "-"),
    "‒": "–",
    "―": "—",
    **dict.fromkeys("    ", " "),
    "℃": "°C",
    "¼": "1/4",
    "½": "1/2",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
}
_SUBSTITUTE_TABLE = str.maketrans(_SUBSTITUTE)
_LATIN_ACCENTED = range(0x00C0, 0x0250)  # Latin-1 Supplement and Latin Extended A/B

_ACUTE_AFTER_VOWEL = re.compile(rf"([{RU_VOWEL_LETTERS}])[́̀]")
_COMBINING = re.compile(r"[̀-ͯ]")
_DOTS = re.compile(r"\.{3,}")
_MARKS = "".join(re.escape(mark) for mark in PUNCTUATION)
_NEEDS_NORMALIZER = re.compile(
    rf"\S*(?:[0-9A-Za-z{re.escape(SPOKEN_SIGNS)}]|\+(?![{RU_VOWEL_LETTERS}]))\S*"
)

# ``tidy`` rules in order: dashes, hyphen outside a word, junk, spaces around dashes, dots, spaces
_TIDY_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"-{2,}|–", "—"),
        (rf"(?<![{RU_LETTERS}+])-|-(?![{RU_LETTERS}+])", " — "),
        (rf"[^\s{RU_LETTERS}+\-{_MARKS}]", " "),
        (r"(?<=\S)—", " —"),
        (r"—(?=\S)", "— "),
        (r"(?<=[?!])\.\.(?!\.)", ""),  # «?..» → «?»
        (r"(?<!\.)\.\.(?!\.)", "."),  # exactly two dots → one
        (r"\s+", " "),
    )
)


@cache
def _latin_base() -> dict[int, str]:
    """Latin letter with a diacritic → its base (first character of the NFD decomposition)."""
    return {code: unicodedata.normalize("NFD", chr(code))[0] for code in _LATIN_ACCENTED}


def unify(text: str) -> str:
    """One Unicode form: NFC, quotes and dashes, "+" for the acute, Latin without diacritics."""
    text = unicodedata.normalize("NFC", text).translate(_SUBSTITUTE_TABLE)
    text = _ACUTE_AFTER_VOWEL.sub(r"+\1", text)  # за́мок → з+амок
    text = _COMBINING.sub("", text.translate(_latin_base()))  # café → cafe
    return _DOTS.sub("…", text)


def unspoken(text: str) -> list[str]:
    """Words (split on whitespace) that cannot be spoken without the normalizer."""
    return _NEEDS_NORMALIZER.findall(text)


def tidy(text: str) -> str:
    """Keep letters, "+", word-internal hyphens and inventory punctuation; normalize spaces."""
    for pattern, replacement in _TIDY_RULES:
        text = pattern.sub(replacement, text)
    return text.strip()


def clean(text: str) -> str:
    """Clean normalized text; ``NotNormalized`` if it has digits, Latin or signs."""
    text = unify(text)
    leftovers = unspoken(text)
    if leftovers:
        raise NotNormalized("a normalizer is needed: " + " ".join(leftovers))
    return tidy(text)
