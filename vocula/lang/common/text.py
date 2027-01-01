"""Text cleanup and number reading for rule-based languages."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from ..base import PUNCTUATION

# Quotes → '"'. Word-internal apostrophes are up to the language (``apostrophe``), others are
# quotes too.
_QUOTES = str.maketrans(dict.fromkeys("«»“”„‟‹›", '"'))
APOSTROPHES = "'’‘ʼ′`´"
_INNER_APOSTROPHE = re.compile(rf"(?<=\w)[{APOSTROPHES}](?=\w)")
_OUTER_APOSTROPHE = re.compile(rf"[{APOSTROPHES}]")
_OPENING = re.compile(r"(?<!\S)|(?<=[(\"—])")
# dashes; a hyphen between spaces is a dash too (a hyphen before a digit is a minus for numbers)
# «–» right between digits stays: it is a range (5–10)
_DASH = re.compile(r"\s*(?!(?<=\d)–(?=\d))[–—―]\s*|(?<!\S)-(?!\S)")
_DOTS = re.compile(r"\.{3,}")
_INVERTED = re.compile(r"[¿¡]")
_ACUTE = "\u0301"
_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_MARK = re.compile(r"\s+([,.?!;:…)])")
_SPACE_AFTER_OPEN = re.compile(r"\(\s+")


def _outer_apostrophes(text: str, apostrophe: str) -> str:
    """Apostrophes at word edges: a pair around words is quotes, a lone one belongs to its word
    (po', students', 's avonds) → ``apostrophe`` after a letter, nothing before it."""
    found = [match.start() for match in _OUTER_APOSTROPHE.finditer(text)]
    if not found:
        return text
    chars = list(text)
    opened: int | None = None
    for i in found:
        if _OPENING.match(text, i) and i + 1 < len(text) and not text[i + 1].isspace():
            chars[i] = ""
            opened = i
        elif opened is not None:
            chars[opened] = chars[i] = '"'
            opened = None
        else:
            chars[i] = apostrophe if i and text[i - 1].isalpha() else ""
    return "".join(chars)


def typography(text: str, *, apostrophe: str = "") -> str:
    """Canonical Unicode: NFC, quotes, dashes, ellipsis, inverted marks. An apostrophe between
    letters → ``apostrophe`` (empty string — drop it, joining the word)."""
    text = unicodedata.normalize("NFC", text).translate(_QUOTES)
    text = _INNER_APOSTROPHE.sub("\0", text)
    text = _outer_apostrophes(text, apostrophe).replace("\0", apostrophe)
    text = _DASH.sub(" — ", text)
    text = _DOTS.sub("…", text)
    return _INVERTED.sub("", text)


def acute_to_plus(text: str, vowels: str) -> str:
    """A stress mark over a vowel (combining acute, ``а́``) → "+" before it."""
    if _ACUTE not in text:
        return text
    out: list[str] = []
    for char in text:
        if char == _ACUTE:
            if out and out[-1].lower() in vowels:
                out.insert(len(out) - 1, "+")
            continue
        out.append(char)
    return "".join(out)


_FOLDED: dict[str, str] = {
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
    "ø": "o",
    "ł": "l",
    "đ": "d",
    "ð": "d",
    "þ": "th",
    "ı": "i",
}


def _fold(char: str, allowed: set[str]) -> str:
    """A letter foreign to the language without its diacritics («café» → «cafe»), or a space."""
    if unicodedata.combining(char):
        return ""
    plain = _FOLDED.get(char) or unicodedata.normalize("NFD", char)[0]
    return plain if plain != char and allowed.issuperset(plain) else " "


def clean(text: str, letters: str, vowels: str, lower: Callable[[str], str] = str.lower) -> str:
    """Cleaned text: lowercase ``letters``, "+" only before a vowel from ``vowels``, hyphens
    only between letters, ``PUNCTUATION`` marks; letters of other alphabets lose their diacritics,
    anything else → space."""
    text = lower(text)
    allowed = set(letters) | set(PUNCTUATION) | {"+", "-", " "}
    chars = list("".join(char if char in allowed else _fold(char, allowed) for char in text))
    for i, char in enumerate(chars):
        if char == "+" and (i + 1 >= len(chars) or chars[i + 1] not in vowels):
            chars[i] = ""
        elif char == "-" and not (
            0 < i < len(chars) - 1 and chars[i - 1] in letters and chars[i + 1] in letters
        ):
            chars[i] = " "
    text = _SPACES.sub(" ", "".join(chars))
    text = _SPACE_BEFORE_MARK.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub("(", text)
    return text.strip()


# ============================================================================================
# Numbers
# ============================================================================================

_GROUP_CHARS = " \u00a0\u202f."


def _number_pattern(group: str, decimal: str) -> re.Pattern[str]:
    groups = re.escape(group)
    return re.compile(
        rf"(?<!\d)(?P<minus>(?<!\S)[-−](?=\d))?"
        rf"(?P<int>\d{{1,3}}(?:[{groups}]\d{{3}})+(?!\d)|\d+)"
        rf"(?:[{re.escape(decimal)}](?P<frac>\d+))?"
        rf"(?P<pct>\s?%)?"
    )


def digit_words(value: str, cardinal: Callable[[int], str]) -> str:
    """Digits one by one."""
    return " ".join(cardinal(int(digit)) for digit in value)


def integer_words(value: str, cardinal: Callable[[int], str], limit: int = 10**15) -> str:
    """An integer in words; from ``limit`` up — digit by digit."""
    number = int(value)
    return digit_words(value, cardinal) if number >= limit else cardinal(number)


def fraction_words(frac: str, cardinal: Callable[[int], str], limit: int = 10**15) -> str:
    """Digits after the point as a number, leading zeros one by one."""
    zeros = len(frac) - len(frac.lstrip("0"))
    words = [cardinal(0)] * zeros
    if frac.strip("0"):
        words.append(integer_words(frac[zeros:], cardinal, limit))
    return " ".join(words)


def spell_numbers(
    text: str,
    cardinal: Callable[[int], str],
    *,
    point: str,
    minus: str,
    percent: str,
    group: str = _GROUP_CHARS,
    decimal: str = ",.",
    limit: int = 10**15,
    fraction: Callable[[str], str] | None = None,
) -> str:
    """Numbers in text as words: integers (with ``group`` thousands separators), decimals
    (``decimal`` → ``point``, the fraction as a number, leading zeros one by one), minus (before
    a number after a space or at the start) and percent. A thousands separator counts only
    before exactly three digits (1.500 — thousands, 1.5 — a fraction). Numbers not below
    ``limit`` are read digit by digit. ``fraction`` — the language's own reading of the digits
    after the point, the point included."""
    pattern = _number_pattern(group, decimal)

    def replace(match: re.Match[str]) -> str:
        whole = re.sub(r"\D", "", match["int"])
        words = [minus] if match["minus"] else []
        words.append(integer_words(whole, cardinal, limit))
        frac = match["frac"]
        if frac and fraction is not None:
            words.append(fraction(frac))
        elif frac:
            words += [point, fraction_words(frac, cardinal, limit)]
        if match["pct"]:
            words.append(percent)
        return " " + " ".join(words) + " "

    return pattern.sub(replace, text)


def compose(
    number: int, scales: list[tuple[int, Callable[[int], str]]], small: Callable[[int], str]
) -> str:
    """A number in words by scales: ``scales`` — (base, words for a count of that base) in
    descending order; ``small`` — numbers below the smallest base (0 — empty string)."""
    parts: list[str] = []
    for base, words in scales:
        count, number = divmod(number, base)
        if count:
            parts.append(words(count))
    if number:
        parts.append(small(number))
    return " ".join(part for part in parts if part)
