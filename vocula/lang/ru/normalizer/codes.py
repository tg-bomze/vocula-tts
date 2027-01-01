"""Code-like numbers read in digit groups: phone numbers, software versions, grouping, dots."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .grammar import cardinal, number_words

# --- phone numbers -----------------------------------------------------------------------------

_SEPARATOR = r"[\s-]"
# +X / 8, three-digit code (with or without parentheses), 3-2-2
_FULL_PHONE = re.compile(
    rf"(?<![\d+])(?:\+\d{{1,3}}|8){_SEPARATOR}?\(?\d{{3}}\)?{_SEPARATOR}?\d{{3}}"
    rf"{_SEPARATOR}?\d{{2}}{_SEPARATOR}?\d{{2}}(?!\d)"
)
# +79991234567, 89991234567
_SOLID_PHONE = re.compile(r"(?<![\d+])(?:\+7|8)\d{10}(?!\d)")
# landline and Kazakh: 3–5 digit code, then groups of 1–4 digits
_CITY_PHONE = re.compile(
    r"(?<![\w+])(?:\+7|8)"
    r"(?P<rest>[\s-]?\(\d{3,5}\)(?:[\s-]?\d{1,4}){2,5}|(?:[\s-]\d{1,5})(?:[\s-]\d{1,4}){2,5})"
    r"(?![\d-])"
)
# local number 123-45-67
_LOCAL_PHONE = re.compile(r"(?<![\d.,:-])\d{3}-\d{2}-\d{2}(?![\d-])")
_DIGIT_RUN = re.compile(r"\d+")
_NOT_DIGIT = re.compile(r"\D")
_GROUPING_MARK = re.compile(r"[()-]")


def split_subscriber(groups: Sequence[str]) -> list[str]:
    """Number groups after +7/8 (10 digits): a final 4-digit group is dictated as «45 67»,
    a 7-digit one as «123 45 67»; other groups as written (``+7 7172 55-55-55``)."""
    out = list(groups)
    if not out or sum(map(len, out)) != 10:
        return out
    tail = out.pop()
    if len(tail) == 4:
        out += (tail[:2], tail[2:])
    elif len(tail) == 7:
        out += (tail[:3], tail[3:5], tail[5:])
    else:
        out.append(tail)
    return out


def _phone_groups(written: str) -> list[str]:
    groups = _DIGIT_RUN.findall(written)
    if len(groups) == 1:  # unbroken: country code, 3, 3, 2, 2
        run = groups[0]
        return [run[:-10], run[-10:-7], run[-7:-4], run[-4:-2], run[-2:]]
    if groups[0] == ("7" if written.startswith("+") else "8"):
        return [groups[0], *split_subscriber(groups[1:])]
    return groups


def dictate_phone(written: str) -> str:
    """Phone number in words: groups as numbers, leading zeros as «ноль». Commas between the
    groups give the pauses of dictation."""
    groups = []
    for group in _phone_groups(written):
        significant = group.lstrip("0")
        words = ["ноль"] * (len(group) - len(significant))
        if significant:
            words.append(cardinal(int(significant)))
        groups.append(" ".join(words))
    return ("плюс " if written.startswith("+") else "") + ", ".join(groups)


def _phone(match: re.Match[str]) -> str:
    return dictate_phone(match[0])


def _city_phone(match: re.Match[str]) -> str:
    rest = _NOT_DIGIT.sub("", match["rest"])
    if len(rest) != 10 or not _GROUPING_MARK.search(match[0]):
        return match[0]
    return dictate_phone(match[0])


def phones(text: str) -> str:
    """Phone numbers in words."""
    text = _FULL_PHONE.sub(_phone, text)
    text = _SOLID_PHONE.sub(_phone, text)
    text = _CITY_PHONE.sub(_city_phone, text)
    return _LOCAL_PHONE.sub(_phone, text)


# --- versions --------------------------------------------------------------------------------

_V_PREFIX = r"[vV]\.?\s?"
_VERSION = re.compile(
    rf"(?:(?P<word>\b(?:[Вв]ерси[яиюей]|[Vv]ersion))\s+(?:{_V_PREFIX})?|(?<![\w.]){_V_PREFIX})"
    r"(?P<number>\d+(?:\.\d+)*)(?![\d,]|\.\d)"
)


def _dotted_words(number: str) -> str:
    return " точка ".join(number_words(part) for part in number.split("."))


def _version(match: re.Match[str]) -> str:
    return f"{match['word'] or 'версия'} {_dotted_words(match['number'])}"


def versions(text: str) -> str:
    """Software versions by digit groups: ``v2.1`` → «версия два точка один»; ``3.12`` without
    "v" is left alone (it is a decimal)."""
    return _VERSION.sub(_version, text)


# --- digit grouping and dots --------------------------------------------------------------------

_SPACED_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?: \d{3})+(?![\d,]|\.\d)")
_DOTTED_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?:\.\d{3}){2,}(?![\d,]|\.\d)")
_DOTTED_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+){2,}(?!\d|\.\d)")
_DECIMAL_POINT = re.compile(r"(?<![\d,.])(\d+)\.(\d+)(?!\d|\.\d)")


def groups(text: str) -> str:
    """Join grouped digits, read multi-dot numbers by groups, decimal point → comma."""
    text = _SPACED_THOUSANDS.sub(lambda m: m[0].replace(" ", ""), text)
    text = _DOTTED_THOUSANDS.sub(lambda m: m[0].replace(".", ""), text)
    text = _DOTTED_NUMBER.sub(lambda m: _dotted_words(m[0]), text)
    return _DECIMAL_POINT.sub(r"\1,\2", text)
