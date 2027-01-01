"""Dutch numerals: cardinals (up to a million as one word), ordinals and years."""

from __future__ import annotations

_UNITS = (
    "nul",
    "een",
    "twee",
    "drie",
    "vier",
    "vijf",
    "zes",
    "zeven",
    "acht",
    "negen",
    "tien",
    "elf",
    "twaalf",
    "dertien",
    "veertien",
    "vijftien",
    "zestien",
    "zeventien",
    "achttien",
    "negentien",
)
_TENS = (
    "",
    "",
    "twintig",
    "dertig",
    "veertig",
    "vijftig",
    "zestig",
    "zeventig",
    "tachtig",
    "negentig",
)


def _below_hundred(number: int) -> str:
    if number < 20:
        return _UNITS[number]
    tens, ones = divmod(number, 10)
    if not ones:
        return _TENS[tens]
    unit = _UNITS[ones]
    joint = "ën" if unit.endswith("e") else "en"  # tweeëntwintig, drieëntwintig
    return unit + joint + _TENS[tens]


def _below_thousand(number: int) -> str:
    hundreds, rest = divmod(number, 100)
    head = "" if not hundreds else ("honderd" if hundreds == 1 else _UNITS[hundreds] + "honderd")
    return head + (_below_hundred(rest) if rest else "")


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "tweeduizendvijfentwintig"."""
    if number == 0:
        return _UNITS[0]
    parts: list[str] = []
    for base, one, many in (
        (10**12, "biljoen", "biljoen"),
        (10**9, "miljard", "miljard"),
        (10**6, "miljoen", "miljoen"),
    ):
        count, number = divmod(number, base)
        if count:
            parts.append(f"een {one}" if count == 1 else f"{cardinal(count)} {many}")
    thousands, number = divmod(number, 1000)
    word = ""
    if thousands:
        word = "duizend" if thousands == 1 else _below_thousand(thousands) + "duizend"
    if number:
        word += _below_thousand(number)
    if word:
        parts.append(word)
    return " ".join(parts)


_ORDINALS: dict[int, str] = {1: "eerste", 3: "derde", 8: "achtste"}


def ordinal(number: int) -> str:
    """Ordinal number as words: 2 → "tweede", 21 → "eenentwintigste"."""
    rest = number % 100
    if not 0 < rest < 20:
        return f"{cardinal(number)}ste"
    head = cardinal(number - rest) if number > rest else ""
    return head + (_ORDINALS.get(rest) or f"{_UNITS[rest]}de")


def year(number: int) -> str:
    """A year: 1984 → "negentienvierentachtig", 2024 — the cardinal."""
    if not 1100 <= number <= 1999:
        return cardinal(number)
    century, rest = divmod(number, 100)
    if not rest:
        return f"{_UNITS[century]}honderd"
    return f"{_UNITS[century]}{'honderd' if rest < 10 else ''}{_below_hundred(rest)}"
