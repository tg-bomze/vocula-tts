"""German numerals: cardinals (up to a million as one word), ordinals and years."""

from __future__ import annotations

_UNITS = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_TENS = (
    "",
    "",
    "zwanzig",
    "dreißig",
    "vierzig",
    "fünfzig",
    "sechzig",
    "siebzig",
    "achtzig",
    "neunzig",
)


def _unit(number: int) -> str:
    """One inside a compound number: "ein", not "eins"."""
    return "ein" if number == 1 else _UNITS[number]


def _below_hundred(number: int, final: bool) -> str:
    if number < 20:
        return _UNITS[number] if final or number != 1 else "ein"
    tens, ones = divmod(number, 10)
    return (f"{_unit(ones)}und" if ones else "") + _TENS[tens]


def _below_thousand(number: int, final: bool = True) -> str:
    hundreds, rest = divmod(number, 100)
    head = "" if not hundreds else ("hundert" if hundreds == 1 else _unit(hundreds) + "hundert")
    return head + (_below_hundred(rest, final) if rest else "")


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "zweitausendfünfundzwanzig"."""
    if number == 0:
        return _UNITS[0]
    parts: list[str] = []
    for base, one, many in (
        (10**12, "eine Billion", "Billionen"),
        (10**9, "eine Milliarde", "Milliarden"),
        (10**6, "eine Million", "Millionen"),
    ):
        count, number = divmod(number, base)
        if count:
            parts.append(one if count == 1 else f"{cardinal(count)} {many}")
    thousands, number = divmod(number, 1000)
    word = ""
    if thousands:
        word = "tausend" if thousands == 1 else _below_thousand(thousands, final=False) + "tausend"
    if number:
        word += _below_thousand(number)
    if word:
        parts.append(word)
    return " ".join(parts).lower()


_ORDINAL_STEMS: dict[int, str] = {1: "erst", 3: "dritt", 7: "siebt", 8: "acht"}


def ordinal(number: int, ending: str = "e") -> str:
    """Ordinal number as words with an adjective ending: 3 → "dritte", 21 → "einundzwanzigste"."""
    rest = number % 100
    if not 0 < rest < 20:
        return f"{cardinal(number)}st{ending}"
    head = cardinal(number - rest) if number > rest else ""
    return f"{head}{_ORDINAL_STEMS.get(rest) or _UNITS[rest] + 't'}{ending}"


def year(number: int) -> str:
    """A year: 1984 → "neunzehnhundertvierundachtzig", 2024 — the cardinal."""
    if not 1100 <= number <= 1999:
        return cardinal(number)
    century, rest = divmod(number, 100)
    return f"{_UNITS[century]}hundert{_below_hundred(rest, True) if rest else ''}"
