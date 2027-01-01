"""Polish numerals: cardinals and ordinals as words."""

from __future__ import annotations

from ..common.text import compose

_UNITS = (
    "zero",
    "jeden",
    "dwa",
    "trzy",
    "cztery",
    "pięć",
    "sześć",
    "siedem",
    "osiem",
    "dziewięć",
    "dziesięć",
    "jedenaście",
    "dwanaście",
    "trzynaście",
    "czternaście",
    "piętnaście",
    "szesnaście",
    "siedemnaście",
    "osiemnaście",
    "dziewiętnaście",
)
_TENS = (
    "",
    "",
    "dwadzieścia",
    "trzydzieści",
    "czterdzieści",
    "pięćdziesiąt",
    "sześćdziesiąt",
    "siedemdziesiąt",
    "osiemdziesiąt",
    "dziewięćdziesiąt",
)
_HUNDREDS = (
    "",
    "sto",
    "dwieście",
    "trzysta",
    "czterysta",
    "pięćset",
    "sześćset",
    "siedemset",
    "osiemset",
    "dziewięćset",
)


def _below_thousand(number: int) -> str:
    hundreds, rest = divmod(number, 100)
    parts = [_HUNDREDS[hundreds]] if hundreds else []
    if rest < 20:
        if rest:
            parts.append(_UNITS[rest])
    else:
        tens, ones = divmod(rest, 10)
        parts.append(_TENS[tens])
        if ones:
            parts.append(_UNITS[ones])
    return " ".join(parts)


def _form(count: int, one: str, few: str, many: str) -> str:
    if count == 1:
        return one
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return few
    return many


def _scale(one: str, few: str, many: str):
    def words(count: int) -> str:
        if count == 1:
            return one
        return f"{cardinal(count)} {_form(count, one, few, many)}"

    return words


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "dwa tysiące dwadzieścia pięć"."""
    if number == 0:
        return _UNITS[0]
    return compose(
        number,
        [
            (10**12, _scale("bilion", "biliony", "bilionów")),
            (10**9, _scale("miliard", "miliardy", "miliardów")),
            (10**6, _scale("milion", "miliony", "milionów")),
            (1000, _scale("tysiąc", "tysiące", "tysięcy")),
        ],
        _below_thousand,
    )


_STEMS: dict[int, str] = {
    1: "pierwsz", 2: "drug", 3: "trzec", 4: "czwart", 5: "piąt", 6: "szóst", 7: "siódm", 8: "ósm",
    9: "dziewiąt", 10: "dziesiąt", 11: "jedenast", 12: "dwunast", 13: "trzynast",
    14: "czternast", 15: "piętnast", 16: "szesnast", 17: "siedemnast", 18: "osiemnast",
    19: "dziewiętnast", 20: "dwudziest", 30: "trzydziest", 40: "czterdziest",
    50: "pięćdziesiąt", 60: "sześćdziesiąt", 70: "siedemdziesiąt", 80: "osiemdziesiąt",
    90: "dziewięćdziesiąt", 100: "setn", 200: "dwusetn", 300: "trzechsetn", 400: "czterechsetn",
    500: "pięćsetn", 600: "sześćsetn", 700: "siedemsetn", 800: "osiemsetn", 900: "dziewięćsetn",
    1000: "tysięczn", 2000: "dwutysięczn",
}  # fmt: skip


def _adjective(number: int, ending: str) -> str:
    """drugi, drugiego, trzecia: i in place of y and before e after g and c."""
    stem = _STEMS[number]
    if number in (2, 3):
        if ending.startswith("y"):
            ending = "i" + ending[1:]
        elif ending.startswith("e") or number == 3:
            ending = "i" + ending
    return stem + ending


def ordinal(number: int, ending: str = "y") -> str:
    """Ordinal number as words; ``ending`` — the one of a hard adjective: 5 → "piąty",
    (2024, "ego") → "dwa tysiące dwudziestego czwartego" (tens and units both decline)."""
    tens, ones = number % 100 // 10 * 10, number % 10
    if number in _STEMS:
        declined = [number]
    elif number % 100 in _STEMS:
        declined = [number % 100]
    elif number % 100:
        declined = [tens, ones]
    elif number % 1000 in _STEMS:
        declined = [number % 1000]
    else:
        return cardinal(number)
    head = number - sum(declined)
    said = [cardinal(head)] if head else []
    return " ".join(said + [_adjective(part, ending) for part in declined])
