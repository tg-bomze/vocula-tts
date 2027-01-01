"""French numerals: cardinals and ordinals as words (traditional spelling with hyphens)."""

from __future__ import annotations

_UNITS = (
    "zéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
    "dix-sept",
    "dix-huit",
    "dix-neuf",
)
_TENS = ("", "", "vingt", "trente", "quarante", "cinquante", "soixante")


def _below_hundred(number: int) -> str:
    if number < 20:
        return _UNITS[number]
    tens, ones = divmod(number, 10)
    if tens in (7, 9):  # soixante-dix, quatre-vingt-dix
        head = "soixante" if tens == 7 else "quatre-vingt"
        rest = 10 + ones
        joint = " et " if tens == 7 and ones == 1 else "-"
        return head + joint + _UNITS[rest]
    if tens == 8:
        return "quatre-vingts" if not ones else "quatre-vingt-" + _UNITS[ones]
    if not ones:
        return _TENS[tens]
    joint = " et " if ones == 1 else "-"
    return _TENS[tens] + joint + _UNITS[ones]


def _below_thousand(number: int, final: bool = True) -> str:
    hundreds, rest = divmod(number, 100)
    parts: list[str] = []
    if hundreds:
        if hundreds == 1:
            parts.append("cent")
        else:
            plural = "s" if not rest and final else ""
            parts.append(f"{_UNITS[hundreds]} cent{plural}")
    if rest:
        words = _below_hundred(rest)
        if not final and words == "quatre-vingts":
            words = "quatre-vingt"
        parts.append(words)
    return " ".join(parts)


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "deux mille vingt-cinq"."""
    if number == 0:
        return _UNITS[0]
    parts: list[str] = []
    for base, one, many in (
        (10**12, "un billion", "billions"),
        (10**9, "un milliard", "milliards"),
        (10**6, "un million", "millions"),
    ):
        count, number = divmod(number, base)
        if count:
            parts.append(one if count == 1 else f"{cardinal(count)} {many}")
    thousands, number = divmod(number, 1000)
    if thousands:
        parts.append("mille" if thousands == 1 else f"{_below_thousand(thousands, False)} mille")
    if number:
        parts.append(_below_thousand(number))
    return " ".join(parts)


def ordinal(number: int, feminine: bool = False) -> str:
    """Ordinal number as words: 1 → "premier", 21 → "vingt et unième"."""
    if number == 1:
        return "première" if feminine else "premier"
    words = cardinal(number)
    if words.endswith("cinq"):
        words += "u"
    elif words.endswith("neuf"):
        words = words[:-1] + "v"
    elif words.endswith(("vingts", "cents", "millions", "e")):
        words = words[:-1]
    return f"{words}ième"
