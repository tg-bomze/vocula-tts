"""Italian numerals: cardinals (up to a million as one word) and ordinals."""

from __future__ import annotations

_UNITS = (
    "zero",
    "uno",
    "due",
    "tre",
    "quattro",
    "cinque",
    "sei",
    "sette",
    "otto",
    "nove",
    "dieci",
    "undici",
    "dodici",
    "tredici",
    "quattordici",
    "quindici",
    "sedici",
    "diciassette",
    "diciotto",
    "diciannove",
)
_TENS = (
    "",
    "",
    "venti",
    "trenta",
    "quaranta",
    "cinquanta",
    "sessanta",
    "settanta",
    "ottanta",
    "novanta",
)


def _below_hundred(number: int) -> str:
    if number < 20:
        return _UNITS[number]
    tens, ones = divmod(number, 10)
    word = _TENS[tens]
    if ones in (1, 8):  # ventuno, ventotto
        word = word[:-1]
    if ones == 3:
        return word + "tré"
    return word + (_UNITS[ones] if ones else "")


def _below_thousand(number: int) -> str:
    hundreds, rest = divmod(number, 100)
    head = "" if not hundreds else ("cento" if hundreds == 1 else _UNITS[hundreds] + "cento")
    if not rest:
        return head
    tail = _below_hundred(rest)
    if head and tail == "tre":
        tail = "tré"
    return head + tail


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "duemilaventicinque"."""
    if number == 0:
        return _UNITS[0]
    parts: list[str] = []
    for base, one, many in ((10**9, "un miliardo", "miliardi"), (10**6, "un milione", "milioni")):
        count, number = divmod(number, base)
        if count:
            parts.append(one if count == 1 else f"{cardinal(count)} {many}")
    thousands, number = divmod(number, 1000)
    word = ""
    if thousands:
        word = "mille" if thousands == 1 else _below_thousand(thousands) + "mila"
    if number:
        tail = _below_thousand(number)
        word += "tré" if word and tail == "tre" else tail
    if word:
        parts.append(word)
    return " ".join(parts)


_ORDINALS = (
    *("", "primo", "secondo", "terzo", "quarto", "quinto", "sesto", "settimo", "ottavo", "nono"),
    "decimo",
)


def ordinal(number: int, ending: str = "o") -> str:
    """Ordinal number as words with an ending: 20 → "ventesimo", (3, "a") → "terza"."""
    if number < len(_ORDINALS):
        return _ORDINALS[number][:-1] + ending
    words = cardinal(number)
    if words.endswith("tré"):
        words = words[:-1] + "e"
    elif not words.endswith("sei"):
        words = words[:-1]
    return f"{words}esim{ending}"
