"""Spanish numerals: cardinals and ordinals as words (with written accents)."""

from __future__ import annotations

_UNITS = (
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
)
_TENS = ("", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)


def _below_thousand(number: int) -> str:
    if number == 100:
        return "cien"
    hundreds, rest = divmod(number, 100)
    parts = [_HUNDREDS[hundreds]] if hundreds else []
    if rest < 30:
        if rest:
            parts.append(_UNITS[rest])
    else:
        tens, ones = divmod(rest, 10)
        parts.append(_TENS[tens] + (f" y {_UNITS[ones]}" if ones else ""))
    return " ".join(parts)


def _apocope(words: str) -> str:
    """Before a noun (mil, millón) "uno" → "un", "veintiuno" → "veintiún"."""
    if words.endswith("veintiuno"):
        return words[: -len("veintiuno")] + "veintiún"
    if words == "uno" or words.endswith(" uno"):
        return words[:-3] + "un"
    return words


def _scale(count: int, one: str, many: str) -> str:
    return f"un {one}" if count == 1 else f"{_apocope(cardinal(count))} {many}"


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "dos mil veinticinco"."""
    if number == 0:
        return _UNITS[0]
    parts: list[str] = []
    billions, number = divmod(number, 10**12)
    if billions:
        parts.append(_scale(billions, "billón", "billones"))
    millions, number = divmod(number, 10**6)
    if millions:
        parts.append(_scale(millions, "millón", "millones"))
    thousands, number = divmod(number, 1000)
    if thousands:
        parts.append("mil" if thousands == 1 else f"{_apocope(_below_thousand(thousands))} mil")
    if number:
        parts.append(_below_thousand(number))
    return " ".join(parts)


_ORDINALS = (
    *("", "primero", "segundo", "tercero", "cuarto", "quinto", "sexto", "séptimo", "octavo"),
    "noveno",
)
_ORDINAL_TENS = (
    *("", "décimo", "vigésimo", "trigésimo", "cuadragésimo", "quincuagésimo", "sexagésimo"),
    *("septuagésimo", "octogésimo", "nonagésimo"),
)


def ordinal(number: int, ending: str = "o") -> str:
    """Ordinal number as words with an ending: 21 → "vigésimo primero", (3, "a") → "tercera";
    from a hundred up Spanish says cardinals."""
    if not 0 < number < 100:
        return cardinal(number)
    if number in (11, 12):
        return ("undécim" if number == 11 else "duodécim") + ending
    tens, ones = divmod(number, 10)
    parts = [table[k] for table, k in ((_ORDINAL_TENS, tens), (_ORDINALS, ones)) if k]
    return " ".join(part[:-1] + ending for part in parts)
