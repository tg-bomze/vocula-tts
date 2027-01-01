"""Portuguese numerals of both norms: cardinals and ordinals as words."""

from __future__ import annotations

_UNITS = (
    "zero",
    "um",
    "dois",
    "três",
    "quatro",
    "cinco",
    "seis",
    "sete",
    "oito",
    "nove",
    "dez",
    "onze",
    "doze",
    "treze",
    "catorze",
    "quinze",
    "dezesseis",
    "dezessete",
    "dezoito",
    "dezenove",
)
_EUROPEAN_UNITS = (*_UNITS[:16], "dezasseis", "dezassete", "dezoito", "dezanove")
_SCALES = (
    (10**12, "um trilhão", "trilhões"),
    (10**9, "um bilhão", "bilhões"),
    (10**6, "um milhão", "milhões"),
)
_EUROPEAN_SCALES = ((10**12, "um bilião", "biliões"), (10**6, "um milhão", "milhões"))
_TENS = (
    "",
    "",
    "vinte",
    "trinta",
    "quarenta",
    "cinquenta",
    "sessenta",
    "setenta",
    "oitenta",
    "noventa",
)
_HUNDREDS = (
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
)


def _below_thousand(number: int, units: tuple[str, ...] = _UNITS) -> str:
    if number == 100:
        return "cem"
    hundreds, rest = divmod(number, 100)
    parts = [_HUNDREDS[hundreds]] if hundreds else []
    if rest:
        if rest < 20:
            parts.append(units[rest])
        else:
            tens, ones = divmod(rest, 10)
            parts.append(_TENS[tens] + (f" e {units[ones]}" if ones else ""))
    return " e ".join(parts)


def cardinal(number: int, european: bool = False) -> str:
    """Cardinal number as words: 2025 → "dois mil e vinte e cinco"; ``european`` — the
    European norm."""
    units = _EUROPEAN_UNITS if european else _UNITS
    if number == 0:
        return units[0]
    groups: list[tuple[int, str]] = []
    for base, one, many in _EUROPEAN_SCALES if european else _SCALES:
        count, number = divmod(number, base)
        if count:
            groups.append((count, one if count == 1 else f"{cardinal(count, european)} {many}"))
    thousands, number = divmod(number, 1000)
    if thousands:
        below = _below_thousand(thousands, units)
        groups.append((thousands, "mil" if thousands == 1 else f"{below} mil"))
    words = " ".join(text for _, text in groups)
    if number:
        tail = _below_thousand(number, units)
        # "e" before the last group if it is under a hundred or whole hundreds
        joint = " e " if groups and (number < 100 or number % 100 == 0) else " "
        words = (words + joint + tail) if words else tail
    return words


_ORDINALS = (
    *("", "primeiro", "segundo", "terceiro", "quarto", "quinto", "sexto", "sétimo", "oitavo"),
    "nono",
)
_ORDINAL_TENS = (
    *("", "décimo", "vigésimo", "trigésimo", "quadragésimo", "quinquagésimo", "sexagésimo"),
    *("septuagésimo", "octogésimo", "nonagésimo"),
)


def ordinal(number: int, ending: str = "o") -> str:
    """Ordinal number as words with an ending: 21 → "vigésimo primeiro", (3, "a") → "terceira";
    from a hundred up — the cardinal."""
    if not 0 < number < 100:
        return cardinal(number)
    tens, ones = divmod(number, 10)
    parts = [table[k] for table, k in ((_ORDINAL_TENS, tens), (_ORDINALS, ones)) if k]
    return " ".join(part[:-1] + ending for part in parts)
