"""Russian numerals as words."""

from __future__ import annotations

from dataclasses import dataclass

CASES: tuple[str, ...] = ("nom", "gen", "dat", "acc", "ins", "prep")
_NOM, _GEN, _DAT, _ACC, _INS, _PREP = range(len(CASES))

Paradigm = tuple[str, ...]


def _words(text: str) -> tuple[str, ...]:
    """Space-separated words of a string: keeps form tables short and readable as text."""
    return tuple(text.split())


def _paradigm(forms: str) -> Paradigm:
    """Paradigm from a string of six space-separated forms, cases in ``CASES`` order."""
    result = _words(forms)
    if len(result) != len(CASES):
        raise ValueError(f"a paradigm must have {len(CASES)} forms: {forms!r}")
    return result


def _case_index(case: str) -> int:
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}, expected one of {CASES}")
    return CASES.index(case)


def _soft_paradigm(nominative: str, oblique_stem: str | None = None) -> Paradigm:
    """Numeral ending in «-ь» (пять…девятнадцать, двадцать, тридцать).

    Oblique cases end in «-и», the instrumental in «-ью». ``oblique_stem`` is needed for a
    fleeting vowel: «восемь» → «восьми», but «восемью».
    """
    stem = nominative[:-1]
    oblique = oblique_stem or stem
    return (nominative, oblique + "и", oblique + "и", nominative, stem + "ью", oblique + "и")


# --- cardinals: units -----------------------------------------------------------------------

_ZERO = _paradigm("ноль ноля нолю ноль нолём ноле")

# «Один» by gender; "pl" is for plural-only nouns («одни сутки»).
_ONE: dict[str, Paradigm] = {
    "m": _paradigm("один одного одному один одним одном"),
    "f": _paradigm("одна одной одной одну одной одной"),
    "n": _paradigm("одно одного одному одно одним одном"),
    "pl": _paradigm("одни одних одним одни одними одних"),
}

# «Два», «три», «четыре» in masculine and neuter; in feminine only «две» differs.
_PAUCAL: dict[int, Paradigm] = {
    2: _paradigm("два двух двум два двумя двух"),
    3: _paradigm("три трёх трём три тремя трёх"),
    4: _paradigm("четыре четырёх четырём четыре четырьмя четырёх"),
}
_TWO_FEMININE = _paradigm("две двух двум две двумя двух")

# Collectives, for plural-only nouns («двое суток»).
_COLLECTIVE: dict[int, Paradigm] = {
    2: _paradigm("двое двоих двоим двое двоими двоих"),
    3: _paradigm("трое троих троим трое троими троих"),
    4: _paradigm("четверо четверых четверым четверо четверыми четверых"),
}


def _small_table() -> tuple[Paradigm, ...]:
    """Masculine paradigms for 0–19; the index equals the number."""
    table = [_ZERO, _ONE["m"], _PAUCAL[2], _PAUCAL[3], _PAUCAL[4]]
    soft = (
        "пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать "
        "пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"
    )
    for word in _words(soft):
        table.append(_soft_paradigm(word, "восьм" if word == "восемь" else None))
    return tuple(table)


_SMALL: tuple[Paradigm, ...] = _small_table()

# --- cardinals: tens and hundreds ----------------------------------------------------------


def _tens_table() -> dict[int, Paradigm]:
    """Paradigms of round tens 20–90, keyed by the tens digit."""
    table = {
        2: _soft_paradigm("двадцать"),
        3: _soft_paradigm("тридцать"),
        4: _paradigm("сорок сорока сорока сорок сорока сорока"),
        9: _paradigm("девяносто девяноста девяноста девяносто девяноста девяноста"),
    }
    # 50–80 decline in both parts: «пятидесяти», «пятьюдесятью».
    fifties = _words("пятьдесят шестьдесят семьдесят восемьдесят")
    for digit, word in zip(range(5, 9), fifties, strict=True):
        first = _SMALL[digit]
        table[digit] = (
            word,
            first[_GEN] + "десяти",
            first[_DAT] + "десяти",
            word,
            first[_INS] + "десятью",
            first[_PREP] + "десяти",
        )
    return table


_TENS: dict[int, Paradigm] = _tens_table()

# Direct cases of hundreds; the index is the hundreds digit (empty at zero).
_HUNDREDS_DIRECT: tuple[str, ...] = ("",) + _words(
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот"
)
# Oblique cases of hundreds from 200: the cardinal in the same case + «-сот/-стам/-стами/-стах».
_HUNDREDS_SUFFIX: dict[int, str] = {_GEN: "сот", _DAT: "стам", _INS: "стами", _PREP: "стах"}


def _hundreds_word(hundreds: int, case_index: int) -> str:
    if case_index in (_NOM, _ACC):
        return _HUNDREDS_DIRECT[hundreds]
    if hundreds == 1:
        return "ста"
    return _SMALL[hundreds][case_index] + _HUNDREDS_SUFFIX[case_index]


# --- scales -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Scale:
    """Scale noun: value, gender, singular and plural paradigms, ordinal stem."""

    value: int
    gender: str
    singular: Paradigm
    plural: Paradigm
    ordinal_stem: str


def _masculine_scale(value: int, word: str) -> _Scale:
    w = word
    return _Scale(
        value,
        "m",
        _paradigm(f"{w} {w}а {w}у {w} {w}ом {w}е"),
        _paradigm(f"{w}ы {w}ов {w}ам {w}ы {w}ами {w}ах"),
        w + "н",
    )


# Short scale, as is usual in Russian: each next scale is a thousand times larger.
_LARGE_SCALES = (
    "триллион квадриллион квинтиллион секстиллион септиллион октиллион нониллион дециллион"
)

_SCALES: tuple[_Scale, ...] = (
    *(
        _masculine_scale(10 ** (12 + 3 * k), word)
        for k, word in reversed(list(enumerate(_LARGE_SCALES.split())))
    ),
    _masculine_scale(10**9, "миллиард"),
    _masculine_scale(10**6, "миллион"),
    _Scale(
        10**3,
        "f",
        _paradigm("тысяча тысячи тысяче тысячу тысячей тысяче"),
        _paradigm("тысячи тысяч тысячам тысячи тысячами тысячах"),
        "тысячн",
    ),
)


def _ends_in_one(count: int) -> bool:
    """Agrees like «один»: 1, 21, 101, but not 11, 111."""
    return count % 10 == 1 and count % 100 != 11


def _plural_class(count: int) -> int:
    """0 — like «один», 1 — like «два…четыре», 2 — like «пять» (for a non-negative ``count``)."""
    if _ends_in_one(count):
        return 0
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return 1
    return 2


def _decompose(n: int) -> list[tuple[int, _Scale | None]]:
    """Non-zero scales from the top down: (count, scale); ``None`` is the remainder below 1000.

    The count in the top scale (decillions) has no upper bound.
    """
    parts: list[tuple[int, _Scale | None]] = []
    for scale in _SCALES:
        count, n = divmod(n, scale.value)
        if count:
            parts.append((count, scale))
    if n:
        parts.append((n, None))
    return parts


def _triad(value: int) -> tuple[int, int, int]:
    """Hundreds, tens and units; 10–19 go entirely to units (tens are then zero)."""
    hundreds, rest = divmod(value, 100)
    if rest < 20:
        return hundreds, 0, rest
    return hundreds, rest // 10, rest % 10


def _units_word(
    units: int, case_index: int, gender: str, animate: object, plural: object, compound: bool
) -> str:
    """Units 1–19 in agreement with the noun.

    The animate accusative equals the genitive: for «один» in the masculine and with plural-only
    nouns, for collectives always, for «два…четыре» except in the neuter and in compound numbers
    («вижу двух котов», but «двадцать два кота»).
    """
    if units == 1:
        forms = _ONE["pl" if plural else gender]
        genitive_like = bool(plural) or gender == "m"
    elif units <= 4 and plural:
        forms, genitive_like = _COLLECTIVE[units], True
    elif units <= 4:
        forms = _TWO_FEMININE if units == 2 and gender == "f" else _PAUCAL[units]
        genitive_like = gender != "n" and not compound
    else:
        forms, genitive_like = _SMALL[units], False
    if animate and case_index == _ACC and genitive_like:
        return forms[_GEN]
    return forms[case_index]


def _count_words(
    value: int,
    case_index: int,
    gender: str,
    animate: object = False,
    plural: object = False,
    compound: bool = False,
) -> list[str]:
    """Words for ``value`` within a scale; ``compound`` — the number has other scales too."""
    hundreds, tens, units = _triad(value)
    words: list[str] = []
    if hundreds:
        words.append(_hundreds_word(hundreds, case_index))
    if tens:
        words.append(_TENS[tens][case_index])
    if units:
        compound = compound or bool(words)
        words.append(_units_word(units, case_index, gender, animate, plural, compound))
    return words


def _scale_noun(scale: _Scale, count: int, case_index: int) -> str:
    """Scale noun after a count: «тысяча», «две тысячи», «пяти тысячам»."""
    kind = _plural_class(count)
    if case_index not in (_NOM, _ACC):
        return scale.singular[case_index] if kind == 0 else scale.plural[case_index]
    if kind == 0:
        return scale.singular[case_index]
    return scale.singular[_GEN] if kind == 1 else scale.plural[_GEN]


def _scale_words(count: int, scale: _Scale, case_index: int, first: bool) -> list[str]:
    """A whole scale; at the start of a number «одна тысяча», «один миллион» drop «один».

    A count from a thousand up (only possible in the top scale) is read as a whole number.
    """
    if count >= 1000:
        head = cardinal(count, CASES[case_index], scale.gender).split(" ")
        if count % 1000 == 0:  # «тысяча», «миллион» govern the genitive: «трём тысячам дециллионов»
            return [*head, scale.plural[_GEN]]
    elif first and count == 1:
        head = []
    else:
        head = _count_words(count, case_index, scale.gender)
    return [*head, _scale_noun(scale, count, case_index)]


def cardinal(
    n: int,
    case: str = "nom",
    gender: str = "m",
    animate: bool = False,
    plural: bool = False,
) -> str:
    """Cardinal numeral ``n`` in case ``case``.

    ``gender`` is the noun's gender (``m``, ``f``, ``n``); ``animate`` — an animate noun
    («вижу двух котов»); ``plural`` — a plural-only noun («двое суток»).
    """
    if n < 0:
        return "минус " + cardinal(-n, case, gender, animate, plural)
    case_index = _case_index(case)
    if n == 0:
        return _ZERO[case_index]
    parts = _decompose(n)
    words: list[str] = []
    for position, (count, scale) in enumerate(parts):
        if scale is not None:
            words += _scale_words(count, scale, case_index, first=position == 0)
        else:
            compound = len(parts) > 1
            words += _count_words(count, case_index, gender, animate, plural, compound)
    return " ".join(words)


# --- ordinals -----------------------------------------------------------------------------

_ORDINAL_SMALL: tuple[str, ...] = _words(
    "нулев перв втор трет четвёрт пят шест седьм восьм девят десят одиннадцат двенадцат "
    "тринадцат четырнадцат пятнадцат шестнадцат семнадцат восемнадцат девятнадцат"
)
_ORDINAL_TENS: dict[int, str] = dict(
    zip(
        range(2, 10),
        _words("двадцат тридцат сороков пятидесят шестидесят семидесят восьмидесят девяност"),
        strict=True,
    )
)
# Stems with a stressed ending: «второй», «сороковой», not «-ый».
_STRESSED_ENDING: frozenset[str] = frozenset(_words("нулев втор шест седьм восьм сороков"))
_SOFT_STEM = "трет"
# Adjective endings by gender (or "pl") and case: hard and soft (with «ь»).
_ADJECTIVE_ENDINGS: dict[bool, dict[str, Paradigm]] = {
    False: {
        "m": _paradigm("ый ого ому ый ым ом"),
        "f": _paradigm("ая ой ой ую ой ой"),
        "n": _paradigm("ое ого ому ое ым ом"),
        "pl": _paradigm("ые ых ым ые ыми ых"),
    },
    True: {
        "m": _paradigm("ий ьего ьему ий ьим ьем"),
        "f": _paradigm("ья ьей ьей ью ьей ьей"),
        "n": _paradigm("ье ьего ьему ье ьим ьем"),
        "pl": _paradigm("ьи ьих ьим ьи ьими ьих"),
    },
}


def _adjective(stem: str, case: str, gender: str, plural: object, animate: object) -> str:
    """Ordinal stem with an adjective ending."""
    number = "pl" if plural else gender
    endings = _ADJECTIVE_ENDINGS[stem == _SOFT_STEM][number]
    case_index = _case_index(case)
    if animate and case_index == _ACC and number in ("m", "pl"):
        case_index = _GEN
    ending = endings[case_index]
    if ending == "ый" and stem in _STRESSED_ENDING:
        ending = "ой"
    return stem + ending


def compound_prefix(n: int) -> str:
    """First part of a compound word for ``0 < n < 1000``: «двух» (тысячный), «пяти» (летний).

    Hundreds and tens are genitive («двухсот», «пятидесяти», «сорока»), but «сто», «девяносто»
    and «одно» do not change. Zero gives an empty string.
    """
    if n < 0:
        raise ValueError(f"no compound-word form for a negative number {n}")
    hundreds, tens, units = _triad(n)
    pieces: list[str] = []
    if hundreds:
        pieces.append("сто" if hundreds == 1 else _hundreds_word(hundreds, _GEN))
    if tens:
        pieces.append("девяносто" if tens == 9 else _TENS[tens][_GEN])
    if units:
        pieces.append("одно" if units == 1 else _SMALL[units][_GEN])
    return "".join(pieces)


def _ordinal_stem(n: int) -> tuple[list[str], str]:
    """Words before the last one and the stem of the last word of the ordinal ``n``.

    Leading scales are read as nominative cardinals («две тысячи пятый»), while the last
    non-zero scale merges with its scale noun into one word («двухтысячный», «стомиллионный»).
    """
    if n < 0:
        raise ValueError(f"no ordinal numeral for a negative number {n}")
    if n == 0:
        return [], _ORDINAL_SMALL[0]
    *before, (count, scale) = _decompose(n)
    head: list[str] = []
    for position, (scale_count, leading_scale) in enumerate(before):
        assert leading_scale is not None
        head += _scale_words(scale_count, leading_scale, _NOM, first=position == 0)
    if scale is not None:
        if count >= 1000:  # «тысячидециллионный»: the count in the genitive, written solid
            prefix = cardinal(count, "gen").replace(" ", "")
        else:
            prefix = "" if count == 1 else compound_prefix(count)
        return head, prefix + scale.ordinal_stem
    hundreds, tens, units = _triad(count)
    if not (tens or units):
        return head, "сот" if hundreds == 1 else _hundreds_word(hundreds, _GEN)
    if hundreds:
        head.append(_HUNDREDS_DIRECT[hundreds])
    if not units:
        return head, _ORDINAL_TENS[tens]
    if tens:
        head.append(_TENS[tens][_NOM])
    return head, _ORDINAL_SMALL[units]


def ordinal(
    n: int,
    case: str = "nom",
    gender: str = "m",
    plural: bool = False,
    animate: bool = False,
) -> str:
    """Ordinal numeral: ``1999`` → «тысяча девятьсот девяносто девятый».

    A negative ``n`` raises ``ValueError``.
    """
    head, stem = _ordinal_stem(n)
    return " ".join([*head, _adjective(stem, case, gender, plural, animate)])


# --- fractions and digits -----------------------------------------------------------------


def _share(stem: str, count: int, case: str) -> str:
    """Fraction part after the numerator ``count``: «одна третья», «две третьих», «пяти третьим»."""
    if _ends_in_one(count):
        return _adjective(stem, case, "f", False, False)
    return _adjective(stem, "gen" if case in ("nom", "acc") else case, "f", True, True)


def decimal(whole: str, fraction_digits: str, case: str = "nom") -> str:
    """Decimal fraction from digit strings: ``("3", "05")`` → «три целых пять сотых».

    Without a fractional part it is just a cardinal number.
    """
    if not fraction_digits:
        return cardinal(int(whole), case)
    integer = int(whole)
    words = [cardinal(integer, case, "f"), _share("цел", integer, case)]
    numerator = int(fraction_digits)
    words.append(cardinal(numerator, case, "f"))
    head, stem = _ordinal_stem(10 ** len(fraction_digits))
    words += [*head, _share(stem, numerator, case)]
    return " ".join(words)


def fraction(numerator: int, denominator: int, case: str = "nom") -> str:
    """Common fraction: ``(3, 4)`` → «три четвёртых»."""
    count = cardinal(numerator, case, "f")
    head, stem = _ordinal_stem(denominator)
    return " ".join([count, *head, _share(stem, numerator, case)])


def digits(text: str) -> str:
    """Digit-by-digit reading: ``"007"`` → «ноль ноль семь»."""
    return " ".join([_SMALL[int(char)][_NOM] for char in text])
