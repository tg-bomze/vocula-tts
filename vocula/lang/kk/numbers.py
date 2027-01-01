"""Kazakh numerals and affix harmony for spoken numbers."""

from __future__ import annotations

import re
from typing import Literal

Row = Literal["back", "front"]
FinalClass = Literal["V", "S", "N", "Z", "K"]

ZERO = "нөл"
ONES: tuple[str, ...] = ("", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
TENS: tuple[str, ...] = (
    "",
    "он",
    "жиырма",
    "отыз",
    "қырық",
    "елу",
    "алпыс",
    "жетпіс",
    "сексен",
    "тоқсан",
)
HUNDRED = "жүз"
# Short scale up to 10^33, the same loanwords as in Russian; above that the count of
# дециллион is itself read as a number (мың дециллион).
_LARGE = "триллион квадриллион квинтиллион секстиллион септиллион октиллион нониллион дециллион"
SCALES: tuple[tuple[int, str], ...] = (
    *((10 ** (12 + 3 * k), word) for k, word in reversed(list(enumerate(_LARGE.split())))),
    (10**9, "миллиард"),
    (10**6, "миллион"),
    (10**3, "мың"),
)
MINUS = "минус"
POINT = "бүтін"
HALF = "жарым"
COLLECTIVE: dict[int, str] = {
    1: "біреу",
    2: "екеу",
    3: "үшеу",
    4: "төртеу",
    5: "бесеу",
    6: "алтау",
    7: "жетеу",
}
# Ordinal stems that are not ``word + (ы|і)ншы``.
ORDINAL_EXCEPTIONS: dict[str, str] = {"жиырма": "жиырмасыншы", "қырық": "қырқыншы"}
# Possessive stems with vowel loss (қырық -> қырқы).
POSSESSIVE_EXCEPTIONS: dict[str, str] = {"қырық": "қырқы"}

# Row of loanwords that the last-vowel rule gets wrong.
HARMONY_OVERRIDES: dict[str, Row] = {
    "рубль": "front",
    "литр": "front",
    "миллилитр": "front",
    "фильм": "front",
    "километр": "front",
    "процент": "front",
    "доллар": "back",
    "градус": "back",
    "еуро": "back",
    "евро": "back",
    "миллиард": "back",
    "миллион": "back",
    **dict.fromkeys(_LARGE.split(), "back"),
    "минут": "back",
    "секунд": "back",
}

_BACK = frozenset("аоұыяё")
_FRONT = frozenset("әеөүіэ")
_NATIVE_BACK = frozenset("қғұ")  # letters of native back-row words only
_CONSONANTS = frozenset("бвгғджзйклмнңпрстфхһцчшщ")
_VOWELS = _BACK | _FRONT | frozenset("уи")
_WORD = re.compile(r"[^\s\-]+$")


def _last_word(text: str) -> str:
    match = _WORD.search(text.strip().lower().replace("+", ""))
    return match[0] if match else ""


def harmony(text: str) -> Row:
    """Vowel row of the last word of ``text`` (decides a/e, ы/і in affixes).

    Rules: overrides for loans; word-final ``ь`` -> front (рубльге); otherwise the last of
    а о ұ ы я ё (back) / ә е ө ү і э (front); ``у`` between consonants is a true [u] in
    loans (минут, градус) -> back; ``и`` as the last vowel letter of a word without native
    back letters (қ ғ ұ) is a Russian [i] -> front (магазинге, таксиге); otherwise ``и``,
    ``ю`` and glide ``у`` are neutral. Fallbacks: и -> front, к/г -> front, otherwise back.
    """
    word = _last_word(text)
    if word in HARMONY_OVERRIDES:
        return HARMONY_OVERRIDES[word]
    if word.endswith("ь"):
        return "front"
    native_back = bool(set(word) & _NATIVE_BACK)
    for i in range(len(word) - 1, -1, -1):
        ch = word[i]
        if ch in _BACK:
            return "back"
        if ch in _FRONT:
            return "front"
        if ch == "и" and not native_back:
            return "front"
        if (
            ch == "у"
            and 0 < i < len(word) - 1
            and word[i - 1] in _CONSONANTS
            and word[i + 1] in _CONSONANTS
        ):
            return "back"
    if "и" in word or any(ch in "кг" for ch in word):
        return "front"
    return "back"


def final_class(text: str) -> FinalClass:
    """Class of the last sound of the last word: Vowel, Sonorant (л р у й и ю), Nasal
    (м н ң), Z (ж з) or K (voiceless + б в г д)."""
    word = _last_word(text).rstrip("ьъ")
    if not word:
        return "K"
    last = word[-1]
    if last in "лруйию":
        return "S"
    if last in _VOWELS:
        return "V"
    if last in "мнң":
        return "N"
    if last in "жз":
        return "Z"
    return "K"


def _pick(row: Row, back: str, front: str) -> str:
    return back if row == "back" else front


def _replace_last(text: str, word: str) -> str:
    match = _WORD.search(text.rstrip())
    if match is None:
        return text + word
    return text.rstrip()[: match.start()] + word


def ordinalize(text: str) -> str:
    """Turn the last word of a cardinal into an ordinal (бес -> бесінші, жиырма -> жиырмасыншы)."""
    word = _last_word(text)
    if word in ORDINAL_EXCEPTIONS:
        return _replace_last(text, ORDINAL_EXCEPTIONS[word])
    row = harmony(word)
    vowel_final = final_class(word) == "V"
    suffix = _pick(row, "ншы", "нші") if vowel_final else _pick(row, "ыншы", "інші")
    return text.rstrip() + suffix


def attach(text: str, morpheme: str, *, after_possessive: bool = False) -> str:
    """Append one affix to the last word of ``text`` by harmony and final-sound class.

    ``after_possessive`` selects the pronominal-n column used after 3rd-person possessives
    (Республикасы + да -> Республикасында). Returns the new text.
    """
    if morpheme == "ord":
        return ordinalize(text)
    text = text.rstrip()
    word = _last_word(text)
    row = harmony(word)
    cls = final_class(word)
    if after_possessive and morpheme in ("dat", "loc", "abl", "gen", "acc", "ins"):
        suffix = {
            "dat": _pick(row, "на", "не"),
            "loc": _pick(row, "нда", "нде"),
            "abl": _pick(row, "нан", "нен"),
            "gen": _pick(row, "ның", "нің"),
            "acc": "н",
            "ins": "мен",
        }[morpheme]
        return text + suffix
    if morpheme == "poss3":
        if word in POSSESSIVE_EXCEPTIONS:
            return _replace_last(text, POSSESSIVE_EXCEPTIONS[word])
        return text + (_pick(row, "сы", "сі") if cls == "V" else _pick(row, "ы", "і"))
    if morpheme == "dat":
        return text + (_pick(row, "қа", "ке") if cls == "K" else _pick(row, "ға", "ге"))
    if morpheme == "loc":
        return text + (_pick(row, "та", "те") if cls == "K" else _pick(row, "да", "де"))
    if morpheme == "abl":
        if cls == "K":
            return text + _pick(row, "тан", "тен")
        if cls == "N":
            return text + _pick(row, "нан", "нен")
        return text + _pick(row, "дан", "ден")
    if morpheme == "gen":
        if cls in ("V", "N"):
            return text + _pick(row, "ның", "нің")
        if cls == "K":
            return text + _pick(row, "тың", "тің")
        return text + _pick(row, "дың", "дің")
    if morpheme == "acc":
        if cls == "V":
            return text + _pick(row, "ны", "ні")
        if cls == "K":
            return text + _pick(row, "ты", "ті")
        return text + _pick(row, "ды", "ді")
    if morpheme == "ins":
        return text + {"Z": "бен", "K": "пен"}.get(cls, "мен")
    if morpheme == "pl":
        if cls == "K":
            return text + _pick(row, "тар", "тер")
        if cls in ("N", "Z") or word.rstrip("ьъ").endswith("л"):
            return text + _pick(row, "дар", "дер")
        return text + _pick(row, "лар", "лер")
    if morpheme == "sim":
        return text + (_pick(row, "тай", "тей") if cls == "K" else _pick(row, "дай", "дей"))
    if morpheme == "approx":
        if cls == "K":
            return text + _pick(row, "таған", "теген")
        if cls in ("V", "S") and not word.endswith("л"):
            return text + _pick(row, "лаған", "леген")
        return text + _pick(row, "даған", "деген")
    raise ValueError(f"unknown morpheme {morpheme!r}")


def attach_all(text: str, morphemes: list[str], *, after_possessive: bool = False) -> str:
    """Attach a chain of morphemes in order, tracking the possessive state."""
    possessive = after_possessive
    for morpheme in morphemes:
        text = attach(text, morpheme, after_possessive=possessive)
        possessive = morpheme == "poss3"
    return text


def _below_thousand(n: int) -> list[str]:
    words: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words += [HUNDRED] if hundreds == 1 else [ONES[hundreds], HUNDRED]
    tens, ones = divmod(rest, 10)
    if tens:
        words.append(TENS[tens])
    if ones:
        words.append(ONES[ones])
    return words


def cardinal(n: int) -> str:
    """Cardinal number in words: 23 -> жиырма үш, 1957 -> бір мың тоғыз жүз елу жеті."""
    if n < 0:
        return f"{MINUS} {cardinal(-n)}"
    if n == 0:
        return ZERO
    words: list[str] = []
    rest = n
    for scale, name in SCALES:
        count, rest = divmod(rest, scale)
        if not count:
            continue
        if scale == 1000 and count == 1 and n == 1000:
            words.append(name)  # a bare thousand is just "мың"
        elif count >= 1000:  # only the top scale: мың дециллион
            words += [cardinal(count), name]
        else:
            words += [*_below_thousand(count), name]
    words += _below_thousand(rest)
    return " ".join(words)


def ordinal(n: int) -> str:
    """Ordinal number in words: 5 -> бесінші, 20 -> жиырмасыншы, 40 -> қырқыншы."""
    return ordinalize(cardinal(n))


def collective(n: int) -> str:
    """Collective numeral (1-7 only): 2 -> екеу, 6 -> алтау."""
    if n not in COLLECTIVE:
        raise ValueError(f"collective numerals exist only for 1-7, got {n}")
    return COLLECTIVE[n]


def digits(text: str) -> str:
    """Read a digit string one digit at a time (leading zeros, codes)."""
    return " ".join(cardinal(int(d)) for d in text if d.isdigit())


def decimal(integer: int, fraction: str) -> str:
    """Decimal fraction: (0, "5") -> нөл бүтін оннан бес; (10, "02") -> он бүтін жүзден екі."""
    denominator = attach(cardinal(10 ** len(fraction)), "abl")
    return f"{cardinal(integer)} {POINT} {denominator} {cardinal(int(fraction))}"


def fraction(numerator: int, denominator: int, whole: int | None = None) -> str:
    """Common fraction, denominator first in the ablative: 1/3 -> үштен бір."""
    said = f"{attach(cardinal(denominator), 'abl')} {cardinal(numerator)}"
    return f"{cardinal(whole)} {POINT} {said}" if whole is not None else said
