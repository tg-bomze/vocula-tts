"""Number–noun agreement: case, gender, number, stress in numerals."""

from __future__ import annotations

from collections.abc import Sequence

from .. import numerals
from .nouns import CASES, FORMS, NOUNS, Noun, plain
from .tables import (
    CARDINAL_ENDINGS,
    FEMININE_SOFT,
    MASCULINE_A,
    OBLIQUE_PLURAL,
    ORDINAL_ENDINGS,
    PREPOSITIONS,
    SINGULAR_INSTRUMENTAL,
)

Value = int | str  # integer, or decimal as a string with a comma («1,5»)

# --- stress in numerals ------------------------------------------------------------------------


def _numeral_accents() -> dict[str, str]:
    """Numeral forms that need an explicit "+": homographs and unusual stress."""
    table = {"один": "од+ин", "сорок": "с+орок", "сорока": "сорок+а", "пятой": "п+ятой"}
    for stem in ["пять", "шесть", "семь", "восемь", "девять", "десять", "двадцать", "тридцать"]:
        table[stem + "ю"] = stem + "+ю"  # пять+ю
    for stem in ["пять", "шесть", "семь", "восемь"]:
        table[stem + "юдесятью"] = stem + "+юдесятью"
    genitive = ["двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"]
    dative = ["двум", "трём", "четырём", "пяти", "шести", "семи", "восьми", "девяти"]
    instrumental = ["двумя", "тремя", "четырьмя", "пятью", "шестью", "семью", "восемью", "девятью"]
    for heads, tail in ((genitive, "с+от"), (dative, "ст+ам"), (instrumental, "ст+ами")):
        for head in heads:
            table[head + tail.replace("+", "")] = head + tail  # двухс+от, двумст+ам
    for head in genitive:
        table[head + "стах"] = head + "ст+ах"
    for ending in ["ый", "ая", "ое", "ые", "ого", "ой", "ых", "ому", "ым", "ую", "ыми", "ом"]:
        table["тридцат" + ending] = "тридц+ат" + ending
    return table


_ACCENTS = _numeral_accents()


def _accented(phrase: str) -> str:
    return " ".join(_ACCENTS.get(word, word) for word in phrase.split(" "))


def cardinal(
    n: int, case: str = "nom", gender: str = "m", animate: bool = False, plural: bool = False
) -> str:
    """Cardinal numeral with stress marks."""
    return _accented(numerals.cardinal(n, case, gender, animate, plural))


def ordinal(
    n: int, case: str = "nom", gender: str = "m", plural: bool = False, animate: bool = False
) -> str:
    """Ordinal numeral with stress marks."""
    return _accented(numerals.ordinal(n, case, gender, plural, animate))


def decimal(whole: str, fraction_digits: str, case: str = "nom") -> str:
    """Decimal in words: «три целых пять десятых»."""
    return _accented(numerals.decimal(whole, fraction_digits, case))


def fraction(numerator: int, denominator: int, case: str = "nom") -> str:
    """Simple fraction in words: «три четвёртых»."""
    return _accented(numerals.fraction(numerator, denominator, case))


def digits(text: str) -> str:
    """Digit by digit: «007» → «ноль ноль семь» (no stress marks)."""
    return numerals.digits(text)


def number_words(value: str) -> str:
    """Digit group in a version or number: digit by digit if zero-led or over 15 digits."""
    if len(value) > 15 or (len(value) > 1 and value.startswith("0")):
        return digits(value)
    return cardinal(int(value))


# --- case ----------------------------------------------------------------------------------


def governed(
    preposition: str, special: dict[str, tuple[str, ...]] | None = None
) -> tuple[str, ...]:
    """Cases after a preposition (the first is the main one); nominative without one."""
    if special and preposition in special:
        return special[preposition]
    return PREPOSITIONS.get(preposition, ("nom",))


def counting_case(preposition: str, value: Value) -> str:
    """Case of a counted number: «по одному рублю» (dat.), but «по пять рублей» (acc.)."""
    if preposition == "по":
        return "dat" if isinstance(value, int) and ends_in_one(value) else "acc"
    return governed(preposition)[0]


def ends_in_one(n: int) -> bool:
    """21, 101, but not 11: the noun is singular."""
    return n % 10 == 1 and n % 100 != 11


def is_paucal(n: int) -> bool:
    """2–4, 22–24…, but not 12–14: «два рубля»."""
    return n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)


def restress(word: str, stressed: str) -> str:
    """Copy "+" from ``stressed`` into ``word``, keeping case, if it is the same word."""
    if "+" in word or plain(stressed) != word.lower():
        return word
    letters = iter(word)
    return "".join(char if char == "+" else next(letters) for char in stressed)


# --- noun after a number -----------------------------------------------------------------------


def _counted_cell(noun: Noun, count: Value, case: str) -> tuple[bool, str] | None:
    """Cell (plural?, case) after number ``count``; ``None`` — counting form (два час+а)."""
    oblique = case not in ("nom", "acc")
    if isinstance(count, str):  # fractional: «2,5 литра», but «около 1,5 тысяч» in oblique cases
        if count == "1,5" and oblique:
            return True, case
        return noun.gender == "p", "gen"
    if count and count % 1000 == 0:  # «тысяча рублей»
        return True, "gen"
    one = ends_in_one(count)
    if noun.gender == "p":
        return True, case if one or oblique else "gen"
    if oblique:
        return not one, case
    if one:
        return False, case
    if not is_paucal(count):
        return True, "gen"
    if case == "acc" and noun.animate and count < 5:  # «увидел двух человек»
        return True, "gen"
    return None


def counted(lemma: str, count: Value, case: str, stressed: bool = False) -> str:
    """Form of noun ``lemma`` after number ``count`` in case ``case``."""
    noun = NOUNS[lemma]
    cell = _counted_cell(noun, count, case)
    return noun.counting(stressed) if cell is None else noun.form(*cell, stressed)


def matching_case(lemma: str, count: Value, word: str, cases: Sequence[str]) -> str | None:
    """Case in which ``word`` itself follows ``count``; ``cases`` are tried first."""
    for case in (*cases, *CASES):
        if counted(lemma, count, case) == word:
            return case
    return None


def one_and_half(case: str, gender: str) -> str:
    """1,5 and 1 1/2: «полтора часа», «полторы минуты», «от полутора метров»."""
    if case in ("nom", "acc"):
        return "полт+оры" if gender == "f" else "полт+ора"
    return "пол+утора"


def is_masculine_a(word: str) -> bool:
    """Form of a masculine noun in -а/-я (nom., gen., acc.): мужчина, мужчины, мужчину."""
    return bool(word) and any(word[:-1] + ending in MASCULINE_A for ending in ("а", "я"))


def guess_gender(word: str) -> str:
    """Gender of a noun after a fractional number (``word`` is gen. sg.: часа, ложки)."""
    lemma = FORMS.get(word)
    if lemma is not None:
        gender = NOUNS[lemma].gender
        return "m" if gender == "p" else gender
    if word.endswith(("ы", "и")) and not is_masculine_a(word):
        return "f"
    return "m"


def count_words(value: Value, lemma: str | None, case: str, gender: str | None = None) -> str:
    """Number in words agreeing with ``lemma``; ``gender`` — of an unknown word, for 1,5."""
    if isinstance(value, str):
        whole, _, part = value.partition(",")
        if whole == "1" and part == "5":
            own = gender or (NOUNS[lemma].gender if lemma else "m")
            return one_and_half(case, "m" if own == "p" else own)
        return decimal(whole, part, case)
    if not lemma:
        return cardinal(value, case, "m", False)
    noun = NOUNS[lemma]
    if noun.gender == "p":  # «двое суток»
        return cardinal(value, case, "m", noun.animate, True)
    return cardinal(value, case, noun.gender, noun.animate)


def amount(value: Value, lemma: str | None, case: str, scale: str | None = None) -> str:
    """Number with a noun: «пять рублей», «пять тысяч рублей» (``scale`` is «тысяча»)."""
    if scale:
        words = f"{count_words(value, scale, case)} {counted(scale, value, case, True)}"
        if lemma:
            words += " " + NOUNS[lemma].form(True, "gen", True)
        return words
    if lemma is None:
        return count_words(value, None, case)
    return f"{count_words(value, lemma, case)} {counted(lemma, value, case, True)}"


# --- ordinals and cardinals with an ending ----------------------------------------------------


def ordinal_for_noun(n: int, lemma: str, word: str, cases: Sequence[str]) -> tuple[str, str | None]:
    """Ordinal agreeing with the next word: «на 5 этаже» → «на пятом этаж+е».

    Returns the numeral and the stressed noun form (``None`` if not found).
    """
    noun = NOUNS[lemma]
    for plural in (False, True):
        for case in (*cases, *CASES):
            if noun.form(plural, case) != word:
                continue
            many = plural or noun.gender == "p"
            gender = "m" if many else noun.gender
            return ordinal(n, case, gender, many, noun.animate), noun.form(plural, case, True)
    return ordinal(n, cases[0]), None


def _glued(n: int, tail: str) -> str:
    """Numeral as the first part of a compound: «5-летний» → «пятилетний»,
    «2-хкомнатная» → «двухкомнатная» (shared letters at the joint are not repeated)."""
    head = numerals.compound_prefix(n) if 0 < n < 1000 else numerals.cardinal(n, "gen") + " "
    shared = next(k for k in range(len(tail), -1, -1) if head.endswith(tail[:k]))
    return head + tail[shared:]


def _cardinal_suffix_fits(n: int, ending: str, preposition: str, word: str) -> bool:
    """The ending after a hyphen fits a cardinal: «2-х», «к 3-м», «с 5-ю»."""
    if ending == "х":
        return is_paucal(n)
    if ending == "м":
        return preposition in ("к", "ко")
    if ending == "ю":
        return preposition in ("с", "со", "между", "над", "перед") or word.endswith(
            ("ами", "ями", "ьми")
        )
    return True


def suffixed(
    n: int, ending: str, lemma: str | None, word: str, preposition: str
) -> tuple[str, str | None]:
    """Number with an ending after a hyphen («5-й», «2-х», «5-летний») and next word ``word``.

    Returns the number words and the stressed form of the next noun (or ``None``).
    """
    cases = governed(preposition)
    readings = ORDINAL_ENDINGS.get(ending)
    if readings is None and ending not in CARDINAL_ENDINGS:
        return _glued(n, ending), None
    noun = NOUNS[lemma] if lemma else None
    gender = "m" if noun is None or noun.gender == "p" else noun.gender
    animate = noun.animate if noun is not None else False
    if ending in CARDINAL_ENDINGS and _cardinal_suffix_fits(n, ending, preposition, word):
        noun_cases = [c for c in CASES if lemma and counted(lemma, n, c) == word]
        for case in (*noun_cases, *cases, "gen", "dat", "prep", "ins"):
            if case in ("nom", "acc") or not numerals.cardinal(n, case, gender).endswith(ending):
                continue
            form = counted(lemma, n, case, True) if lemma and case in noun_cases else None
            return cardinal(n, case, gender, animate), form
    if not readings:
        return cardinal(n), None
    if noun is not None:
        for case, reading in readings:
            for plural in (False, True):
                own = "pl" if plural else noun.gender
                agrees = reading.rstrip("*") == own or (
                    reading == "m" and own == "n" and case not in ("nom", "acc")
                )
                if not agrees or noun.form(plural, case) != word:
                    continue
                if reading.endswith("*") and not noun.animate:
                    continue
                gender_of = "m" if plural else noun.gender
                return (
                    ordinal(n, case, gender_of, plural, noun.animate),
                    noun.form(plural, case, True),
                )
    usable = [(case, reading) for case, reading in readings if not reading.endswith("*")]
    if ending in ("е", "ое", "ье") and not lemma and n % 10 == 0 and n >= 20:
        usable = [item for item in usable if item[1] == "pl"]  # 90-е, 2000-е
    case, reading = next(
        (item for wanted in cases for item in usable if item[0] == wanted), usable[0]
    )
    many = reading == "pl"
    return ordinal(n, case, "m" if many else reading, many), None


def guess_unknown(word: str, count: Value, cases: Sequence[str]) -> tuple[str | None, str]:
    """Case (or ``None`` — by preposition) and gender for an out-of-dictionary word."""
    if len(word) < 4:
        return None, "m"
    if not isinstance(count, int):
        return None, guess_gender(word)  # 1,5 минуты → полторы
    if ends_in_one(count):
        if "ins" in cases:
            for ending, gender in SINGULAR_INSTRUMENTAL:
                if word.endswith(ending):
                    return "ins", gender
        if not is_masculine_a(word) and not word.endswith("мя"):
            if word.endswith(("а", "я")) and "nom" in cases:
                return None, "f"  # 21 книга
            if word.endswith(("у", "ю")) and ("nom" in cases or "acc" in cases):
                return "acc", "f"  # 21 книгу
        if word in FEMININE_SOFT or (word.endswith("ость") and word != "гость"):
            return None, "f"  # 1 ночь, 21 новость
        return None, "n" if word.endswith("о") else "m"
    for ending, case in OBLIQUE_PLURAL:
        if word.endswith(ending):
            return case, "m"
    if is_paucal(count):
        if word.endswith(("ов", "ев", "ёв")):
            return "gen", "m"
        if word.endswith(("ы", "и")):
            return None, "f"
    return None, "m"
