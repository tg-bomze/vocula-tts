"""Quantities: signs before numbers, fractions, powers, numbers with units, currencies, words."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .context import (
    at_sentence_end,
    letters_before,
    next_word,
    next_word_match,
    preposition_before,
)
from .grammar import (
    Value,
    amount,
    cardinal,
    count_words,
    counted,
    counting_case,
    digits,
    ends_in_one,
    fraction,
    governed,
    guess_gender,
    guess_unknown,
    is_paucal,
    matching_case,
    one_and_half,
    ordinal,
    ordinal_for_noun,
    restress,
    suffixed,
)
from .nouns import FORMS, NOUNS, plain
from .tables import (
    BARE,
    CENTS,
    DOTTED,
    LETTER,
    NUMBER,
    PUNCTUATION_CLASS,
    SCALES,
    STANDALONE,
    UNITS,
    UPPER,
)

# --- signs before numbers ----------------------------------------------------------------------

_CURRENCY_FIRST = re.compile(
    rf"(?P<c>[$€£₽¥₴₸₺₹₼])\s?(?P<n>{NUMBER})(?:\s?(?P<s>тыс\.|млн|млрд|трлн))?"
)
_SIGN_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"±\s?(?=\d)", " плюс-минус "),
        (r"(?:≤|<=)\s?(?=\d)", " не более "),
        (r"(?:≥|>=)\s?(?=\d)", " не менее "),
        (r"(?<![-=<>])<\s?(?=\d)(?!3\s*(?:$|[^\w\s%,]))", " меньше "),  # but not the heart «<3»
        (r"(?<![-=<>])>\s?(?=\d)", " больше "),
        (r"(?<![\w&])#\s?(?=\d)", "номер "),  # #1
        (r"(?:(?<=[\s(\"])|^)[-–](?=\d)", "минус "),  # -5
        (r"(?:(?<=[\s(\"])|^)\+(?=\d)", "плюс "),  # +5
        (rf"(?<=[A-Za-z{LETTER}\d)+])\+(?=\d)", " плюс "),  # UTC+1, 2+2
        (r"[~≈]\s?(?=\d)", "около "),
        (r"(?<=\d)\s?[×xхX*]\s?(?=\d)", " на "),  # 3×4
    )
)


def signs(text: str) -> str:
    """Minus, plus, «около», «на» and a currency before a number (``$5`` → ``5 $``)."""
    for pattern, replacement in _SIGN_RULES:
        text = pattern.sub(replacement, text)
    return _CURRENCY_FIRST.sub(
        lambda m: m["n"] + (f" {m['s']}" if m["s"] else "") + f" {m['c']}", text
    )


# --- fractions and powers ----------------------------------------------------------------------

_MIXED_FRACTION = re.compile(r"(?<![\d/,])(\d+) (\d+)/(\d+)(?![\d/])")
_FRACTION = re.compile(r"(?<![\d/,])(\d+)/(\d+)(?![\d/])")
_POWER = re.compile(r"(?<![\d,])(\d+)\s?\^\s?(\d+)(?!\d)")


_SUPERSCRIPT = re.compile(r"(?<=\d)[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_NAMED_POWERS: dict[str, str] = {"2": " в квадрате", "3": " в кубе"}


# Nouns that never carry a "5/2" number: a proper fraction after them is a share (в группе 3/4
# студентов).
_NOT_NUMBERED_BY_SLASH = frozenset(
    "группа республика степень полугодие квартал тур съезд раунд курс экземпляр оборот удар".split()
)


def _proper(numerator: int, denominator: int) -> bool:
    return 0 < numerator < denominator <= 100


def _mixed_fraction(match: re.Match[str]) -> str:
    """«2 1/2 стакана» → «два с половиной стакана», «3 1/4» → «три и одна четвёртая»."""
    whole, numerator, denominator = (int(match[i]) for i in (1, 2, 3))
    if not _proper(numerator, denominator):
        return match[0]
    case = governed(preposition_before(match.string, match.start()))[0]
    if (numerator, denominator) != (1, 2):
        return f"{cardinal(whole, case)} и {fraction(numerator, denominator, case)}"
    gender = guess_gender(next_word(match.string, match.end()))
    if whole == 1:
        return one_and_half(case, gender)
    return f"{cardinal(whole, case, gender)} с полов+иной"


def _fraction(match: re.Match[str]) -> str:
    """«3/4 стакана» → «три четвёртых»; after a noun («дом 5/2») — «дробь»; «24/7», «50/50»
    — «на»."""
    numerator, denominator = int(match[1]), int(match[2])
    if match[0] == "24/7" or (numerator == denominator and numerator >= 10):
        return f"{match[1]} на {match[2]}"
    word = letters_before(match.string, match.start())
    lemma = FORMS.get(plain(word)) if word else None
    numbered = lemma is not None and lemma not in _NOT_NUMBERED_BY_SLASH
    if _proper(numerator, denominator) and not numbered:
        case = governed(preposition_before(match.string, match.start()))[0]
        return fraction(numerator, denominator, case)
    return f"{match[1]} дробь {match[2]}"


def fractions(text: str) -> str:
    """Simple and mixed fractions."""
    text = _MIXED_FRACTION.sub(_mixed_fraction, text)
    return _FRACTION.sub(_fraction, text)


def _superscript(match: re.Match[str]) -> str:
    power = match[0].translate(_SUPERSCRIPT_DIGITS)
    return _NAMED_POWERS.get(power, f" в степени {power}")


def powers(text: str) -> str:
    """``10^6`` → «10 в степени 6», ``5²`` → «5 в квадрате»."""
    text = _SUPERSCRIPT.sub(_superscript, text)
    return _POWER.sub(r"\1 в степени \2", text)


# --- numbers with units and words ---------------------------------------------------------------


# a joule, but not the initial of a name after a year: «в 2021 Дж. Байден»
_JOULE = rf"(?:(?<!(?:1[89]|20)\d\d\s)Дж|Дж(?!\.\s?[{UPPER}]))"


def _quantity_pattern() -> re.Pattern[str]:
    units = sorted(set(UNITS) - BARE, key=lambda unit: (-len(unit), unit))
    unit = "|".join(_JOULE if unit == "Дж" else re.escape(unit) for unit in units)
    scale = "|".join(SCALES)
    bare = "|".join(sorted(BARE))
    return re.compile(
        rf"(?<![\d,])(?P<n>{NUMBER})(?:\s?[-–—]\s?(?P<n2>{NUMBER}))?(?:-(?P<suf>[а-яё]+))?"
        rf"(?:\s?(?P<scale>{scale})\.?(?![{LETTER}]))?"
        rf"(?:\s?(?P<unit>{unit})(?P<dot>\.)?(?![{LETTER}A-Za-z])"
        rf"|\s(?P<bare>{bare})(?=\s*(?:[{PUNCTUATION_CLASS}]|$)))?"
    )


_QUANTITY = _quantity_pattern()
_FROM_PLACE = re.compile(r"\s+от\b")  # в 5 км от города
_OF_CASES = re.compile(r"\s+случа")  # в 15% случаев
_DIGIT_AHEAD = re.compile(r"\s*\d")


def _value(written: str) -> Value:
    return written if "," in written else int(written)


def _with_noun(text: str, end: int, said: str, noun: str | None) -> tuple[str, int]:
    """Append the next word stressed from ``noun`` (``None`` — leave the word alone)."""
    following = next_word_match(text, end) if noun else None
    if following is None or noun is None:
        return said, end
    return said + text[end : following.start(1)] + restress(following[1], noun), following.end()


def _join(parts: Sequence[str]) -> str:
    return " — ".join(parts)


def _unknown_word_count(
    values: Sequence[Value], word: str, preposition: str, cases: Sequence[str]
) -> str:
    """Number before an out-of-dictionary word: gender and case are guessed from the ending."""
    case, gender = guess_unknown(word, values[-1], cases)
    said = []
    for value in values:
        if case and isinstance(value, int):
            said.append(cardinal(value, case, gender))
        elif gender == "m" or not isinstance(value, int):
            said.append(count_words(value, None, counting_case(preposition, value), gender))
        else:
            said.append(cardinal(value, counting_case(preposition, value), gender))
    return _join(said)


_MEASURES: frozenset[str] = frozenset(lemma for lemma, _ in UNITS.values())


def _counts(lemma: str, number: int, word: str) -> bool:
    """The noun is what is counted or numbered after «в»: в 2000 рублей, в 2014 номере."""
    noun = NOUNS[lemma]
    if word in (noun.form(True, "gen"), noun.form(True, "prep"), noun.form(False, "prep")):
        return True
    measure = lemma in _MEASURES
    if is_paucal(number) and word == noun.form(False, "gen"):
        return measure or word != noun.form(True, "nom")  # в 2003 гривны, but В 2023 группы…
    return (  # в 2021 гривну
        measure
        and ends_in_one(number)
        and word == noun.form(False, "acc")
        and word != noun.form(False, "nom")
    )


def _plain_number(
    text: str, written: str, values: Sequence[Value], preposition: str, end: int
) -> tuple[str, str | None]:
    """Number without a unit: agree it with the next word or read it as is."""
    word = next_word(text, end)
    lemma = FORMS.get(word)
    last = values[-1]
    cases = governed(preposition)
    single = len(values) == 1 and written.isdigit()
    if (
        single
        and preposition in ("в", "во")
        and isinstance(last, int)
        and 1800 <= last <= 2099
        and not _DIGIT_AHEAD.match(text, end)
        and (lemma is None or not _counts(lemma, last, word))
    ):
        return ordinal(last, "prep"), None  # в 1999 (году); В 2014 курс вырос
    if lemma is None:
        if single and (len(written) > 15 or (len(written) > 1 and written[0] == "0")):
            return digits(written), None
        return _unknown_word_count(values, word, preposition, cases), None
    if lemma in ("век", "число") and isinstance(last, int):
        said = [ordinal_for_noun(v, lemma, word, cases) for v in values if isinstance(v, int)]
        return _join([words for words, _ in said]), said[-1][1]
    case = matching_case(lemma, last, word, (counting_case(preposition, last), *cases))
    if case is not None:
        return _join([count_words(v, lemma, case) for v in values]), counted(
            lemma, last, case, True
        )
    if isinstance(last, int) and len(values) == 1:  # на 5 этаже → на пятом этаже
        return ordinal_for_noun(last, lemma, word, cases)
    return _join([count_words(v, lemma, cases[0]) for v in values]), None


def _measured(
    match: re.Match[str], unit: str | None, scale: str | None, values: list[Value], preposition: str
) -> str:
    """Number with a unit and/or scale: «5 км», «1,5 млн руб.», «12,50 ₽»."""
    text, end = match.string, match.end()
    lemma, tail = UNITS[unit] if unit else (None, "")
    case = governed(preposition)[0] if scale else counting_case(preposition, values[-1])
    if preposition in ("в", "во") and (
        (lemma in ("километр", "метр") and _FROM_PLACE.match(text, end))
        or (lemma == "процент" and _OF_CASES.match(text, end))
    ):
        case = "prep"
    dot = "." if match["dot"] and (unit not in DOTTED or at_sentence_end(text, end)) else ""
    tail = f" {tail}" if tail else ""
    change = CENTS.get(lemma) if lemma else None
    if change and not scale and len(values) == 1 and isinstance(values[0], str):
        whole_text, cents_text = values[0].split(",")
        whole, part = int(whole_text), int(cents_text)
        if len(cents_text) == 2:  # 12,50 руб. → двенадцать рублей пятьдесят копеек
            cents = amount(part, change, case)
            if not whole:
                return cents + dot
            return f"{amount(whole, lemma, case)}{tail} {cents}{dot}"
    said = [
        count_words(v, scale or lemma, case)
        + (f" {counted(scale, v, case, True)}" if scale else "")
        for v in values[:-1]
    ]
    said.append(amount(values[-1], lemma, case, scale))
    return _join(said) + tail + dot


def _quantity(match: re.Match[str]) -> tuple[str, int]:
    text, end = match.string, match.end()
    unit = match["unit"] or match["bare"]
    scale = SCALES[match["scale"]] if match["scale"] else None
    values = [_value(match["n"])] + ([_value(match["n2"])] if match["n2"] else [])
    preposition = preposition_before(text, match.start())
    if unit or scale:
        return _measured(match, unit, scale, values, preposition), end
    ending = match["suf"]
    if not ending:
        return _with_noun(text, end, *_plain_number(text, match["n"], values, preposition, end))
    if not all(isinstance(v, int) for v in values):
        return match[0], end
    word = next_word(text, end)
    said = [
        suffixed(v, ending, FORMS.get(word), word, preposition)
        for v in values
        if isinstance(v, int)
    ]
    return _with_noun(text, end, _join([words for words, _ in said]), said[-1][1])


def quantities(text: str) -> str:
    """Numbers with units, currencies, scales, endings and agreeing words.

    A replacement may consume the next word (to put stress in it), so the output is assembled
    by hand rather than with ``re.sub``.
    """
    pieces: list[str] = []
    done = 0
    for match in _QUANTITY.finditer(text):
        said, end = _quantity(match)
        pieces += (text[done : match.start()], said)
        done = end
    pieces.append(text[done:])
    return "".join(pieces)


# --- abbreviations without a number -------------------------------------------------------------

_STANDALONE_RULES: tuple[tuple[re.Pattern[str], bool, str], ...] = tuple(
    (
        re.compile(rf"(?<![\w.]){re.escape(short)}(?![\w])"),
        short.endswith("."),
        NOUNS[lemma].form(True, "gen", True),
    )
    for short, lemma in STANDALONE
)


def standalone(text: str) -> str:
    """«млн жителей» → «миллионов жителей», «руб.» → «рублей»."""
    for pattern, dotted, long in _STANDALONE_RULES:
        text = pattern.sub(
            lambda m, dotted=dotted, long=long: (
                long + ("." if dotted and at_sentence_end(m.string, m.end()) else "")
            ),
            text,
        )
    return text
