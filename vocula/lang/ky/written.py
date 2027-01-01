"""Kyrgyz: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, letter_names, nouns, roman
from . import g2p
from .numbers import cardinal, ordinal

_MONTHS = (
    *("январы", "февралы", "марты", "апрели", "майы", "июну", "июлу", "августу", "сентябры"),
    *("октябры", "ноябры", "декабры"),
)
_CASES = (  # an ending after digits is joined to the numeral: 5ке, 2024-дөн
    *("ге", "ке", "га", "ка", "го", "ко", "гө", "кө", "де", "те", "да", "та", "до", "то", "дө"),
    *("тө", "ден", "тен", "дан", "тан", "дон", "тон", "дөн", "төн", "дин", "тин", "нын", "нин"),
    *("дын", "тын", "дун", "тун", "дүн", "түн", "нун", "нүн", "ни", "ди", "ти", "ны", "ды", "ты"),
    *("ну", "ду", "ту", "нү", "дү", "тү"),
)
_ORDINAL = "|".join(f"н?ч{vowel}" for vowel in "ыиуү")
_LATIN_ROMAN = str.maketrans("ІХ", "IX")


def _fraction(frac: str) -> str:
    """3,5 → үч бүтүн ондон беш; long fractions are read by digits."""
    parts = {1: "ондон", 2: "жүздөн", 3: "миңден"}
    if len(frac) not in parts or not frac.strip("0"):
        return f"бүтүн {' '.join(cardinal(int(digit)) for digit in frac)}"
    return f"бүтүн {parts[len(frac)]} {cardinal(int(frac))}"


def _date(day: int, month: int, year: int) -> str:
    return f"{ordinal(year)} жылдын {ordinal(day)} {_MONTHS[month - 1]}"


def _clock(hour: int, minute: int) -> str:
    if minute >= 10:
        return f"{cardinal(hour)} {cardinal(minute)}"
    return f"{cardinal(hour)} {cardinal(0)} {cardinal(minute)}"


def _hyphenated(match: re.Match[str]) -> str:
    """5-класс → бешинчи класс, 5-чи → бешинчи, 5-ке → бешке."""
    number, tail = int(match["n"]), match["tail"]
    if tail in _CASES:
        return cardinal(number) + tail
    if re.fullmatch(_ORDINAL, tail):
        return ordinal(number)
    return f"{ordinal(number)} {tail}"


def _century(match: re.Match[str]) -> str | None:
    number = roman(match["r"].translate(_LATIN_ROMAN))
    return None if number is None else ordinal(number)


WRITTEN = Written(
    cardinal=cardinal,
    point="бүтүн",
    minus="минус",
    percent="пайыз",
    plus="плюс",
    fraction=_fraction,
    units=nouns(
        {
            "%": "пайыз",
            "°C": "градус",
            "°С": "градус",
            "°": "градус",
            "км/саат": "километр саатына",
            "км/с": "километр секундасына",
            "м/с": "метр секундасына",
            "км²": "чарчы километр",
            "м²": "чарчы метр",
            "м³": "куб метр",
            "км": "километр",
            "м": "метр",
            "см": "сантиметр",
            "мм": "миллиметр",
            "т": "тонна",
            "кг": "килограмм",
            "г": "грамм",
            "мг": "миллиграмм",
            "л": "литр",
            "мл": "миллилитр",
            "га": "гектар",
            "мүн.": "мүнөт",
            "мүн": "мүнөт",
            "кВт": "киловатт",
            "ГБ": "гигабайт",
            "МБ": "мегабайт",
        }
    ),
    scales=nouns(
        {
            "миң": "миң",
            "млн.": "миллион",
            "млн": "миллион",
            "млрд.": "миллиард",
            "млрд": "миллиард",
            "трлн": "триллион",
        }
    ),
    currencies=nouns(
        {
            "сом": "сом",
            "KGS": "сом",
            "$": "доллар",
            "€": "евро",
            "₽": "рубль",
            "₸": "теңге",
        }
    ),
    cents=nouns({"сом": "тыйын", "KGS": "тыйын", "$": "цент", "€": "цент"}),
    date=_date,
    clock=_clock,
    abbreviations={
        "ж.б.": "жана башкалар",
        "ж. б.": "жана башкалар",
        "проф.": "профессор",
        "акад.": "академик",
        "тел.": "телефон",
        "көч.": "көчөсү",
        "обл.": "облусу",
        "КР": "Кыргыз Республикасы",
    },
    symbols={
        "№": "номер",
        "&": "жана",
        "+": "плюс",
        "=": "барабар",
        "×": "көбөйтүү",
        "±": "плюс-минус",
        "≈": "болжол менен",
        "~": "болжол менен",
        ".": "чекит",
        "@": "ат",
        "/": "слеш",
        "-": "дефис",
        "_": "астынкы сызык",
    },
    letters=letter_names(
        "а=а б=бэ в=вэ г=гэ д=дэ е=е ё=ё ж=жэ з=зэ и=и й=ий к=ка л=эл м=эм н=эн ң=ың о=о ө=ө п=пэ "
        "р=эр с=эс т=тэ у=у ү=ү ф=эф х=ха ц=цэ ч=че ш=ша щ=ща ы=ы э=э ю=ю я=я"
    ),
    vowels=g2p.VOWEL_LETTERS,
    rules=(
        (r"(?<![\w.,-])(?P<n>\d{1,4})-(?P<tail>[а-яёңөү]{2,})(?![\w-])", _hyphenated),
        (r"(?<!\w)(?P<r>[IVXІХ]+)(?= кылым)", _century),
    ),
)
