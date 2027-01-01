"""Uzbek (Latin script): dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, letter_names, nouns, roman
from .numbers import cardinal, ordinal

_MONTHS = (
    *("yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust", "sentabr"),
    *("oktabr", "noyabr", "dekabr"),
)
_CASES = ("ga", "ka", "qa", "da", "ta", "dan", "tan", "ni", "ning", "gacha", "dagi", "lik")


def _fraction(frac: str) -> str:
    """3,5 → uch butun oʻndan besh; long fractions are read by digits."""
    parts = {1: "oʻndan", 2: "yuzdan", 3: "mingdan"}
    if len(frac) not in parts or not frac.strip("0"):
        return f"butun {' '.join(cardinal(int(digit)) for digit in frac)}"
    return f"butun {parts[len(frac)]} {cardinal(int(frac))}"


def _date(day: int, month: int, year: int) -> str:
    return f"{ordinal(year)} yil {ordinal(day)} {_MONTHS[month - 1]}"


def _clock(hour: int, minute: int) -> str:
    if minute >= 10:
        return f"{cardinal(hour)} {cardinal(minute)}"
    return f"{cardinal(hour)} {cardinal(0)} {cardinal(minute)}"


def _hyphenated(match: re.Match[str]) -> str:
    """5-sinf → beshinchi sinf, 5-chi → beshinchi, 5-ga → beshga."""
    number, tail = int(match["n"]), match["tail"]
    if tail in _CASES:
        return cardinal(number) + tail
    if tail in ("chi", "nchi", "inchi"):
        return ordinal(number)
    return f"{ordinal(number)} {tail}"


def _century(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    return None if number is None else ordinal(number)


WRITTEN = Written(
    cardinal=cardinal,
    point="butun",
    minus="minus",
    percent="foiz",
    plus="plyus",
    fraction=_fraction,
    units=nouns(
        {
            "%": "foiz",
            "°C": "daraja",
            "°": "daraja",
            "km/soat": "kilometr soatiga",
            "km/h": "kilometr soatiga",
            "m/s": "metr sekundiga",
            "km²": "kvadrat kilometr",
            "m²": "kvadrat metr",
            "m³": "kub metr",
            "km": "kilometr",
            "m": "metr",
            "sm": "santimetr",
            "cm": "santimetr",
            "mm": "millimetr",
            "t": "tonna",
            "kg": "kilogramm",
            "g": "gramm",
            "mg": "milligramm",
            "l": "litr",
            "ml": "millilitr",
            "ga": "gektar",
            "daq.": "daqiqa",
            "daq": "daqiqa",
            "kVt": "kilovatt",
            "GB": "gigabayt",
            "MB": "megabayt",
        }
    ),
    scales=nouns(
        {
            "ming": "ming",
            "mln.": "million",
            "mln": "million",
            "mlrd.": "milliard",
            "mlrd": "milliard",
            "trln": "trillion",
        }
    ),
    currencies=nouns(
        {"soʻm": "soʻm", "UZS": "soʻm", "$": "dollar", "€": "yevro", "₽": "rubl", "£": "funt"}
    ),
    cents=nouns({"$": "sent", "€": "sent"}),
    date=_date,
    clock=_clock,
    abbreviations={
        "va h.k.": "va hokazo",
        "va h. k.": "va hokazo",
        "h.k.": "hokazo",
        "prof.": "professor",
        "akad.": "akademik",
        "tel.": "telefon",
        "koʻch.": "koʻchasi",
        "AQSH": "a qe she",
        "AQSh": "a qe she",
        "BMT": "be em te",
    },
    symbols={
        "№": "raqam",
        "#": "raqam",
        "&": "va",
        "+": "plyus",
        "=": "teng",
        "×": "karra",
        "±": "plyus-minus",
        "≈": "taxminan",
        "~": "taxminan",
        ".": "nuqta",
        "@": "et",
        "/": "slesh",
        "-": "defis",
        "_": "pastki chiziq",
    },
    letters=letter_names(
        "a=a b=be c=se d=de e=e f=ef g=ge h=ha i=i j=je k=ka l=el m=em n=en o=o p=pe q=qe r=er "
        "s=es t=te u=u v=ve w=dabl_ve x=xa y=ye z=ze"
    ),
    vowels="aeiou",
    rules=(
        (r"(?<![\w.,-])(?P<n>\d{1,4})-(?P<tail>[a-zʻ]{2,})(?![\w-])", _hyphenated),
        (r"(?<!\w)(?P<r>[IVX]+)(?= asr)", _century),
    ),
)
