"""English: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, letter_names, nouns
from .numbers import cardinal, ordinal, year

_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July", "August", "September"),
    *("October", "November", "December"),
)
_MONTH = "|".join(_MONTHS)
_SHORT_MONTHS = {month[:3] + ".": month for month in _MONTHS if month != "May"}
_SHORT_MONTHS["Sept."] = "September"
_ANY_MONTH = "|".join((*_MONTHS, *map(re.escape, _SHORT_MONTHS)))
# Also a name and a surname: a month only next to a number or inside a sentence.
_MONTHS_OR_NAMES = {short: _SHORT_MONTHS[short] for short in ("Jan.", "Mar.")}
# Words after which a four-digit number is a year.
_BEFORE_YEAR = (
    rf"in|since|until|till|circa|during|year|years|class of|spring|summer|fall|autumn|winter"
    rf"|early|late|mid|{_MONTH}"
)


def _date(day: int, month: int, number: int) -> str:
    return f"{_MONTHS[month - 1]} {ordinal(day)}, {year(number)}"


def _clock(hour: int, minute: int) -> str:
    if not minute:
        return cardinal(hour) if 0 < hour <= 12 else f"{cardinal(hour)} hundred"
    minutes = cardinal(minute) if minute >= 10 else f"oh {cardinal(minute)}"
    return f"{cardinal(hour)} {minutes}"


def _decade(match: re.Match[str]) -> str:
    """1980s → nineteen eighties, 90s → nineties, 1900s → nineteen hundreds."""
    words = year(int(match["n"]))
    return f"{words[:-1]}ies" if words.endswith("y") else f"{words}s"


def _day(match: re.Match[str]) -> str | None:
    day = int(match["d"])
    if not 1 <= day <= 31:
        return None
    month = _SHORT_MONTHS.get(match["month"], match["month"])
    said = f"{month} {ordinal(day)}"
    return f"{said}, {year(int(match['y']))}" if match["y"] else said


def _ordinal(match: re.Match[str]) -> str | None:
    number = int(match["n"].replace(",", ""))
    return ordinal(number) if number < 10**15 else None


# Contractions that lose the apostrophe in cleanup and turn into other words: we're → were,
# he'll → hell, I'd → id.
_CONTRACTION = re.compile(
    r"\b(?P<who>I|we|he|she|they|you|it|who|that|there)['’]"
    r"(?P<verb>ll|re|d)\b(?=(?P<next> [a-z]+)?)",
    re.IGNORECASE,
)
_AFTER_HAD = re.compile(r" (?:better|been|already|gone|done|seen|had|[a-z]+[a-df-z]ed)$")


def contractions(text: str) -> str:
    """we're → we are, I'll → I will, I'd → I would (I'd been → I had been)."""

    def expand(match: re.Match[str]) -> str:
        following = match["next"] or ""
        had = _AFTER_HAD.search(following.lower())
        verb = {"ll": "will", "re": "are"}.get(match["verb"].lower(), "had" if had else "would")
        return f"{match['who']} {verb}"

    return _CONTRACTION.sub(expand, text)


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = (
    *("The", "It", "I", "He", "She", "They", "We", "You", "This", "That", "These", "Those"),
    *("There", "Then", "But", "And", "If", "In", "On", "At", "When", "What", "Why", "How"),
    *("Now", "My", "So"),
)

WRITTEN = Written(
    cardinal=cardinal,
    point="point",
    minus="minus",
    percent="percent",
    plus="plus",
    to="to",
    group=",",
    decimal=".",
    fraction_by_digit=True,
    units=nouns(
        {
            "%": "percent",
            "°C": "degree Celsius|degrees Celsius",
            "°F": "degree Fahrenheit|degrees Fahrenheit",
            "°": "degree|degrees",
            "mph": "mile per hour|miles per hour",
            "km/h": "kilometer per hour|kilometers per hour",
            "m/s": "meter per second|meters per second",
            "km²": "square kilometer|square kilometers",
            "m²": "square meter|square meters",
            "m³": "cubic meter|cubic meters",
            "km": "kilometer|kilometers",
            "m": "meter|meters",
            "cm": "centimeter|centimeters",
            "mm": "millimeter|millimeters",
            "mi": "mile|miles",
            "ft": "foot|feet",
            "ft.": "foot|feet",
            "lb": "pound|pounds",
            "lbs": "pound|pounds",
            "lbs.": "pound|pounds",
            "oz": "ounce|ounces",
            "oz.": "ounce|ounces",
            "kg": "kilogram|kilograms",
            "g": "gram|grams",
            "mg": "milligram|milligrams",
            "l": "liter|liters",
            "L": "liter|liters",
            "ml": "milliliter|milliliters",
            "mL": "milliliter|milliliters",
            "hr": "hour|hours",
            "hrs": "hour|hours",
            "min": "minute|minutes",
            "mins": "minute|minutes",
            "sec": "second|seconds",
            "secs": "second|seconds",
            "ms": "millisecond|milliseconds",
            "Hz": "hertz",
            "kHz": "kilohertz",
            "MHz": "megahertz",
            "GHz": "gigahertz",
            "KB": "kilobyte|kilobytes",
            "MB": "megabyte|megabytes",
            "GB": "gigabyte|gigabytes",
            "TB": "terabyte|terabytes",
            "Mbps": "megabit per second|megabits per second",
            "kW": "kilowatt|kilowatts",
            "kWh": "kilowatt hour|kilowatt hours",
            "MW": "megawatt|megawatts",
        }
    ),
    scales=nouns(
        {
            "thousand": "thousand",
            "million": "million",
            "billion": "billion",
            "trillion": "trillion",
            "mn": "million",
            "bn": "billion",
            "tn": "trillion",
            "M": "million",
        }
    ),
    currencies=nouns(
        {
            "$": "dollar|dollars",
            "US$": "dollar|dollars",
            "USD": "dollar|dollars",
            "€": "euro|euros",
            "EUR": "euro|euros",
            "£": "pound|pounds",
            "GBP": "pound|pounds",
            "¥": "yen",
            "₹": "rupee|rupees",
            "₽": "ruble|rubles",
        }
    ),
    cents=nouns(
        {
            "$": "cent|cents",
            "US$": "cent|cents",
            "USD": "cent|cents",
            "€": "cent|cents",
            "EUR": "cent|cents",
            "£": "penny|pence",
            "GBP": "penny|pence",
        }
    ),
    and_cents=" and ",
    date=_date,
    month_first=True,
    clock=_clock,
    abbreviations={
        "Mr.": "Mr",
        "Mrs.": "Mrs",
        "Ms.": "Miz",
        "Dr.": "Doctor",
        "Prof.": "Professor",
        "St.": "Saint",
        "Jr.": "Junior",
        "Sr.": "Senior",
        "Gen.": "General",
        "Col.": "Colonel",
        "Lt.": "Lieutenant",
        "Capt.": "Captain",
        "Sgt.": "Sergeant",
        "Rev.": "Reverend",
        "Ave.": "Avenue",
        "Blvd.": "Boulevard",
        "Dept.": "Department",
        "dept.": "department",
        "Inc.": "Incorporated",
        "Ltd.": "Limited",
        "Corp.": "Corporation",
        "Co.": "Company",
        "vs.": "versus",
        "vs": "versus",
        "etc.": "et cetera",
        "e.g.": "for example",
        "i.e.": "that is",
        "approx.": "approximately",
        "w/o": "without",
        "iPhone": "eye phone",
        "iPad": "eye pad",
        "iOS": "eye oh ess",
        **{key: said for key, said in _SHORT_MONTHS.items() if key not in _MONTHS_OR_NAMES},
    },
    numbered={
        "No.": "number",
        "Nos.": "numbers",
        "Vol.": "volume",
        "vol.": "volume",
        "Fig.": "figure",
        "fig.": "figure",
        "Ch.": "chapter",
        "ch.": "chapter",
        "p.": "page",
        "pp.": "pages",
        **_MONTHS_OR_NAMES,
    },
    symbols={
        "№": "number",
        "#": "number",
        "&": "and",
        "+": "plus",
        "=": "equals",
        "×": "times",
        "÷": "divided by",
        "±": "plus or minus",
        "≈": "about",
        "~": "about",
        "≤": "at most",
        "≥": "at least",
        "<": "less than",
        ">": "more than",
        "§": "section",
        ".": "dot",
        "@": "at",
        "/": "slash",
        "-": "dash",
        "_": "underscore",
    },
    letters=letter_names(
        "a=ay b=bee c=see d=dee e=ee f=eff g=jee h=aitch i=eye j=jay k=kay l=ell m=em n=en o=oh "
        "p=pee q=cue r=are s=ess t=tee u=you v=vee w=double_you x=ex y=why z=zee"
    ),
    spelled=(
        *("USA", "UK", "EU", "UN", "UAE", "AI", "UI", "UX", "API", "USB", "URL", "CEO", "CIA"),
        *("FBI", "GPU", "CPU", "SUV", "ATM", "IP", "ID", "IQ", "EV", "IPO", "UFO"),
    ),
    single_letters=True,
    openers=OPENERS,
    rules=(
        (r"(?<![\w.,])(?P<n>\d{1,3}(?:,\d{3})+|\d+)(?:st|nd|rd|th)(?!\w)", _ordinal),
        (r"(?<![\w.,$€£])(?P<n>[12]\d{2}0)s(?!\w)", _decade),
        (r"(?:(?<=\bthe )|(?<=\bearly )|(?<=\blate )|(?<=\bmid-))(?P<n>[2-9]0)s(?!\w)", _decade),
        (
            rf"\b(?P<month>{_ANY_MONTH}) (?P<d>\d{{1,2}})(?![\d:%]|[.,]\d)"
            r"(?:,? (?P<y>[12]\d{3})(?!\d))?",
            _day,
        ),
        (
            rf"(?<![\w.,])(?P<d>\d{{1,2}}) (?P<month>{_ANY_MONTH})(?!\w)"
            r"(?:,? (?P<y>[12]\d{3})(?!\d))?",
            _day,
        ),
        (
            rf"\b(?P<at>(?i:{_BEFORE_YEAR}))(?P<gap> |, |-)(?P<n>1[1-9]\d\d|20\d\d)"
            r"(?![\w%]|[-–.,:/]\d)",
            lambda m: f"{m['at']}{m['gap']}{year(int(m['n']))}",
        ),
        (r"(?<=\()(?P<n>1[1-9]\d\d|20\d\d)(?=\))", lambda m: year(int(m["n"]))),
        (
            r"(?<![\w.,-])(?P<a>1[1-9]\d\d|20\d\d)[-–](?P<b>1[1-9]\d\d|20\d\d)(?![\w-]|[.,]\d)",
            lambda m: f"{year(int(m['a']))} to {year(int(m['b']))}",
        ),
        (
            r"\b(?:(?<=\b[Ii]n )|(?<=\b[Ss]ince )|(?<=\b[Ee]arly )|(?<=\b[Ll]ate ))(?:Jan|Mar)\."
            r"|\b(?:Jan|Mar)\.(?=,|\s+[a-z]|\s?[-–—])",
            lambda m: _MONTHS_OR_NAMES[m[0]],
        ),
        (r"(?<=\d)\s?(?:am|AM|a\.m\.|A\.M\.)(?!\w)", lambda m: " ay em"),
        (r"(?<=\d)\s?(?:pm|PM|p\.m\.|P\.M\.)(?!\w)", lambda m: " pee em"),
        (r"(?P<name>\b[A-Z]\w+ )St\.(?! [A-Z])", lambda m: f"{m['name']}Street"),
        (r"\b24/7\b", lambda m: "twenty-four seven"),
    ),
)
