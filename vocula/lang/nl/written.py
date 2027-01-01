"""Dutch: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

from ..common.written import Written, capitalized, letter_names, nouns
from .numbers import cardinal, ordinal, year

_MONTHS = (
    *("januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus", "september"),
    *("oktober", "november", "december"),
)


def _date(day: int, month: int, number: int) -> str:
    return f"{cardinal(day)} {_MONTHS[month - 1]} {year(number)}"


def _clock(hour: int, minute: int) -> str:
    hours = f"{cardinal(hour)} uur"
    return f"{hours} {cardinal(minute)}" if minute else hours


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = (
    *("Het", "Hij", "Zij", "Wij", "Dit", "Dat", "Maar", "Toen", "Als", "Wat", "Nu", "De"),
    *("Een", "In"),
)

WRITTEN = Written(
    cardinal=cardinal,
    point="komma",
    minus="min",
    percent="procent",
    plus="plus",
    to="tot",
    units=nouns(
        {
            "%": "procent",
            "‰": "promille",
            "°C": "graad Celsius|graden Celsius",
            "°": "graad|graden",
            "km/u": "kilometer per uur",
            "km/h": "kilometer per uur",
            "m/s": "meter per seconde",
            "km²": "vierkante kilometer",
            "m²": "vierkante meter",
            "m³": "kubieke meter",
            "km": "kilometer",
            "m": "meter",
            "cm": "centimeter",
            "mm": "millimeter",
            "t": "ton",
            "kg": "kilo",
            "g": "gram",
            "mg": "milligram",
            "l": "liter",
            "ml": "milliliter",
            "ha": "hectare",
            "min.": "minuut|minuten",
            "min": "minuut|minuten",
            "sec.": "seconde|seconden",
            "sec": "seconde|seconden",
            "kW": "kilowatt",
            "kWh": "kilowattuur",
            "GB": "gigabyte",
            "MB": "megabyte",
        }
    ),
    scales=nouns(
        {
            "mln.": "miljoen",
            "mln": "miljoen",
            "mld.": "miljard",
            "mld": "miljard",
            "miljoen": "miljoen",
            "miljard": "miljard",
        }
    ),
    currencies=nouns({"€": "euro", "EUR": "euro", "$": "dollar", "£": "pond"}),
    cents=nouns({"€": "cent", "EUR": "cent", "$": "cent", "£": "pence"}),
    say_cents=False,
    date=_date,
    clock=_clock,
    clock_words=("uur", "u."),
    abbreviations=capitalized(
        {
            "dhr.": "de heer",
            "mevr.": "mevrouw",
            "mw.": "mevrouw",
            "dr.": "dokter",
            "prof.": "professor",
            "ir.": "ingenieur",
            "bijv.": "bijvoorbeeld",
            "bv.": "bijvoorbeeld",
            "ca.": "circa",
            "d.w.z.": "dat wil zeggen",
            "m.b.t.": "met betrekking tot",
            "i.p.v.": "in plaats van",
            "o.a.": "onder andere",
            "t.o.v.": "ten opzichte van",
            "m.a.w.": "met andere woorden",
            "enz.": "enzovoort",
            "etc.": "et cetera",
            "incl.": "inclusief",
            "excl.": "exclusief",
            "tel.": "telefoon",
            "a.u.b.": "alstublieft",
            "v.Chr.": "voor Christus",
            "n.Chr.": "na Christus",
        }
    )
    | {"max.": "maximaal"},
    numbered=capitalized(
        {"nr.": "nummer", "blz.": "bladzijde", "p.": "pagina", "art.": "artikel", "nr": "nummer"}
    )
    | {"Max.": "maximaal"},
    symbols={
        "№": "nummer",
        "#": "nummer",
        "&": "en",
        "+": "plus",
        "=": "is gelijk aan",
        "×": "keer",
        "÷": "gedeeld door",
        "±": "plus minus",
        "≈": "ongeveer",
        "~": "ongeveer",
        "§": "paragraaf",
        ".": "punt",
        "@": "apenstaartje",
        "/": "schuine streep",
        "-": "streepje",
        "_": "laag streepje",
    },
    letters=letter_names(
        "a=aa b=bee c=see d=dee e=ee f=ef g=gee h=haa i=ie j=jee k=kaa l=el m=em n=en o=oo p=pee "
        "q=kuu r=er s=es t=tee u=uu v=vee w=wee x=iks y=ei z=zet"
    ),
    spelled=("USA", "EU", "VVD", "AI", "IT", "BV", "BTW", "GGD", "UMC", "VU"),
    single_letters=True,
    openers=OPENERS,
    rules=(
        (
            r"(?<![\w.,])(?P<n>\d{1,4})(?:ste|de|e)(?!\w)",
            lambda match: ordinal(int(match["n"])),
        ),
        (
            rf"\b(?P<at>(?:in|sinds|uit|van|tot|anno|het jaar|{'|'.join(_MONTHS)}) )"
            r"(?P<n>1[1-9]\d\d)(?![\w%]|[.,:/-]\d| ?[%€$])",
            lambda match: f"{match['at']}{year(int(match['n']))}",
        ),
        # elsewhere it is a name: Dit is Max.
        (r"(?<![\w.])Max\.(?=\s+[a-z])|^\s*Max\.(?=\s+\w)", lambda match: "maximaal"),
    ),
)
