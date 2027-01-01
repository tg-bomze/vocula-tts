"""French: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, below_two, capitalized, letter_names, nouns, roman, words_of
from .numbers import cardinal, ordinal

_MONTHS = (
    *("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre"),
    *("octobre", "novembre", "décembre"),
)


def _of(word: str) -> str:
    """After million and milliard: de dollars, d'euros (written joined, as after cleanup)."""
    return f"d{word}" if word[0] in "aeiouhéè" else f"de {word}"


def _date(day: int, month: int, year: int) -> str:
    said = ordinal(1) if day == 1 else cardinal(day)
    return f"{said} {_MONTHS[month - 1]} {cardinal(year)}"


def _clock(hour: int, minute: int) -> str:
    hours, minutes = (re.sub(r"\bun$", "une", cardinal(part)) for part in (hour, minute))
    said = f"{hours} {'heure' if hour < 2 else 'heures'}"
    return f"{said} {minutes}" if minute else said


def _hours(match: re.Match[str]) -> str:
    return _clock(int(match["h"]), int(match["m"] or 0))


def _suffixed(match: re.Match[str]) -> str:
    """1er, 1re, 2e, 3ème, 2nd, les 1ers."""
    number, suffix = int(match["n"]), match["suffix"]
    if number == 2 and suffix.startswith("n"):
        said = "seconde" if suffix.startswith("nde") else "second"
    else:
        said = ordinal(number, feminine=suffix.startswith(("re", "ère")))
    return said + ("s" if suffix.endswith("s") else "")


def _roman(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    return None if number is None else ordinal(number)


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = (
    *("Il", "Elle", "Ils", "Elles", "On", "Nous", "Vous", "Ce", "Cela", "Ces", "Mais", "Et"),
    *("Puis", "Quand", "Dans", "Le", "La", "Les"),
)

WRITTEN = Written(
    cardinal=cardinal,
    point="virgule",
    minus="moins",
    percent="pour cent",
    plus="plus",
    to="à",
    form=below_two,
    agree={"f": ((r"\bun$", "une"),)},
    of=_of,
    units=nouns(
        {
            "%": "pour cent",
            "‰": "pour mille",
            "°C": "degré Celsius|degrés Celsius",
            "°": "degré|degrés",
            "km/h": "kilomètre heure|kilomètres heure",
            "m/s": "mètre par seconde|mètres par seconde",
            "km²": "kilomètre carré|kilomètres carrés",
            "m²": "mètre carré|mètres carrés",
            "m³": "mètre cube|mètres cubes",
            "km": "kilomètre|kilomètres",
            "m": "mètre|mètres",
            "cm": "centimètre|centimètres",
            "mm": "millimètre|millimètres",
            "t": "f:tonne|tonnes",
            "kg": "kilo|kilos",
            "g": "gramme|grammes",
            "mg": "milligramme|milligrammes",
            "l": "litre|litres",
            "L": "litre|litres",
            "ml": "millilitre|millilitres",
            "ha": "hectare|hectares",
            "min": "f:minute|minutes",
            "sec": "f:seconde|secondes",
            "kW": "kilowatt|kilowatts",
            "kWh": "kilowattheure|kilowattheures",
            "Go": "gigaoctet|gigaoctets",
            "Mo": "mégaoctet|mégaoctets",
        }
    )
    | words_of("f", "heure heures minute minutes seconde secondes semaine semaines année années")
    | words_of("f", "fois personne personnes page pages tonne tonnes livre livres"),
    scales=nouns(
        {
            "M": "million|millions",
            "Md": "milliard|milliards",
            "Mds": "milliard|milliards",
            "million": "million",
            "millions": "millions",
            "milliard": "milliard",
            "milliards": "milliards",
        }
    ),
    currencies=nouns(
        {
            "€": "euro|euros",
            "EUR": "euro|euros",
            "$": "dollar|dollars",
            "£": "f:livre|livres",
            "CHF": "franc|francs",
        }
    ),
    cents=nouns(
        {"€": "centime|centimes", "EUR": "centime|centimes", "$": "cent|cents"},
    ),
    say_cents=False,
    date=_date,
    clock=_clock,
    clock_words=("heures", "heure", "h"),
    abbreviations=capitalized(
        {
            "MM.": "Messieurs",
            "Mme": "Madame",
            "Mmes": "Mesdames",
            "Mlle": "Mademoiselle",
            "Dr": "Docteur",
            "Pr": "Professeur",
            "St": "Saint",
            "Ste": "Sainte",
            "etc.": "et cétéra",
            "p. ex.": "par exemple",
            "p.ex.": "par exemple",
            "c.-à-d.": "cest-à-dire",
            "env.": "environ",
            "av.": "avenue",
            "bd": "boulevard",
            "tél.": "téléphone",
            "av. J.-C.": "avant Jésus-Christ",
            "apr. J.-C.": "après Jésus-Christ",
            "SVP": "sil vous plaît",
        }
    ),
    numbered={"n°": "numéro", "N°": "numéro", "no": "numéro", "p.": "page", "art.": "article"},
    symbols={
        "№": "numéro",
        "#": "numéro",
        "&": "et",
        "+": "plus",
        "=": "égale",
        "×": "fois",
        "÷": "divisé par",
        "±": "plus ou moins",
        "≈": "environ",
        "~": "environ",
        "§": "paragraphe",
        ".": "point",
        "@": "arobase",
        "/": "slash",
        "-": "tiret",
        "_": "tiret bas",
    },
    letters=letter_names(
        "a=a b=bé c=cé d=dé e=eu f=effe g=gé h=hache i=i j=ji k=ka l=elle m=emme n=enne o=o p=pé "
        "q=ku r=erre s=esse t=té u=u v=vé w=double_vé x=iks y=i_grec z=zède"
    ),
    spelled=("USA", "UE", "PIB", "ADN", "IA", "RER", "PME", "PDG"),
    single_letters=True,
    openers=OPENERS,
    rules=(
        (
            r"(?<![\w.,])(?P<n>\d{1,4})(?P<suffix>ers?|res?|ères?|èmes?|es?|nde?s?)(?!\w)",
            _suffixed,
        ),
        (r"(?<!\w)(?P<r>[IVX]+)(?:e|er|ème)(?!\w)", _roman),
        (
            r"(?<![\w.,:])(?P<h>[01]?\d|2[0-4]) ?h(?: ?(?P<m>[0-5]\d))?(?!\w)",
            _hours,
        ),
        # M. Dupont, M. le maire, en 2024 M. Dupont; not "taille M." and "5 M."
        (
            r"(?<![\w.])(?<![Tt]aille )(?:(?<!\d )|(?<=\b[12]\d\d\d ))M\.(?=\s+[^\W\d_])",
            lambda match: "Monsieur",
        ),
    ),
)
