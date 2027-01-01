"""Polish: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, capitalized, letter_names, nouns, roman, words_of
from . import g2p
from .numbers import cardinal, ordinal

_MONTHS = (
    *("stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia"),
    *("września", "października", "listopada", "grudnia"),
)


def _form(number: int, fraction: bool) -> int:
    """Forms ``one|few|many|fraction``: 1 — one, 22 — few, 21 and 5 — many."""
    if fraction:
        return 3
    if number == 1:
        return 0
    return 1 if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14 else 2


def _date(day: int, month: int, year: int) -> str:
    return f"{ordinal(day, 'ego')} {_MONTHS[month - 1]} {ordinal(year, 'ego')} roku"


def _clock(hour: int, minute: int, ending: str = "a") -> str:
    hours = ordinal(hour, ending) if hour else ("zerowej" if ending == "ej" else "zerowa")
    if not minute:
        return hours
    minutes = cardinal(minute) if minute >= 10 else f"{cardinal(0)} {cardinal(minute)}"
    return f"{hours} {minutes}"


def _year(match: re.Match[str]) -> str:
    """w 2024 roku → ... czwartym roku, z 2024 r. → ... czwartego roku."""
    at = match["at"] or ""
    ending = "ym" if at.lower().strip() in ("w", "po") else "ego"
    return f"{at}{ordinal(int(match['n']), ending)} roku"


def _century(match: re.Match[str]) -> str | None:
    number, at, noun = roman(match["r"]), match["at"] or "", match["noun"]
    if number is None:
        return None
    if noun == "wiek":
        return f"{at}{ordinal(number)} wiek"
    ending = "ym" if at.lower().strip() in ("w", "po") else "ego"
    return f"{at}{ordinal(number, ending)} wieku"


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = ("On", "Ona", "Oni", "Ale", "Potem", "Kiedy", "Gdy", "Nie", "To", "W", "Na")

WRITTEN = Written(
    cardinal=cardinal,
    point="przecinek",
    minus="minus",
    percent="procent",
    plus="plus",
    form=_form,
    agree={
        "f": ((r"^jeden$", "jedna"), (r"\bdwa$", "dwie")),
        "n": ((r"^jeden$", "jedno"),),
    },
    units=nouns(
        {
            "%": "procent",
            "‰": "promil|promile|promili|promila",
            "°C": "stopień Celsjusza|stopnie Celsjusza|stopni Celsjusza|stopnia Celsjusza",
            "°": "stopień|stopnie|stopni|stopnia",
            "km/h": "kilometr na godzinę|kilometry na godzinę|kilometrów na godzinę"
            "|kilometra na godzinę",
            "m/s": "metr na sekundę|metry na sekundę|metrów na sekundę|metra na sekundę",
            "km²": "kilometr kwadratowy|kilometry kwadratowe|kilometrów kwadratowych"
            "|kilometra kwadratowego",
            "m²": "metr kwadratowy|metry kwadratowe|metrów kwadratowych|metra kwadratowego",
            "m³": "metr sześcienny|metry sześcienne|metrów sześciennych|metra sześciennego",
            "km": "kilometr|kilometry|kilometrów|kilometra",
            "m": "metr|metry|metrów|metra",
            "cm": "centymetr|centymetry|centymetrów|centymetra",
            "mm": "milimetr|milimetry|milimetrów|milimetra",
            "t": "f:tona|tony|ton|tony",
            "kg": "kilogram|kilogramy|kilogramów|kilograma",
            "dag": "dekagram|dekagramy|dekagramów|dekagrama",
            "g": "gram|gramy|gramów|grama",
            "mg": "miligram|miligramy|miligramów|miligrama",
            "l": "litr|litry|litrów|litra",
            "ml": "mililitr|mililitry|mililitrów|mililitra",
            "ha": "hektar|hektary|hektarów|hektara",
            "godz.": "f:godzina|godziny|godzin|godziny",
            "godz": "f:godzina|godziny|godzin|godziny",
            "min.": "f:minuta|minuty|minut|minuty",
            "min": "f:minuta|minuty|minut|minuty",
            "sek.": "f:sekunda|sekundy|sekund|sekundy",
            "kW": "kilowat|kilowaty|kilowatów|kilowata",
            "GB": "gigabajt|gigabajty|gigabajtów|gigabajta",
            "MB": "megabajt|megabajty|megabajtów|megabajta",
            "szt.": "f:sztuka|sztuki|sztuk|sztuki",
            "os.": "f:osoba|osoby|osób|osoby",
        }
    )
    | words_of("f", "godzina godziny minuta minuty sekunda sekundy osoba osoby strona strony")
    | words_of("f", "tona tony sztuka sztuki"),
    scales=nouns(
        {
            "tys.": "tysiąc|tysiące|tysięcy|tysiąca",
            "tys": "tysiąc|tysiące|tysięcy|tysiąca",
            "mln": "milion|miliony|milionów|miliona",
            "mld": "miliard|miliardy|miliardów|miliarda",
            "bln": "bilion|biliony|bilionów|biliona",
        }
    ),
    currencies=nouns(
        {
            "zł": "złoty|złote|złotych|złotego",
            "PLN": "złoty|złote|złotych|złotego",
            "gr": "grosz|grosze|groszy|grosza",
            "$": "dolar|dolary|dolarów|dolara",
            "€": "n:euro",
            "£": "funt|funty|funtów|funta",
        }
    ),
    cents=nouns(
        {
            "zł": "grosz|grosze|groszy",
            "PLN": "grosz|grosze|groszy",
            "$": "cent|centy|centów",
            "€": "cent|centy|centów",
        }
    ),
    date=_date,
    clock=_clock,
    abbreviations=capitalized(
        {
            "np.": "na przykład",
            "tzw.": "tak zwany",
            "tzn.": "to znaczy",
            "tj.": "to jest",
            "itd.": "i tak dalej",
            "itp.": "i tym podobne",
            "m.in.": "między innymi",
            "m. in.": "między innymi",
            "dr": "doktor",
            "mgr": "magister",
            "inż.": "inżynier",
            "prof.": "profesor",
            "ul.": "ulica",
            "al.": "aleja",
            "pl.": "plac",
            "os.": "osiedle",
            "św.": "święty",
            "wg": "według",
            "tel.": "telefon",
            "p.n.e.": "przed naszą erą",
            "n.e.": "naszej ery",
        }
    ),
    numbered=capitalized(
        {"nr": "numer", "ok.": "około", "godz.": "godzina", "str.": "strona", "s.": "strona"}
    ),
    symbols={
        "№": "numer",
        "#": "numer",
        "&": "i",
        "+": "plus",
        "=": "równa się",
        "×": "razy",
        "±": "plus minus",
        "≈": "około",
        "~": "około",
        "§": "paragraf",
        ".": "kropka",
        "@": "małpa",
        "/": "ukośnik",
        "-": "myślnik",
        "_": "podkreślnik",
    },
    letters=letter_names(
        "a=a b=be c=ce d=de e=e f=ef g=gie h=ha i=i j=jot k=ka l=el ł=eł m=em n=en o=o p=pe q=ku "
        "r=er s=es ś=eś t=te u=u v=fau w=wu x=iks y=igrek z=zet ż=żet"
    ),
    vowels=g2p.VOWEL_LETTERS,
    spelled=("USA", "UE", "AGD", "UW", "AI", "IT"),
    openers=OPENERS,
    rules=(
        (
            r"(?<![\d.,-])(?P<at>\b(?:[WwZz]|[Dd]o|[Oo]d|[Pp]o) )?(?P<n>[12]\d{3}) (?:roku|r\.)"
            r"(?!\w)",
            _year,
        ),
        (
            r"(?<!\w)(?P<at>\b(?:[WwZz]|[Dd]o|[Oo]d|[Pp]o) )?(?P<r>[IVX]+) (?P<noun>wieku|wiek|w\.)"
            r"(?!\w)",
            _century,
        ),
        (
            rf"(?<![\d.,])(?P<n>[0-3]?\d)(?= (?:{'|'.join(_MONTHS)})(?!\w))",
            lambda match: ordinal(int(match["n"]), "ego") if int(match["n"]) else None,
        ),
        (
            r"(?<!\w)(?P<at>[Oo]|[Dd]o|[Oo]d|[Pp]o) (?:godz\. |godzinie |godziny )?"
            r"(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?![\d:])",
            lambda match: f"{match['at']} {_clock(int(match['h']), int(match['m']), 'ej')}",
        ),
        (r"(?<=\d )os\.(?= [A-ZĆŁŚŹŻ])", lambda match: "osiedle"),  # Kwiatowa 5 os. Młodych
    ),
)
