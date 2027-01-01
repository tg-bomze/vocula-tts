"""German: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, capitalized, letter_names, nouns, words_of
from .numbers import cardinal, ordinal, year

MONTHS = (
    *("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September"),
    *("Oktober", "November", "Dezember"),
)
# Capitalized nouns that continue the sentence after an ordinal: im 2. Stock, der 3. Mai.
AFTER_ORDINAL = (
    *MONTHS,
    *("Jänner", "Stock", "Etage", "Klasse", "Platz", "Jahrhundert", "Weltkrieg", "Liga", "Runde"),
    *("Bundesliga", "Mal", "Tag", "Woche", "Monat", "Jahr", "Auflage", "Kapitel", "Geburtstag"),
    *("Teil", "Akt", "Semester", "Quartal", "Preis", "Person", "Generation", "Minute", "Advent"),
)
_NOUNS = "|".join(AFTER_ORDINAL)
_MONTH = "|".join((*MONTHS, "Jänner"))
_WEAK = (
    "am",
    "im",
    "vom",
    "zum",
    "zur",
    "dem",
    "den",
    "des",
    "beim",
    "bis",
    "seit",
    "ab",
    "einen",
    "einem",
    "einer",
    "eines",
)
_NOMINATIVE = ("der", "die", "das", "Der", "Die", "Das")
_FEMININE = ("Etage", "Klasse", "Liga", "Runde", "Bundesliga", "Woche", "Auflage", "Person")
_FEMININE += ("Generation", "Minute")
_NEUTER = ("Jahrhundert", "Mal", "Jahr", "Kapitel", "Semester", "Quartal")


def _ending(before: str, noun: str) -> str:
    """Ending of an ordinal by the word before it: am dritten, der dritte, dritter Mai."""
    word = before.strip()
    if word.lower() in _WEAK or (word == "der" and noun in _FEMININE):
        return "en"
    if word in _NOMINATIVE or noun in _FEMININE:
        return "e"
    return "es" if noun in _NEUTER else "er"


def _ordinal(match: re.Match[str]) -> str:
    before = match["before"] or ""
    return f"{before}{ordinal(int(match['n']), _ending(before, match['noun']))} {match['noun']}"


def _numeric_date(match: re.Match[str]) -> str | None:
    """am 03.05.2024 → am dritten Mai zweitausendvierundzwanzig, 3.5. → dritter Mai."""
    day, month = int(match["d"]), int(match["m"])
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    before = match["before"] or ""
    dated = before.strip().lower() in _WEAK or before.strip() in _NOMINATIVE
    if not match["y"] and not dated:  # Version 1.2.
        return None
    said = f"{before}{ordinal(day, _ending(before, 'Mai'))} {MONTHS[month - 1]}"
    return f"{said} {year(int(match['y']))}" if match["y"] else said


def _date(day: int, month: int, number: int) -> str:
    return f"{ordinal(day, 'er')} {MONTHS[month - 1]} {year(number)}"


def _clock(hour: int, minute: int) -> str:
    hours = f"{'ein' if hour == 1 else cardinal(hour)} Uhr"
    return f"{hours} {cardinal(minute)}" if minute else hours


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = (
    *("Es", "Er", "Sie", "Wir", "Ihr", "Ich", "Das", "Der", "Die", "Den", "Ein", "Eine"),
    *("Dies", "Diese", "Dann", "Aber", "Und", "Wenn", "In", "Im", "Am", "Was", "Wie"),
    *("Warum", "Jetzt", "Damit", "Doch", "Danach", "Auch", "So", "Nach", "Seit", "Mit"),
    *("Bei", "Man", "Nun", "Hier", "Dort", "Heute"),
)

WRITTEN = Written(
    cardinal=cardinal,
    point="Komma",
    minus="minus",
    percent="Prozent",
    plus="plus",
    to="bis",
    fraction_by_digit=True,
    agree={"m": ((r"eins$", "ein"),), "f": ((r"eins$", "eine"),)},
    units=nouns(
        {
            "%": "m:Prozent",
            "‰": "m:Promille",
            "°C": "m:Grad Celsius",
            "°": "m:Grad",
            "km/h": "m:Kilometer pro Stunde",
            "m/s": "m:Meter pro Sekunde",
            "km²": "m:Quadratkilometer",
            "m²": "m:Quadratmeter",
            "qm": "m:Quadratmeter",
            "m³": "m:Kubikmeter",
            "km": "m:Kilometer",
            "m": "m:Meter",
            "cm": "m:Zentimeter",
            "mm": "m:Millimeter",
            "t": "f:Tonne|Tonnen",
            "kg": "m:Kilogramm",
            "g": "m:Gramm",
            "mg": "m:Milligramm",
            "l": "m:Liter",
            "ml": "m:Milliliter",
            "ha": "m:Hektar",
            "Std.": "f:Stunde|Stunden",
            "Min.": "f:Minute|Minuten",
            "min": "f:Minute|Minuten",
            "Sek.": "f:Sekunde|Sekunden",
            "kW": "m:Kilowatt",
            "kWh": "f:Kilowattstunde|Kilowattstunden",
            "GB": "m:Gigabyte",
            "MB": "m:Megabyte",
            "Stk.": "m:Stück",
        }
    )
    | words_of("m", "Euro Dollar Prozent Meter Kilometer Grad Jahr Tag Monat Mal Kilo Liter")
    | words_of("f", "Stunde Minute Sekunde Woche Person Seite Tonne"),
    scales=nouns(
        {
            "Tsd.": "m:tausend",
            "Mio.": "f:Million|Millionen",
            "Mio": "f:Million|Millionen",
            "Mrd.": "f:Milliarde|Milliarden",
            "Mrd": "f:Milliarde|Milliarden",
            "Million": "f:Million",
            "Millionen": "Millionen",
            "Milliarde": "f:Milliarde",
            "Milliarden": "Milliarden",
        }
    ),
    currencies=nouns(
        {
            "€": "m:Euro",
            "EUR": "m:Euro",
            "$": "m:Dollar",
            "£": "m:Pfund",
            "CHF": "m:Franken",
        }
    ),
    cents=nouns({"€": "m:Cent", "EUR": "m:Cent", "$": "m:Cent", "CHF": "m:Rappen"}),
    say_cents=False,
    date=_date,
    clock=_clock,
    clock_words=("Uhr",),
    abbreviations=capitalized(
        {
            "z.B.": "zum Beispiel",
            "z. B.": "zum Beispiel",
            "d.h.": "das heißt",
            "d. h.": "das heißt",
            "u.a.": "unter anderem",
            "u. a.": "unter anderem",
            "usw.": "und so weiter",
            "etc.": "et cetera",
            "bzw.": "beziehungsweise",
            "vgl.": "vergleiche",
            "ca.": "zirka",
            "evtl.": "eventuell",
            "ggf.": "gegebenenfalls",
            "sog.": "sogenannte",
            "inkl.": "inklusive",
            "Dr.": "Doktor",
            "Prof.": "Professor",
            "Hr.": "Herr",
            "Fr.": "Frau",
            "St.": "Sankt",
            "Str.": "Straße",
            "Tel.": "Telefon",
            "v. Chr.": "vor Christus",
            "n. Chr.": "nach Christus",
        }
    )
    | {"GmbH": "Geh emm beh hah", "max.": "maximal"},
    numbered={
        "Nr.": "Nummer",
        "nr.": "Nummer",
        "S.": "Seite",
        "Kap.": "Kapitel",
        "Abs.": "Absatz",
        "Max.": "maximal",
    },
    symbols={
        "№": "Nummer",
        "#": "Nummer",
        "&": "und",
        "+": "plus",
        "=": "gleich",
        "×": "mal",
        "÷": "geteilt durch",
        "±": "plus minus",
        "≈": "ungefähr",
        "~": "ungefähr",
        "§": "Paragraf",
        ".": "Punkt",
        "@": "ät",
        "/": "Schrägstrich",
        "-": "Bindestrich",
        "_": "Unterstrich",
    },
    letters=letter_names(
        "a=ah b=beh c=zeh d=deh e=eh f=eff g=geh h=hah i=ih j=jott k=kah l=ell m=emm n=enn o=oh "
        "p=peh q=kuh r=err s=ess t=teh u=uh v=fau w=weh x=iks y=ypsilon z=zett ä=äh ö=öh ü=üh"
    ),
    vowels="aeiouyäöü",
    spelled=("USA", "EU", "UNO", "AG", "EDV", "KI", "IT", "PC", "BIP", "EZB", "ADAC"),
    single_letters=True,
    openers=OPENERS,
    rules=(
        (
            r"(?P<before>\b[A-Za-z]+ )?(?<![\d.,])(?P<d>\d{1,2})\. ?(?P<m>\d{1,2})\."
            r"(?: ?(?P<y>\d{4})(?!\d)|(?![\d.])(?= |$))",
            _numeric_date,
        ),
        (
            r"(?P<before>\b[A-Za-zÄÖÜäöü]+ )?(?<![\d.,])(?P<n>\d{1,3})\. "
            rf"(?P<noun>{_NOUNS})(?!\w)",
            _ordinal,
        ),
        (
            rf"\b(?P<at>(?:im Jahre?|in den Jahren|seit|bis|von|anno|Sommer|Winter|{_MONTH}) )"
            r"(?P<n>1[1-9]\d\d)(?![\w%]|[.,:/-]\d| ?[%€$])",
            lambda match: f"{match['at']}{year(int(match['n']))}",
        ),
        # elsewhere it is a name: Das ist Max.
        (r"(?<![\w.])Max\.(?=\s+[a-zäöü])|^\s*Max\.(?=\s+\w)", lambda match: "maximal"),
    ),
)
