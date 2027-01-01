"""Italian: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, capitalized, letter_names, nouns, roman, words_of
from . import g2p
from .numbers import cardinal, ordinal

_MONTHS = (
    *("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto"),
    *("settembre", "ottobre", "novembre", "dicembre"),
)
_KINGS = (
    "Alessandro|Benedetto|Carlo|Emanuele|Enrico|Federico|Ferdinando|Francesco|Giacomo|Giorgio"
    "|Giovanni|Leone|Luigi|Paolo|Pio|Umberto|Vittorio"
)


def _date(day: int, month: int, year: int) -> str:
    return f"{'primo' if day == 1 else cardinal(day)} {_MONTHS[month - 1]} {cardinal(year)}"


def _clock(hour: int, minute: int) -> str:
    hours = "una" if hour == 1 else cardinal(hour)
    return f"{hours} e {cardinal(minute)}" if minute else hours


def _ordinal(match: re.Match[str]) -> str | None:
    number = int(match["n"])
    return ordinal(number, "a" if match["suffix"] == "ª" else "o") if number else None


def _named(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    if number is None:
        return None
    return f"{match['name']} {ordinal(number, 'a' if match['name'] == 'Elisabetta' else 'o')}"


def _century(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    return None if number is None else ordinal(number)


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = ("Lui", "Lei", "Loro", "Questo", "Questa", "Poi", "Quando", "Non")

WRITTEN = Written(
    cardinal=cardinal,
    point="virgola",
    minus="meno",
    percent="per cento",
    plus="più",
    to="a",
    agree={"m": ((r"\buno$", "un"),), "f": ((r"\buno$", "una"),)},
    of=lambda word: f"di {word}",
    units=nouns(
        {
            "%": "per cento",
            "‰": "per mille",
            "°C": "m:grado Celsius|gradi Celsius",
            "°": "m:grado|gradi",
            "km/h": "m:chilometro orario|chilometri orari",
            "m/s": "m:metro al secondo|metri al secondo",
            "km²": "m:chilometro quadrato|chilometri quadrati",
            "m²": "m:metro quadrato|metri quadrati",
            "mq": "m:metro quadrato|metri quadrati",
            "m³": "m:metro cubo|metri cubi",
            "km": "m:chilometro|chilometri",
            "m": "m:metro|metri",
            "cm": "m:centimetro|centimetri",
            "mm": "m:millimetro|millimetri",
            "t": "f:tonnellata|tonnellate",
            "kg": "m:chilo|chili",
            "g": "m:grammo|grammi",
            "gr": "m:grammo|grammi",
            "mg": "m:milligrammo|milligrammi",
            "l": "m:litro|litri",
            "ml": "m:millilitro|millilitri",
            "ha": "m:ettaro|ettari",
            "min": "m:minuto|minuti",
            "min.": "m:minuto|minuti",
            "sec": "m:secondo|secondi",
            "sec.": "m:secondo|secondi",
            "kW": "m:chilowatt",
            "kWh": "chilowattora",
            "GB": "m:gigabyte",
            "MB": "m:megabyte",
        }
    )
    | words_of("m", "euro dollaro anno giorno mese minuto secondo metro chilometro chilo grado")
    | words_of("f", "ora settimana volta persona sterlina pagina"),
    scales=nouns(
        {
            "mln": "m:milione|milioni",
            "mld": "m:miliardo|miliardi",
            "milione": "m:milione",
            "milioni": "milioni",
            "miliardo": "m:miliardo",
            "miliardi": "miliardi",
        }
    ),
    currencies=nouns(
        {
            "€": "m:euro",
            "EUR": "m:euro",
            "$": "m:dollaro|dollari",
            "£": "f:sterlina|sterline",
            "CHF": "m:franco svizzero|franchi svizzeri",
        }
    ),
    cents=nouns(
        {
            "€": "m:centesimo|centesimi",
            "EUR": "m:centesimo|centesimi",
            "$": "m:centesimo|centesimi",
        }
    ),
    and_cents=" e ",
    date=_date,
    clock=_clock,
    abbreviations=capitalized(
        {
            "sig.": "signor",
            "sig.ra": "signora",
            "sig.na": "signorina",
            "sigg.": "signori",
            "dott.": "dottor",
            "dott.ssa": "dottoressa",
            "dr.": "dottor",
            "prof.": "professor",
            "prof.ssa": "professoressa",
            "ing.": "ingegner",
            "avv.": "avvocato",
            "ecc.": "eccetera",
            "es.": "esempio",
            "p.es.": "per esempio",
            "p. es.": "per esempio",
            "tel.": "telefono",
            "p.zza": "piazza",
            "v.le": "viale",
            "a.C.": "avanti Cristo",
            "d.C.": "dopo Cristo",
            "S.p.A.": "esse pi a",
            "SpA": "esse pi a",
            "S.r.l.": "esse erre elle",
            "Srl": "esse erre elle",
        }
    ),
    numbered=capitalized(
        {
            "n.": "numero",
            "nº": "numero",
            "n°": "numero",
            "pag.": "pagina",
            "p.": "pagina",
            "art.": "articolo",
            "cap.": "capitolo",
        }
    ),
    symbols={
        "№": "numero",
        "#": "numero",
        "&": "e",
        "+": "più",
        "=": "uguale",
        "×": "per",
        "÷": "diviso",
        "±": "più o meno",
        "≈": "circa",
        "~": "circa",
        ".": "punto",
        "@": "chiocciola",
        "/": "barra",
        "-": "trattino",
        "_": "trattino basso",
    },
    letters=letter_names(
        "a=a b=bi c=ci d=di e=e f=effe g=gi h=acca i=i j=i_lunga k=cappa l=elle m=emme n=enne o=o "
        "p=pi q=cu r=erre s=esse t=ti u=u v=vu w=doppia_vu x=ics y=ipsilon z=zeta"
    ),
    vowels=g2p.VOWEL_LETTERS,
    spelled=("UE", "IA"),
    openers=OPENERS,
    rules=(
        (r"(?<![\w.,])(?P<n>\d{1,4})(?P<suffix>[ºª])(?!\w| ?C\b)", _ordinal),
        (rf"(?<![\w.,])1°?(?= (?:{'|'.join(_MONTHS)})(?!\w))", lambda match: "primo"),
        (r"(?<!\w)(?P<r>[IVX]+)(?= (?:secolo|sec\.))", _century),
        (rf"\b(?P<name>{_KINGS}|Elisabetta) (?P<r>[IVX]+)(?!\w)", _named),
    ),
)
