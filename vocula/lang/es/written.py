"""Spanish: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, capitalized, letter_names, nouns, roman, words_of
from . import g2p
from .numbers import cardinal, ordinal

_MONTHS = (
    *("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre"),
    *("octubre", "noviembre", "diciembre"),
)
# Kings and popes: up to ten with an ordinal (Felipe sexto), then with a cardinal (Luis catorce).
_NAMES = (
    "Alfonso|Benedicto|Carlos|Eduardo|Enrique|Felipe|Fernando|Francisco|Guillermo|Jaime|Jorge"
    "|Juan|León|Luis|Pablo|Pedro|Pío|Sancho"
)


def _date(day: int, month: int, year: int) -> str:
    said = "primero" if day == 1 else cardinal(day)
    return f"{said} de {_MONTHS[month - 1]} de {cardinal(year)}"


def _clock(hour: int, minute: int) -> str:
    hours = re.sub(r"uno$", "una", cardinal(hour))
    if minute:
        return f"{hours} y {cardinal(minute)}"
    return f"{hours} horas" if hour > 12 else hours


def _ordinal(match: re.Match[str]) -> str | None:
    """1.º → primero, 3.ª → tercera, 1.er → primer; 25º is rather a temperature."""
    number, suffix = int(match["n"]), match["suffix"]
    if not 0 < number <= 20:
        return None
    if suffix == "er":
        return re.sub(r"(primer|tercer)o$", r"\1", ordinal(number))
    return ordinal(number, "a" if suffix in ("ª", "ra") else "o")


def _king(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    if number is None:
        return None
    return f"{match['name']} {ordinal(number) if number <= 10 else cardinal(number)}"


def _queen(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    return None if number is None else f"{match['name']} {ordinal(number, 'a')}"


def _century(match: re.Match[str]) -> str | None:
    number = roman(match["r"])
    if number is None:
        return None
    return f"{match['noun']} {'primero' if number == 1 else cardinal(number)}"


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = (
    *("Es", "Ella", "Ellos", "Esto", "Esta", "Este", "Pero", "Entonces", "Cuando", "En"),
    *("No", "El", "La", "Los", "Las"),
)

WRITTEN = Written(
    cardinal=cardinal,
    point="coma",
    minus="menos",
    percent="por ciento",
    plus="más",
    to="a",
    agree={
        "m": ((r"veintiuno$", "veintiún"), (r"\buno$", "un")),
        "f": ((r"uno$", "una"), (r"ientos(?!.*mill)", "ientas")),
    },
    of=lambda word: f"de {word}",
    units=nouns(
        {
            "%": "por ciento",
            "‰": "por mil",
            "°C": "m:grado Celsius|grados Celsius",
            "ºC": "m:grado Celsius|grados Celsius",
            "°": "m:grado|grados",
            "km/h": "m:kilómetro por hora|kilómetros por hora",
            "m/s": "m:metro por segundo|metros por segundo",
            "km²": "m:kilómetro cuadrado|kilómetros cuadrados",
            "m²": "m:metro cuadrado|metros cuadrados",
            "m³": "m:metro cúbico|metros cúbicos",
            "km": "m:kilómetro|kilómetros",
            "m": "m:metro|metros",
            "cm": "m:centímetro|centímetros",
            "mm": "m:milímetro|milímetros",
            "t": "f:tonelada|toneladas",
            "kg": "m:kilo|kilos",
            "g": "m:gramo|gramos",
            "mg": "m:miligramo|miligramos",
            "l": "m:litro|litros",
            "L": "m:litro|litros",
            "ml": "m:mililitro|mililitros",
            "ha": "f:hectárea|hectáreas",
            "min": "m:minuto|minutos",
            "min.": "m:minuto|minutos",
            "seg": "m:segundo|segundos",
            "seg.": "m:segundo|segundos",
            "kW": "m:kilovatio|kilovatios",
            "kWh": "m:kilovatio hora|kilovatios hora",
            "GB": "m:gigabyte|gigabytes",
            "MB": "m:megabyte|megabytes",
        }
    )
    | words_of("m", "euro euros dólar dólares peso pesos año años día días mes meses minuto")
    | words_of("m", "minutos segundo segundos metro metros kilómetro kilómetros kilo kilos")
    | words_of("f", "hora horas persona personas semana semanas vez veces libra libras")
    | words_of("f", "página páginas"),
    scales=nouns(
        {
            "M": "m:millón|millones",
            "mill.": "m:millón|millones",
            "millón": "m:millón",
            "millones": "m:millones",
        }
    ),
    currencies=nouns(
        {
            "€": "m:euro|euros",
            "EUR": "m:euro|euros",
            "$": "m:dólar|dólares",
            "US$": "m:dólar|dólares",
            "USD": "m:dólar|dólares",
            "MXN": "m:peso mexicano|pesos mexicanos",
            "£": "f:libra|libras",
        }
    ),
    cents=nouns(
        {
            "€": "m:céntimo|céntimos",
            "EUR": "m:céntimo|céntimos",
            "$": "m:centavo|centavos",
            "US$": "m:centavo|centavos",
            "USD": "m:centavo|centavos",
        }
    ),
    and_cents=" con ",
    date=_date,
    clock=_clock,
    clock_words=("h", "h.", "hrs", "hrs."),
    abbreviations=capitalized(
        {
            "Sr.": "señor",
            "Sra.": "señora",
            "Srta.": "señorita",
            "Sres.": "señores",
            "Dr.": "doctor",
            "Dra.": "doctora",
            "Dña.": "doña",
            "Ud.": "usted",
            "Uds.": "ustedes",
            "prof.": "profesor",
            "etc.": "etcétera",
            "p. ej.": "por ejemplo",
            "p.ej.": "por ejemplo",
            "aprox.": "aproximadamente",
            "avda.": "avenida",
            "av.": "avenida",
            "tel.": "teléfono",
            "a. C.": "antes de Cristo",
            "a.C.": "antes de Cristo",
            "d. C.": "después de Cristo",
            "d.C.": "después de Cristo",
            "a. m.": "a eme",
            "a.m.": "a eme",
            "p. m.": "pe eme",
            "p.m.": "pe eme",
            "EE. UU.": "Estados Unidos",
            "EE.UU.": "Estados Unidos",
            "EEUU": "Estados Unidos",
        }
    ),
    numbered=capitalized(
        {
            "n.º": "número",
            "nº": "número",
            "núm.": "número",
            "pág.": "página",
            "p.": "página",
            "art.": "artículo",
            "cap.": "capítulo",
        }
    ),
    symbols={
        "№": "número",
        "#": "número",
        "&": "y",
        "+": "más",
        "=": "igual a",
        "×": "por",
        "÷": "entre",
        "±": "más menos",
        "≈": "aproximadamente",
        "~": "aproximadamente",
        ".": "punto",
        "@": "arroba",
        "/": "barra",
        "-": "guion",
        "_": "guion bajo",
    },
    letters=letter_names(
        "a=a b=be c=ce d=de e=e f=efe g=ge h=hache i=i j=jota k=ka l=ele m=eme n=ene ñ=eñe o=o "
        "p=pe q=cu r=erre s=ese t=te u=u v=uve w=uve_doble x=equis y=ye z=zeta"
    ),
    vowels=g2p.VOWEL_LETTERS,
    spelled=("UE", "ADN", "IA"),
    openers=OPENERS,
    rules=(
        (r"(?<![\w.,])(?P<n>\d{1,2})\.?(?P<suffix>º|ª|er|ra)(?!\w| ?C\b)", _ordinal),
        (r"(?<![\w.,])1(?= de (?:" + "|".join(_MONTHS) + r")(?!\w))", lambda match: "primero"),
        (r"\b(?P<noun>[Ss]iglo) (?P<r>[IVX]+)(?!\w)", _century),
        (rf"\b(?P<name>{_NAMES}) (?P<r>[IVX]+)(?!\w)", _king),
        (r"\b(?P<name>Isabel|Juana) (?P<r>[IVX]+)(?!\w)", _queen),
        (
            r"(?<![\w.])(?<![Vv]itamina )(?<![Hh]epatitis )(?<![Gg]rupo )(?<![Pp]lan )"
            r"D\.(?=\s+[A-ZÁÉÍÓÚÑ](?!\.))",
            lambda match: "don",
        ),
    ),
)
