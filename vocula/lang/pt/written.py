"""Portuguese of both norms: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re
from collections.abc import Callable

from ..common.written import Written, capitalized, letter_names, nouns, roman, words_of
from . import g2p
from .numbers import cardinal, ordinal

_MONTHS = (
    *("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro"),
    *("outubro", "novembro", "dezembro"),
)
_KINGS = "Afonso|Bento|Carlos|Fernando|Filipe|Francisco|Henrique|João|Jorge|Leão|Luís|Manuel"
_KINGS += "|Paulo|Pedro|Pio|Sancho"
_FEMININE = ((r"\bum$", "uma"), (r"\bdois$", "duas"), (r"entos(?!.*(?:lh|li))", "entas"))


def _ordinal(match: re.Match[str]) -> str | None:
    number = int(match["n"])
    return ordinal(number, "a" if match["suffix"] == "ª" else "o") if 0 < number < 100 else None


# Capitalized words that open a sentence (``Language.openers``).
OPENERS = ("Ele", "Ela", "Eles", "Isso", "Este", "Esta", "Mas", "Depois", "Quando", "Em")


def written(numerals: Callable[[int], str]) -> Written:
    """The table with the numerals of one norm."""

    def date(day: int, month: int, year: int) -> str:
        said = "primeiro" if day == 1 else numerals(day)
        return f"{said} de {_MONTHS[month - 1]} de {numerals(year)}"

    def clock(hour: int, minute: int) -> str:
        hours = numerals(hour)
        for pattern, said in _FEMININE[:2]:
            hours = re.sub(pattern, said, hours)
        if minute:
            return f"{hours} e {numerals(minute)}"
        return f"{hours} {'hora' if hour == 1 else 'horas'}"

    def hours(match: re.Match[str]) -> str:
        return clock(int(match["h"]), int(match["m"] or 0))

    def named(match: re.Match[str]) -> str | None:
        """Up to ten with an ordinal (século quinto), then with a cardinal (século vinte)."""
        number = roman(match["r"])
        if number is None:
            return None
        ending = "a" if match["name"] in ("Isabel", "Maria") else "o"
        said = ordinal(number, ending) if number <= 10 else numerals(number)
        return f"{match['name']} {said}"

    return Written(
        cardinal=numerals,
        point="vírgula",
        minus="menos",
        percent="por cento",
        plus="mais",
        to="a",
        agree={"f": _FEMININE},
        of=lambda word: f"de {word}",
        units=nouns(
            {
                "%": "por cento",
                "‰": "por mil",
                "°C": "grau Celsius|graus Celsius",
                "ºC": "grau Celsius|graus Celsius",
                "°": "grau|graus",
                "km/h": "quilômetro por hora|quilômetros por hora",
                "m/s": "metro por segundo|metros por segundo",
                "km²": "quilômetro quadrado|quilômetros quadrados",
                "m²": "metro quadrado|metros quadrados",
                "m³": "metro cúbico|metros cúbicos",
                "km": "quilômetro|quilômetros",
                "m": "metro|metros",
                "cm": "centímetro|centímetros",
                "mm": "milímetro|milímetros",
                "t": "f:tonelada|toneladas",
                "kg": "quilo|quilos",
                "g": "grama|gramas",
                "mg": "miligrama|miligramas",
                "l": "litro|litros",
                "L": "litro|litros",
                "ml": "mililitro|mililitros",
                "ha": "hectare|hectares",
                "min": "minuto|minutos",
                "min.": "minuto|minutos",
                "seg": "segundo|segundos",
                "seg.": "segundo|segundos",
                "kW": "quilowatt|quilowatts",
                "kWh": "quilowatt hora|quilowatts hora",
                "GB": "gigabyte|gigabytes",
                "MB": "megabyte|megabytes",
            }
        )
        | words_of("f", "hora horas semana semanas pessoa pessoas vez vezes libra libras")
        | words_of("f", "página páginas"),
        scales=nouns(
            {
                "mi": "milhão|milhões",
                "bi": "bilhão|bilhões",
                "M": "milhão|milhões",
                "milhão": "milhão",
                "milhões": "milhões",
                "bilhão": "bilhão",
                "bilhões": "bilhões",
            }
        ),
        currencies=nouns(
            {
                "R$": "real|reais",
                "BRL": "real|reais",
                "€": "euro|euros",
                "EUR": "euro|euros",
                "$": "dólar|dólares",
                "US$": "dólar|dólares",
                "USD": "dólar|dólares",
                "£": "f:libra|libras",
            }
        ),
        cents=nouns(
            {
                "R$": "centavo|centavos",
                "BRL": "centavo|centavos",
                "€": "cêntimo|cêntimos",
                "EUR": "cêntimo|cêntimos",
                "$": "centavo|centavos",
                "US$": "centavo|centavos",
                "USD": "centavo|centavos",
            }
        ),
        and_cents=" e ",
        date=date,
        clock=clock,
        abbreviations=capitalized(
            {
                "sr.": "senhor",
                "sra.": "senhora",
                "srta.": "senhorita",
                "srs.": "senhores",
                "dr.": "doutor",
                "dra.": "doutora",
                "prof.": "professor",
                "profa.": "professora",
                "etc.": "etcétera",
                "p. ex.": "por exemplo",
                "p.ex.": "por exemplo",
                "aprox.": "aproximadamente",
                "av.": "avenida",
                "tel.": "telefone",
                "a.C.": "antes de Cristo",
                "d.C.": "depois de Cristo",
                "EUA": "Estados Unidos",
            }
        ),
        numbered=capitalized(
            {
                "n.º": "número",
                "nº": "número",
                "n°": "número",
                "pág.": "página",
                "p.": "página",
                "art.": "artigo",
                "cap.": "capítulo",
            }
        ),
        symbols={
            "№": "número",
            "#": "número",
            "&": "e",
            "+": "mais",
            "=": "igual a",
            "×": "vezes",
            "÷": "dividido por",
            "±": "mais ou menos",
            "≈": "aproximadamente",
            "~": "aproximadamente",
            ".": "ponto",
            "@": "arroba",
            "/": "barra",
            "-": "hífen",
            "_": "sublinhado",
        },
        letters=letter_names(
            "a=á b=bê c=cê d=dê e=é f=efe g=gê h=agá i=i j=jota k=cá l=ele m=eme n=ene o=ó p=pê "
            "q=quê r=erre s=esse t=tê u=u v=vê w=dáblio x=xis y=ípsilon z=zê"
        ),
        vowels=g2p.VOWEL_LETTERS,
        spelled=("UE", "IA"),
        openers=OPENERS,
        rules=(
            (r"(?<![\w.,])(?P<n>\d{1,2})\.?(?P<suffix>[ºª])(?!\w| ?C\b)", _ordinal),
            (rf"(?<![\w.,])1(?= de (?:{'|'.join(_MONTHS)})(?!\w))", lambda match: "primeiro"),
            (r"(?<![\w.,:])(?P<h>[01]?\d|2[0-4]) ?h(?: ?(?P<m>[0-5]\d)(?:min)?)?(?!\w)", hours),
            (rf"\b(?P<name>[Ss]éculo|{_KINGS}|Isabel|Maria) (?P<r>[IVX]+)(?!\w)", named),
        ),
    )


WRITTEN = written(cardinal)
