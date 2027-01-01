"""Turkish: dates, time, money, units, signs and abbreviations in words."""

from __future__ import annotations

import re

from ..common.written import Written, capitalized, letter_names, nouns, roman
from .numbers import cardinal, ordinal

_MONTHS = (
    *("ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül"),
    *("ekim", "kasım", "aralık"),
)


def _date(day: int, month: int, year: int) -> str:
    return f"{cardinal(day)} {_MONTHS[month - 1]} {cardinal(year)}"


def _clock(hour: int, minute: int) -> str:
    if not minute:
        return cardinal(hour)
    minutes = cardinal(minute) if minute >= 10 else f"{cardinal(0)} {cardinal(minute)}"
    return f"{cardinal(hour)} {minutes}"


# Endings written after an apostrophe (typography drops it): 5'te, 2024'ün, 3'üncü
_ENDING = re.compile(
    r"n?[dt][ae](?:n|ki)?|[ae]|y[ae]|[ıiuü]|[sy][ıiuü]|n?[ıiuü]n|l[ıiuü]k?|l[ae]r\w*|ş?[ae]r"
)
_ORDINAL_ENDING = re.compile(r"[ıiuü]?nc[ıiuü](?P<rest>\w*)")


def _suffixed(match: re.Match[str]) -> str | None:
    number, tail = int(match["n"]), match["tail"]
    counted = _ORDINAL_ENDING.fullmatch(tail)
    if counted:
        return ordinal(number) + counted["rest"]
    if _ENDING.fullmatch(tail) is None:
        return None
    words = cardinal(number)
    if words.endswith("dört") and tail[0] in "aeıiuü":  # dört → dördü
        words = f"{words[:-1]}d"
    return words + tail


def _time_suffixed(match: re.Match[str]) -> str | None:
    if _ENDING.fullmatch(match["tail"]) is None:
        return None
    return _clock(int(match["h"]), int(match["m"])) + match["tail"]


def _dotted_roman(value: str) -> str | None:
    number = roman(value)
    return None if number is None else ordinal(number)


WRITTEN = Written(
    cardinal=cardinal,
    point="virgül",
    minus="eksi",
    percent="yüzde",
    plus="artı",
    percent_first=True,
    units=nouns(
        {
            "%": "yüzde",
            "°C": "derece",
            "°": "derece",
            "km/sa": "kilometre bölü saat",
            "km/s": "kilometre bölü saat",
            "m/s": "metre bölü saniye",
            "km²": "kilometrekare",
            "m²": "metrekare",
            "m³": "metreküp",
            "km": "kilometre",
            "m": "metre",
            "cm": "santimetre",
            "mm": "milimetre",
            "t": "ton",
            "kg": "kilogram",
            "kg.": "kilogram",
            "g": "gram",
            "gr": "gram",
            "mg": "miligram",
            "L": "litre",
            "l": "litre",
            "lt": "litre",
            "ml": "mililitre",
            "ha": "hektar",
            "sa.": "saat",
            "dk.": "dakika",
            "dk": "dakika",
            "sn.": "saniye",
            "sn": "saniye",
            "kW": "kilovat",
            "GB": "gigabayt",
            "MB": "megabayt",
        }
    ),
    scales=nouns(
        {
            "bin": "bin",
            "milyon": "milyon",
            "milyar": "milyar",
            "trilyon": "trilyon",
            "mn": "milyon",
            "mr": "milyar",
        }
    ),
    currencies=nouns(
        {
            "₺": "lira",
            "TL": "lira",
            "TRY": "lira",
            "$": "dolar",
            "€": "avro",
            "£": "sterlin",
            "₽": "ruble",
        }
    ),
    cents=nouns({"₺": "kuruş", "TL": "kuruş", "TRY": "kuruş", "$": "sent", "€": "sent"}),
    date=_date,
    clock=_clock,
    abbreviations={"Sn.": "sayın"}
    | capitalized(
        {
            "dr.": "doktor",
            "prof.": "profesör",
            "doç.": "doçent",
            "av.": "avukat",
            "örn.": "örneğin",
            "bkz.": "bakınız",
            "vb.": "ve benzeri",
            "vs.": "vesaire",
            "cad.": "caddesi",
            "sok.": "sokak",
            "mah.": "mahallesi",
            "tel.": "telefon",
            "yy.": "yüzyıl",
            "M.Ö.": "milattan önce",
            "M.S.": "milattan sonra",
        }
    ),
    numbered=capitalized({"no.": "numara", "no:": "numara", "s.": "sayfa"}),
    symbols={
        "№": "numara",
        "#": "numara",
        "&": "ve",
        "+": "artı",
        "=": "eşittir",
        "×": "çarpı",
        "±": "artı eksi",
        "≈": "yaklaşık",
        "~": "yaklaşık",
        ".": "nokta",
        "@": "et",
        "/": "bölü",
        "-": "tire",
        "_": "alt çizgi",
    },
    letters=letter_names(
        "a=a b=be c=ce ç=çe d=de e=e f=fe g=ge ğ=yumuşak_ge h=he ı=ı i=i j=je k=ke l=le m=me n=ne "
        "o=o ö=ö p=pe q=kü r=re s=se ş=şe t=te u=u ü=ü v=ve w=çift_ve x=iks y=ye z=ze"
    ),
    vowels="aeıioöuü",
    spelled=("ABD", "AB"),
    rules=(
        (r"%\s?(?P<n>\d+(?:[.,]\d+)?)(?!\d)", lambda match: f"yüzde {match['n']}"),
        (
            r"(?<![\w:])(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?P<tail>[a-zıü]{1,8})(?!\w)",
            _time_suffixed,
        ),
        (r"(?<![\w.,:])(?P<n>\d{1,9})(?P<tail>[a-zçğıöşü]{1,8})(?!\w)", _suffixed),
        # 5. sınıf, 20. yüzyıl; before a capital the period may end a sentence
        (
            r"(?<![\w.,])(?P<n>\d{1,4})\.(?= [a-zçğıöşü])",
            lambda match: ordinal(int(match["n"])),
        ),
        (r"(?<!\w)(?P<r>[IVX]+)\.(?= [a-zçğıöşüA-ZÇĞİÖŞÜ])", lambda m: _dotted_roman(m["r"])),
    ),
)
