"""Dates, times, years and centuries, Roman numerals."""

from __future__ import annotations

import functools
import re

from .context import after_noun, at_sentence_end, letters_before, preposition_before
from .grammar import cardinal, counted, governed, ordinal, ordinal_for_noun, restress
from .nouns import CASES, FORMS, NOUNS, plain
from .tables import (
    DATE_PREPOSITIONS,
    MONTH_ANY,
    MONTH_SHORT,
    MONTHS,
    NAME_ENDINGS,
    ORDINAL_ENDINGS,
    QUEENS,
    ROMAN_NOUNS,
    TODAY,
    UPPER,
    YEAR_PREPOSITIONS,
)


def _alternatives(words: set[str] | tuple[str, ...]) -> str:
    """Regex alternatives, longer before shorter."""
    return "|".join(sorted(words, key=lambda word: (-len(word), word)))


_DASH = r"\s?[-–—]\s?"
_MONTH_NAME = "|".join(MONTHS)
_YEAR_TAIL = r"(?P<y>\d{4})(?!\d)(?:\s*(?P<g>г\.|года\b))?"

# --- dates -------------------------------------------------------------------------------------

_NUMERIC_DATE = re.compile(rf"(?<![\d.])(?P<d>\d{{1,2}})\.(?P<m>\d{{1,2}})\.{_YEAR_TAIL}")
_ISO_DATE = re.compile(r"(?<![\d-])(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?![\d-])(?P<g>)")
_SLASH_DATE = re.compile(rf"(?<![\d/])(?P<d>\d{{1,2}})/(?P<m>\d{{1,2}})/{_YEAR_TAIL}(?!/)")
# «17.11.26»: two digits everywhere, otherwise it is a version or a section number
_SHORT_DATE = re.compile(
    r"(?<![\d.])(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{2})(?!\d|\.\d)(?:\s*(?P<g>г\.|года\b))?"
)
_SHORT_MONTH = re.compile(rf"(?<=\d )(?P<month>{'|'.join(MONTH_SHORT)})\.(?P<end>\s*$)?")
# «с 1 по 5 мая»: the first number is genitive
_RANGE_START = re.compile(
    rf"\b(?P<p>[сС]о?|[оО]т)\s+(?P<d>\d{{1,2}})"
    rf"(?=\s+(?:по|до)\s+\d{{1,2}}(?:-[а-я]+)?\s+(?:{_MONTH_NAME})\b)"
)
_DAY_MONTH = re.compile(
    rf"(?<![\d,.])(?P<d>\d{{1,2}})(?:-(?P<s>го|е|ое|ого|му|ому|м|ом))?"
    rf"(?:{_DASH}(?P<d2>\d{{1,2}})(?:-[а-я]+)?)?"
    rf"\s+(?P<month>{_MONTH_NAME})\b(?:\s+{_YEAR_TAIL})?"
)
_MONTH_YEAR = re.compile(rf"(?P<month>\b{MONTH_ANY})\s+{_YEAR_TAIL}")


def _year_of(match: re.Match[str]) -> str:
    """« две тысячи двадцать шестого года» (with a dot if «г.» ended the sentence)."""
    if not match["y"]:
        return ""
    dot = "." if match["g"] == "г." and at_sentence_end(match.string, match.end()) else ""
    return f" {ordinal(int(match['y']), 'gen')} года{dot}"


def _day_case(match: re.Match[str], ending: str | None = None) -> str:
    text, start = match.string, match.start()
    preposition = preposition_before(text, start)
    if not preposition:
        word = letters_before(text, start)
        if word is not None and word.lower() in TODAY:
            return "nom"  # сегодня семнадцатое ноября
    cases = governed(preposition, DATE_PREPOSITIONS) if preposition else ("gen",)
    by_ending = [
        case for case, gender in ORDINAL_ENDINGS.get(ending or "", ()) if gender in ("m", "n")
    ]
    for case in cases:
        if case in by_ending:
            return case
    return by_ending[0] if by_ending else cases[0]


def _numeric_date(match: re.Match[str]) -> str:
    day, month = int(match["d"]), int(match["m"])
    if not (1 <= day <= 31 and 1 <= month <= 12 and int(match["y"])):
        return match[0]
    return f"{ordinal(day, _day_case(match), 'n')} {MONTHS[month - 1]}{_year_of(match)}"


def _range_start(match: re.Match[str]) -> str:
    day = int(match["d"])
    if not 1 <= day <= 31:
        return match[0]
    return f"{match['p']} {ordinal(day, 'gen', 'n')}"


def _day_month(match: re.Match[str]) -> str:
    case = _day_case(match, match["s"])
    days = " — ".join(ordinal(int(day), case, "n") for day in (match["d"], match["d2"]) if day)
    return f"{days} {match['month']}{_year_of(match)}"


def dates(text: str) -> str:
    """Numeric, ISO and verbal dates: «17.11.2026», «2026-11-17», «5 мая 1990 г.»."""
    text = _NUMERIC_DATE.sub(_numeric_date, text)
    text = _ISO_DATE.sub(_numeric_date, text)
    text = _SLASH_DATE.sub(_numeric_date, text)
    text = _SHORT_DATE.sub(_numeric_date, text)
    text = _SHORT_MONTH.sub(
        lambda m: MONTH_SHORT[m["month"]] + ("" if m["end"] is None else "."), text
    )
    text = _RANGE_START.sub(_range_start, text)
    text = _DAY_MONTH.sub(_day_month, text)
    return _MONTH_YEAR.sub(lambda m: m["month"] + _year_of(m), text)


# --- time ------------------------------------------------------------------------------------

_CLOCK = re.compile(r"(?<![\d:.,])(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?(?![\d:])")


# «10:00-18:00»; after «с» the range is «с … до …»
_CLOCK_RANGE = re.compile(
    r"(?P<from>\b[сС]\s+)?(?<![\d:.,])(?P<start>\d{1,2}:\d{2})\s?[-–—]\s?(?=\d{1,2}:\d{2}(?![\d:]))"
)
# a colon that is not a time: a score («3:1») or a ratio («масштаб 1:1000»)
_RATIO = re.compile(
    r"(?P<word>\b(?:[Мм]асштаб|[Сс]оотношени|[Пп]ропорци|[Кк]оэффициент)[а-яё]*\s+)"
    r"(?P<a>\d+):(?P<b>\d+)(?![\d:])"
)
_SCORE = re.compile(r"(?<![\d:.,])(?P<a>\d{1,2}):(?P<b>\d{1,2})(?![\d:])")


def _clock_range(match: re.Match[str]) -> str:
    if match["from"]:
        return f"{match['from']}{match['start']} до "
    return f"{match['start']} — "


def _clock(match: re.Match[str]) -> str:
    hours, minutes, seconds = int(match["h"]), match["m"], match["s"]
    if hours > 24 or int(minutes) > 59 or (seconds and int(seconds) > 59):
        return match[0]
    case = governed(preposition_before(match.string, match.start()))[0]
    if minutes == "00" and not seconds:  # в 15:00 → в пятнадцать часов
        return f"{cardinal(hours, case)} {counted('час', hours, case, True)}"
    words = [cardinal(hours, case)]
    tail_case = "nom" if case == "acc" else case
    for part in (minutes, seconds):
        if not part:
            continue
        if part[0] == "0":  # 21:01 → двадцать один ноль одна
            words.append("ноль")
        words.append(cardinal(int(part), tail_case, "f"))
    return " ".join(words)


def times(text: str) -> str:
    """24-hour time: «14:30», «в 9:05», «с 9:00 до 18:00»; scores and ratios: «3:1»."""
    text = _RATIO.sub(r"\g<word>\g<a> к \g<b>", text)
    text = _CLOCK_RANGE.sub(_clock_range, text)
    text = _CLOCK.sub(_clock, text)
    return _SCORE.sub(r"\g<a> \g<b>", text)


# --- years -------------------------------------------------------------------------------------

_YEAR_NOUN = NOUNS["год"]
_YEAR_WORDS = _alternatives(set(_YEAR_NOUN.forms) - {"лет"})
_YEAR_RANGE_START = re.compile(
    rf"\b(?P<p>[сС]о?|[оО]т)\s+(?P<y>\d{{3,4}})"
    rf"(?=\s+(?:по|до)\s+\d{{3,4}}\s*(?:гг?\.|(?:{_YEAR_WORDS})\b))"
)
_YEAR = re.compile(
    rf"(?<![\d,.])(?P<y>\d{{3,4}})(?:{_DASH}(?P<y2>\d{{3,4}}))?(?P<suf>-[а-яё]+)?"
    rf"\s*(?P<noun>гг\.|г\.|(?:{_YEAR_WORDS})\b)"
)


def _year(match: re.Match[str]) -> str:
    noun = match["noun"]
    text, start = match.string, match.start()
    preposition = preposition_before(text, start)
    plural = noun == "гг." or noun in _YEAR_NOUN.forms[6:]
    if noun in ("г.", "гг."):
        if preposition:
            case = governed(preposition, YEAR_PREPOSITIONS)[0]
        else:
            case = "gen" if after_noun(text, start) else "nom"
        word = _YEAR_NOUN.form(plural, case, True).replace("л+ет", "год+ов")  # до 1995 гг.
        if at_sentence_end(text, match.end()):
            word += "."
    else:
        options = [case for case in CASES if _YEAR_NOUN.form(plural, case) == noun]
        wanted = governed(preposition, YEAR_PREPOSITIONS)
        case = next((c for c in wanted if c in options), options[0])
        word = restress(noun, _YEAR_NOUN.form(plural, case, True))
    decade = bool(match["suf"]) and plural  # в 1990-х годах
    years = [year for year in (match["y"], match["y2"]) if year]
    return " — ".join(ordinal(int(year), case, "m", decade) for year in years) + " " + word


def years(text: str) -> str:
    """Years and ranges: «в 1999 году», «2026 г.», «1941–1945 гг.», «в 1990-х годах»."""
    text = _YEAR_RANGE_START.sub(lambda m: f"{m['p']} {ordinal(int(m['y']), 'gen')}", text)
    return _YEAR.sub(_year, text)


# --- Roman numerals ---------------------------------------------------------------------------

_ROMAN_PLACES: tuple[tuple[str, ...], ...] = (
    ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"),
    ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"),
    ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM"),
    ("", "M", "MM", "MMM"),
)


def to_roman(n: int) -> str:
    """Canonical Roman numeral for 1…3999."""
    out = ""
    for place in _ROMAN_PLACES:
        n, digit = divmod(n, 10)
        out = place[digit] + out
    return out


@functools.cache
def _roman_values() -> dict[str, int]:
    return {to_roman(n): n for n in range(1, 4000)}


def roman_value(token: str) -> int | None:
    """Value of a canonical Roman numeral (Cyrillic «Х» = «X») or ``None``."""
    return _roman_values().get(token.replace("Х", "X"))


_ROMAN = r"[IVXLCХ]+"
_CENTURY_NOUN = NOUNS["век"]
_CENTURY = re.compile(
    rf"(?<![\w-])(?P<n>{_ROMAN})(?:{_DASH}(?P<n2>{_ROMAN}))?\s+"
    rf"(?P<noun>вв\.|в\.|(?:{_alternatives(set(_CENTURY_NOUN.forms))})\b)"
)
_BEFORE_NOUN = re.compile(r"(?<![\w-])(?P<n>[IVX]+)[ \t]+(?P<noun>[а-яё]{3,})\b")
_NAMED = re.compile(rf"(?P<name>\b[{UPPER}]?[а-яё]{{2,}})[ \t]+(?P<n>[IVX]+)\b(?![\w-])")


def _century(match: re.Match[str]) -> str:
    noun = match["noun"]
    preposition = preposition_before(match.string, match.start())
    wanted = governed(preposition, YEAR_PREPOSITIONS)
    if noun in ("в.", "вв."):
        case = wanted[0]
        word = _CENTURY_NOUN.form(noun == "вв.", case, True)
        if at_sentence_end(match.string, match.end()):
            word += "."
    else:
        plural = noun not in _CENTURY_NOUN.forms[:6]
        options = [c for c in CASES if _CENTURY_NOUN.form(plural, c) == noun]
        case = next((c for c in wanted if c in options), options[0])
        word = restress(noun, _CENTURY_NOUN.form(plural, case, True))
    values = [roman_value(token) for token in (match["n"], match["n2"]) if token]
    if None in values:
        return match[0]
    joined = " — ".join(ordinal(value, case) for value in values if value is not None)
    return joined + " " + word


def _before_noun(match: re.Match[str]) -> str:
    """«во II квартале», «I полугодие», «инвалид III группы»."""
    noun, value = match["noun"], roman_value(match["n"])
    lemma = FORMS.get(noun)
    if value is None or lemma not in ROMAN_NOUNS:
        return match[0]
    cases = governed(preposition_before(match.string, match.start()))
    said, stressed = ordinal_for_noun(value, lemma, noun, cases)
    return f"{said} {restress(noun, stressed) if stressed else noun}"


def _named(match: re.Match[str]) -> str:
    """«Пётр I», «при Екатерине II», «глава IV», «том II»."""
    word, value = match["name"], roman_value(match["n"])
    key = plain(word)
    if value is None or not (key in FORMS or word[0].isupper()):
        return match[0]
    if key in FORMS:  # глава IV: the ordinal agrees with the noun
        noun = NOUNS[FORMS[key]]
        gender = noun.gender
        case = next((c for c in CASES if noun.form(False, c) == key), "nom")
        word = restress(word, noun.form(False, case, True))
    else:  # monarch's name: case from the ending and the preposition
        gender = "f" if key.startswith(QUEENS) else "m"
        by_ending = next(
            (cases for ending, cases in NAME_ENDINGS[gender] if key.endswith(ending)), ("nom",)
        )
        wanted = governed(preposition_before(match.string, match.start()))
        case = next((c for c in wanted if c in by_ending), by_ending[0])
    return f"{word} {ordinal(value, case, gender)}"


def romans(text: str) -> str:
    """Roman numerals: centuries («XX век», «в XIX в.»), quarters, monarchs, chapter numbers."""
    text = _CENTURY.sub(_century, text)
    text = _BEFORE_NOUN.sub(_before_noun, text)
    return _NAMED.sub(_named, text)
