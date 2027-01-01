"""Kazakh text normalization: written Kazakh -> spoken Cyrillic words."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from .detect import word_language
from .letters import KK_LATIN_WORDS, LETTERS, fold_homoglyphs, is_kk_latin, latin_to_cyrillic
from .numbers import (
    HALF,
    ZERO,
    attach,
    attach_all,
    cardinal,
    collective,
    decimal,
    digits,
    fraction,
    ordinal,
)

_SPACE = "[   ]"
_INT = rf"\d{{1,3}}(?:{_SPACE}\d{{3}})+(?!\d)|\d+"
_DASH = "[-–—−]"
_CHAIN = rf"-(?P<chain>[{LETTERS}]+)"

MONTHS: tuple[str, ...] = (
    "қаңтар",
    "ақпан",
    "наурыз",
    "сәуір",
    "мамыр",
    "маусым",
    "шілде",
    "тамыз",
    "қыркүйек",
    "қазан",
    "қараша",
    "желтоқсан",
)


@dataclass(frozen=True)
class Unit:
    """Spoken form of a unit/sign written after (or before) a number."""

    word: str
    subunit: str | None = None  # currency: тиын, цент
    scale: bool = False  # млн, млрд: "1,5 млн" -> бір жарым миллион
    kind: str = ""  # "year", "years", "century", "centuries", "g"
    before: str = ""  # said before the number: 60 км/сағ -> сағатына алпыс километр


UNITS: dict[str, Unit] = {
    "%": Unit("пайыз"),
    "₸": Unit("теңге", "тиын"),
    "тг.": Unit("теңге", "тиын"),
    "тг": Unit("теңге", "тиын"),
    "$": Unit("доллар", "цент"),
    "€": Unit("еуро", "цент"),
    "₽": Unit("рубль", "тиын"),
    "руб.": Unit("рубль", "тиын"),
    "°C": Unit("градус"),
    "°С": Unit("градус"),
    "°": Unit("градус"),
    "£": Unit("фунт стерлинг"),
    "¥": Unit("юань"),
    "₴": Unit("гривна"),
    "км/сағ": Unit("километр", before="сағатына"),
    "км/ч": Unit("километр", before="сағатына"),
    "м/с": Unit("метр", before="секундына"),
    "км/с": Unit("километр", before="секундына"),
    "Мбит/с": Unit("мегабит", before="секундына"),
    "Гбит/с": Unit("гигабит", before="секундына"),
    "км³": Unit("текше километр"),
    "см²": Unit("шаршы сантиметр"),
    "см³": Unit("текше сантиметр"),
    "км²": Unit("шаршы километр"),
    "м²": Unit("шаршы метр"),
    "м³": Unit("текше метр"),
    "км": Unit("километр"),
    "шақ.": Unit("шақырым"),
    "см": Unit("сантиметр"),
    "мм": Unit("миллиметр"),
    "м": Unit("метр"),
    "кг": Unit("килограмм"),
    "мг": Unit("миллиграмм"),
    "мкг": Unit("микрограмм"),
    "г": Unit("грамм"),
    "г.": Unit("грамм", kind="g"),
    "т": Unit("тонна"),
    "га": Unit("гектар"),
    "мл": Unit("миллилитр"),
    "л": Unit("литр"),
    "кВт·сағ": Unit("киловатт-сағат"),
    "кВт": Unit("киловатт"),
    "МВт": Unit("мегаватт"),
    "ГВт": Unit("гигаватт"),
    "Вт": Unit("ватт"),
    "Гц": Unit("герц"),
    "кГц": Unit("килогерц"),
    "МГц": Unit("мегагерц"),
    "ГГц": Unit("гигагерц"),
    "КБ": Unit("килобайт"),
    "МБ": Unit("мегабайт"),
    "ГБ": Unit("гигабайт"),
    "ТБ": Unit("терабайт"),
    "ккал": Unit("килокалория"),
    "сағ.": Unit("сағат"),
    "сағ": Unit("сағат"),
    "мин.": Unit("минут"),
    "мин": Unit("минут"),
    "сек.": Unit("секунд"),
    "сек": Unit("секунд"),
    "млн": Unit("миллион", scale=True),
    "млрд": Unit("миллиард", scale=True),
    "трлн": Unit("триллион", scale=True),
    "тыс.": Unit("мың", scale=True),
    "жж.": Unit("жылдары", kind="years"),
    "ж.ж.": Unit("жылдары", kind="years"),
    "ж.": Unit("жылы", kind="year"),
    "ғғ.": Unit("ғасырлар", kind="centuries"),
    "ғ.": Unit("ғасыр", kind="century"),
}
# Nouns borrowed from Russian that are normal in Kazakh after a number (5 минут, 3 рубль).
KK_LOAN_NOUNS: tuple[str, ...] = (
    "минут",
    "секунд",
    "метр",
    "километр",
    "градус",
    "процент",
    "доллар",
    "рубль",
    "евро",
    "миллион",
    "миллиард",
    "грамм",
    "тонна",
    "литр",
    "класс",
)


@dataclass(frozen=True)
class Abbreviation:
    """Expansion of an abbreviation; ``possessive``: ends in a 3rd-person possessive."""

    words: str
    possessive: bool = False


ABBREVIATIONS: dict[str, Abbreviation] = {
    "ҚР": Abbreviation("Қазақстан Республикасы", True),
    "БҰҰ": Abbreviation("Біріккен Ұлттар Ұйымы", True),
    "ТМД": Abbreviation("Тәуелсіз Мемлекеттер Достастығы", True),
    "АҚШ": Abbreviation("Америка Құрама Штаттары", True),
    "ЖОО": Abbreviation("жоғары оқу орны", True),
    "ЖШС": Abbreviation("жауапкершілігі шектеулі серіктестігі", True),
    "ҰБТ": Abbreviation("ұлттық бірыңғай тестілеу"),
    "ІІМ": Abbreviation("Ішкі істер министрлігі", True),
    "СІМ": Abbreviation("Сыртқы істер министрлігі", True),
    "ТЖМ": Abbreviation("Төтенше жағдайлар министрлігі", True),
    "ҰҚК": Abbreviation("Ұлттық қауіпсіздік комитеті", True),
    "ЖІӨ": Abbreviation("жалпы ішкі өнім"),
    "ЖИ": Abbreviation("жасанды интеллект"),
    "т.б.": Abbreviation("тағы басқа"),
    "т.с.с.": Abbreviation("тағы сол сияқты"),
    "б.з.б.": Abbreviation("біздің заманымызға дейін"),
    "б.з.": Abbreviation("біздің заманымыз"),
    "мыс.": Abbreviation("мысалы"),
    "проф.": Abbreviation("профессор"),
    "акад.": Abbreviation("академик"),
    "тел.": Abbreviation("телефон"),
    "млн": Abbreviation("миллион"),
    "млрд": Abbreviation("миллиард"),
    "трлн": Abbreviation("триллион"),
}
# After a place name: Алматы қ. -> Алматы қаласы.
PLACE_ABBREVIATIONS: dict[str, str] = {
    "қ.": "қаласы",
    "обл.": "облысы",
    "ауд.": "ауданы",
    "көш.": "көшесі",
    "даңғ.": "даңғылы",
    "ш.": "шағын ауданы",
}
ROMAN_NOUNS: tuple[str, ...] = (
    "ғасыр",
    "том",
    "тарау",
    "бөлім",
    "сынып",
    "съезд",
    "курс",
    "кезең",
    "дүниежүзілік",
    "халықаралық",
    "дәреже",
    "топ",
    "тоқсан",
    "жартыжылдық",
    "санат",
    "тур",
    "раунд",
    "бап",
)
# Kazakh names of consonants, for acronyms without vowels: ҚМГ -> қа эм гэ.
CONSONANT_NAMES: dict[str, str] = {
    pair[0]: pair[2:]
    for pair in (
        "б=бэ в=вэ г=гэ ғ=ға д=дэ ж=жэ з=зэ к=ка қ=қа л=эл м=эм н=эн ң=ың п=пэ р=эр с=эс т=тэ "
        "ф=эф х=ха һ=һа ц=цэ ч=че ш=ша щ=ща"
    ).split()
}

# --- affix chains after digits --------------------------------------------------------

_CASES: dict[str, str] = {
    **dict.fromkeys(("ға", "ге", "қа", "ке", "на", "не", "а", "е"), "dat"),
    **dict.fromkeys(("да", "де", "та", "те", "нда", "нде"), "loc"),
    **dict.fromkeys(("дан", "ден", "тан", "тен", "нан", "нен"), "abl"),
    **dict.fromkeys(("ның", "нің", "дың", "дің", "тың", "тің"), "gen"),
    **dict.fromkeys(("ны", "ні", "ды", "ді", "ты", "ті", "н"), "acc"),
    **dict.fromkeys(("мен", "бен", "пен"), "ins"),
}
_CASE_ALT = "|".join(sorted(_CASES, key=len, reverse=True))
CHAIN = re.compile(
    r"(?P<ord>ыншы|інші|ншы|нші|шы|ші)?"
    r"(?P<coll>еу|ау)?"
    r"(?P<pl>лар|лер|дар|дер|тар|тер)?"
    r"(?P<poss>сы|сі|ы|і)?"
    rf"(?P<case>{_CASE_ALT})?"
    r"(?P<sim>дай|дей|тай|тей)?"
    r"(?P<approx>даған|деген|таған|теген|лаған|леген)?"
)
# Russian endings after a hyphen: 5-го, 2000-е, 90-х.
RU_CHAIN = re.compile(r"го|ого|ему|ому|ой|ый|ий|й|х|ых|их|ти|ми|м|ым|им|ом|е|я|ю|ая|ое|ые|ья")


@dataclass(frozen=True)
class Chain:
    ordinal: bool
    collective: bool
    morphemes: tuple[str, ...]


def parse_chain(suffix: str) -> Chain | None:
    """Parse an affix chain written after a hyphen (``сінде`` -> poss3 + loc); ``None`` if
    the suffix is a word (``6-сынып``)."""
    match = CHAIN.fullmatch(suffix.lower())
    if match is None or not suffix:
        return None
    morphemes: list[str] = []
    if match["pl"]:
        morphemes.append("pl")
    if match["poss"]:
        morphemes.append("poss3")
    if match["case"]:
        morphemes.append(_CASES[match["case"]])
    if match["sim"]:
        morphemes.append("sim")
    if match["approx"]:
        morphemes.append("approx")
    return Chain(bool(match["ord"]), bool(match["coll"]), tuple(morphemes))


# --- helpers -------------------------------------------------------------------------

_NEXT_WORD = re.compile(rf"{_SPACE}+([{LETTERS}]+\.?)")


def _next_word(text: str, end: int) -> str:
    match = _NEXT_WORD.match(text, end)
    return match[1].lower() if match else ""


def _int(text: str) -> int:
    return int(re.sub(r"\D", "", text))


def _number_words(integer: str, *, long_as_digits: bool = True) -> str:
    """Cardinal reading of a digit string; leading zeros are read digit by digit.

    A number of 16+ digits is a code or an id unless something counts it: with
    ``long_as_digits=False`` (a unit, an affix or a word after it) it is read in words.
    """
    clean = re.sub(r"\D", "", integer)
    if len(clean) > 1 and clean.startswith("0"):
        return digits(clean)
    value = int(clean)
    if long_as_digits and value >= 10**15:
        return digits(clean)
    return cardinal(value)


def _is_month(word: str) -> bool:
    return any(word.startswith(month) for month in MONTHS)


def _apply_chain(said: str, chain: Chain, after_possessive: bool = False) -> str:
    return attach_all(said, list(chain.morphemes), after_possessive=after_possessive)


def _with_chain(said: str, suffix: str | None, after_possessive: bool = False) -> str:
    if not suffix:
        return said
    chain = parse_chain(suffix)
    if chain is None:
        return f"{said} {suffix}"
    if chain.ordinal and not said.endswith(("ншы", "нші")):
        said = attach(said, "ord")
    return _apply_chain(said, chain, after_possessive)


# --- matchers ------------------------------------------------------------------------

Handler = Callable[[re.Match[str], str], str | None]
MATCHERS: list[tuple[re.Pattern[str], Handler]] = []


def matcher(pattern: str) -> Callable[[Handler], Handler]:
    def register(handler: Handler) -> Handler:
        MATCHERS.append((re.compile(pattern), handler))
        return handler

    return register


def _phone_group(group: str) -> str:
    """A phone digit group like the Russian ``phones()``: leading zeros, then the number."""
    rest = group.lstrip("0")
    words = [ZERO] * (len(group) - len(rest))
    if rest:
        words.append(cardinal(int(rest)))
    return " ".join(words)


def _phone_groups(groups: list[str]) -> list[str]:
    """Split a trailing 4- or 7-digit group of a 10-digit +7/8 body into 2+2 / 3+2+2.

    Mirrors the Russian ``normalize.phone_groups`` (not imported: the Kazakh pack stays
    importable alone): ``8 701 123 4567`` -> ``…, қырық бес, алпыс жеті``.
    """
    out = list(groups)
    if not out or sum(len(g) for g in out) != 10:
        return out
    last = out.pop()
    if len(last) == 4:
        return [*out, last[:2], last[2:]]
    if len(last) == 7:
        return [*out, last[:3], last[3:5], last[5:]]
    return [*out, last]


# The formats of the Russian ``normalize.phones`` (one reading style for both languages):
# +7 701 123 45 67, 8 (701) 123-45-67, 87011234567, +7 7172 55-55-55, 8 (727) 2-50-50-50,
# and a local 250-50-50. Groups are separated by commas.
@matcher(
    r"(?<![\w+])(?P<lead>\+\d{1,3}|8)(?:"
    r"(?P<sep>[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2})"
    r"|(?P<grouped>[\s-]?\(\d{3,5}\)(?:[\s-]?\d{1,4}){2,5}|(?:[\s-]\d{1,5})(?:[\s-]\d{1,4}){2,5})"
    r"|(?P<compact>\d{10})"
    r")(?![\d-])"
    r"|(?<![\w.,:+-])(?P<local>\d{3}-\d{2}-\d{2})(?![\d-])"
)
def _phone(match: re.Match[str], text: str) -> str | None:
    if match["local"]:
        return ", ".join(_phone_group(g) for g in match["local"].split("-"))
    lead = match["lead"]
    if match["compact"] and lead not in ("+7", "8"):
        return None
    if match["grouped"]:
        if lead not in ("+7", "8") or len(re.sub(r"\D", "", match["grouped"])) != 10:
            return None
        if not re.search(r"[()-]", match[0]):
            return None
    body = match["sep"] or match["grouped"] or match["compact"]
    groups = re.findall(r"\d+", body)
    if len(groups) == 1:
        whole = groups[0]
        groups = [whole[:3], whole[3:6], whole[6:8], whole[8:]]
    elif lead in ("+7", "8"):
        groups = _phone_groups(groups)  # 8 701 123 4567: ..., қырық бес, алпыс жеті
    said = f"плюс {cardinal(int(lead[1:]))}" if lead.startswith("+") else cardinal(int(lead))
    return ", ".join([said, *(_phone_group(g) for g in groups)])


def _date_words(day: int, month: int, year: int, suffix: str | None) -> str | None:
    if not (1 <= day <= 31 and 1 <= month <= 12 and year):
        return None
    return _with_chain(f"{ordinal(year)} жылғы {ordinal(day)} {MONTHS[month - 1]}", suffix)


@matcher(rf"(?<![\d.])(?P<d>\d{{1,2}})\.(?P<m>\d{{1,2}})\.(?P<y>\d{{4}})(?![\d.]\d)(?:{_CHAIN})?")
def _date(match: re.Match[str], text: str) -> str | None:
    return _date_words(int(match["d"]), int(match["m"]), int(match["y"]), match["chain"])


@matcher(rf"(?<![\d/])(?P<d>\d{{1,2}})/(?P<m>\d{{1,2}})/(?P<y>\d{{4}})(?![\d/])(?:{_CHAIN})?")
def _slash_date(match: re.Match[str], text: str) -> str | None:
    return _date_words(int(match["d"]), int(match["m"]), int(match["y"]), match["chain"])


@matcher(rf"(?<![\d-])(?P<y>\d{{4}})-(?P<m>\d{{2}})-(?P<d>\d{{2}})(?![\d]|-\d)(?:{_CHAIN})?")
def _iso_date(match: re.Match[str], text: str) -> str | None:
    return _date_words(int(match["d"]), int(match["m"]), int(match["y"]), match["chain"])


@matcher(rf"(?<![\d.])(?P<d>\d{{2}})\.(?P<m>\d{{2}})\.(?P<y>\d{{2}})(?!\d|\.\d)(?:{_CHAIN})?")
def _short_date(match: re.Match[str], text: str) -> str | None:
    """``01.05.24``: the century is the closest one."""
    year = int(match["y"])
    full = year + (2000 if year < 50 else 1900)
    return _date_words(int(match["d"]), int(match["m"]), full, match["chain"])


@matcher(r"(?<![\d.,])\d+(?:\.\d+){2,}(?!\d|\.\d)")
def _dotted(match: re.Match[str], text: str) -> str:
    """``1.234.567`` is one number, ``2.10.1`` (a version, a section) is read by groups."""
    groups = match[0].split(".")
    if len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:]):
        return _number_words("".join(groups))
    return " нүкте ".join(_number_words(group) for group in groups)


_TIME = r"(?P<{h}>[01]?\d|2[0-3]):(?P<{m}>[0-5]\d)"


def _time_words(hours: str, minutes: str) -> str:
    said = cardinal(int(hours))
    if minutes == "00":
        return said
    if minutes.startswith("0"):
        return f"{said} {digits(minutes)}"
    return f"{said} {cardinal(int(minutes))}"


@matcher(rf"(?<![\d:])(?:{_TIME.format(h='h', m='m')})(?::(?P<s>[0-5]\d))?(?![\d:])(?:{_CHAIN})?")
def _time(match: re.Match[str], text: str) -> str:
    said = _time_words(match["h"], match["m"])
    if match["s"]:
        minutes = " нөл нөл" if match["m"] == "00" else ""
        said += f"{minutes} {_phone_group(match['s'])}"
    return _with_chain(said, match["chain"])


@matcher(
    rf"(?<![\d:]){_TIME.format(h='h1', m='m1')}\s*{_DASH}\s*{_TIME.format(h='h2', m='m2')}"
    r"(?![\d:])"
)
def _time_range(match: re.Match[str], text: str) -> str:
    start = attach(_time_words(match["h1"], match["m1"]), "abl")
    end = attach(_time_words(match["h2"], match["m2"]), "dat")
    if _next_word(text, match.end()) in ("дейін", "шейін"):
        return f"{start} {end}"
    return f"{start} {end} дейін"


@matcher(rf"(?<![\d:.,])(?P<a>\d{{1,2}}):(?P<b>\d{{1,2}})(?![\d:])(?:{_CHAIN})?")
def _score(match: re.Match[str], text: str) -> str:
    """``2:5`` that is not a time (``_time`` comes first): a score, read without a pause."""
    said = f"{cardinal(int(match['a']))} {cardinal(int(match['b']))}"
    return _with_chain(said, match["chain"])


@matcher(rf"(?<![\w/.,])(?:(?P<w>\d+){_SPACE})?(?P<n>\d+)/(?P<d>\d+)(?![\d/])(?:{_CHAIN})?")
def _fraction(match: re.Match[str], text: str) -> str | None:
    denominator = int(match["d"])
    if denominator == 0:
        return None
    numerator = int(match["n"])
    whole = int(match["w"]) if match["w"] else None
    if whole is None and (numerator, denominator) == (24, 7):
        return _with_chain(f"{cardinal(24)} {cardinal(7)}", match["chain"])
    if whole is None and numerator == denominator and numerator >= 10:  # 50/50 -> елуге елу
        said = f"{attach(cardinal(numerator), 'dat')} {cardinal(denominator)}"
        return _with_chain(said, match["chain"])
    return _with_chain(fraction(numerator, denominator, whole), match["chain"])


@matcher(r"(?<![\w])(?P<w>\d+)?(?P<f>[½¼¾])")
def _vulgar(match: re.Match[str], text: str) -> str:
    if match["f"] == "½":
        return f"{cardinal(int(match['w']))} {HALF}" if match["w"] else "жарты"
    part = "ширек" if match["f"] == "¼" else "төрттен үш"
    return f"{cardinal(int(match['w']))} {part}" if match["w"] else part


_UNIT_ALT = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
_NUMBER = (
    rf"(?P<sign>(?<![\w\d.,]){_DASH}(?=\d))?(?P<pre>[$€₽₸£¥₴])?(?<![\w.,])(?P<int>{_INT})"
    rf"(?:[.,](?P<dec>\d+))?"
    rf"(?:{_SPACE}?(?P<unit>{_UNIT_ALT})(?![{LETTERS}\w])"
    rf"(?:\.?{_SPACE}?(?P<money>[$€₽₸£¥₴](?!{_SPACE}?\d)|тг(?![{LETTERS}\w])))?)?"
    rf"(?:{_CHAIN})?"
)


def _read_number(match: re.Match[str], text: str) -> str:
    integer = match["int"]
    dec = match["dec"]
    unit_key = match["unit"] or match["pre"]
    unit = UNITS.get(unit_key) if unit_key else None
    # 5 млн ₸, $5 млн: the currency is said after the scale
    money = match["money"] or (match["pre"] if match["unit"] else None)
    suffix = match["chain"]
    nxt = _next_word(text, match.end())
    value = _int(integer)
    sign = "минус " if match.groupdict().get("sign") else ""
    # a unit, an affix or a word after the number counts something: long numbers in words
    counted = unit is not None or bool(suffix) or bool(nxt)
    words = _number_words(integer, long_as_digits=not counted)

    if unit is not None and unit.kind in ("year", "years", "century", "centuries"):
        said = ordinal(value)
        if unit.kind == "year":
            later = text[match.end() : match.end() + 40]
            follows_date = re.match(rf"{_SPACE}*(?:\d{{1,2}}{_SPACE}+)?[{LETTERS}]+", later)
            word = "жылы"
            if follows_date and _is_month(follows_date[0].split()[-1].lower()):
                word = "жылғы"
            return _with_chain(f"{said} {word}", suffix)
        return _with_chain(f"{said} {unit.word}", suffix)
    if unit is not None and unit.kind == "g" and len(integer) == 4:
        return _with_chain(f"{ordinal(value)} жылы", suffix)
    if unit is not None and unit.before:
        amount = words if dec is None else decimal(value, dec)
        return _with_chain(f"{unit.before} {sign}{amount} {unit.word}", suffix)

    if dec is not None:
        if unit is not None and unit.scale and dec == "5":
            said = f"{words} {HALF}"
        elif unit is not None and unit.subunit is not None:
            cents = int(dec.ljust(2, "0")[:2])
            said = f"{words} {unit.word}"
            if cents:
                said += f" {cardinal(cents)} {unit.subunit}"
            return sign + _with_chain(said, suffix)
        else:
            said = decimal(value, dec)
    elif suffix and parse_chain(suffix) is None and unit is None:
        # 6-сынып, 1990-жылдары: a hyphen before a noun marks an ordinal
        return f"{sign}{ordinal(value)} {suffix}"
    elif suffix and unit is None and (chain := parse_chain(suffix)) is not None:
        if chain.collective and value in (1, 2, 3, 4, 5, 6, 7):
            return sign + _apply_chain(collective(value), chain)
        said = ordinal(value) if chain.ordinal else words
        return sign + _apply_chain(said, chain)
    elif unit is None and ((len(integer) == 4 and nxt.startswith("жыл")) or _is_month(nxt)):
        said = ordinal(value)
    else:
        said = words
    if unit is not None:
        said = f"{said} {unit.word}"
    if money is not None:
        said = f"{said} {UNITS[money].word}"
    return sign + _with_chain(said, suffix)


@matcher(_NUMBER)
def _number(match: re.Match[str], text: str) -> str:
    return _read_number(match, text)


@matcher(
    rf"(?<![\w.,{re.escape('-–—−')}])(?P<a>{_INT}){_DASH}(?=\d)"
    + _NUMBER.replace("(?P<sign>", "(?P<sign_unused>")
)
def _range(match: re.Match[str], text: str) -> str:
    second = _read_number(match, text)
    nxt = _next_word(text, match.end())
    ordinal_context = (len(match["a"]) == 4 and nxt.startswith("жыл")) or (
        match["chain"] is not None and parse_chain(match["chain"]) is None
    )
    first_value = _int(match["a"])
    first = ordinal(first_value) if ordinal_context else _number_words(match["a"])
    return f"{first}-{second}"


def _roman_value(text: str) -> int | None:
    latin = text.translate(str.maketrans("ІХСМ", "IXCM"))
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    if not latin or any(ch not in values for ch in latin):
        return None
    total = 0
    for i, ch in enumerate(latin):
        value = values[ch]
        if i + 1 < len(latin) and values[latin[i + 1]] > value:
            total -= value
        else:
            total += value
    if total <= 0 or _to_roman(total) != latin:
        return None
    return total


def _to_roman(n: int) -> str:
    out = ""
    for value, symbol in (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        while n >= value:
            out += symbol
            n -= value
    return out


# "C санаты", "D тобы": a lone letter is a name, nobody means the 100th or the 500th
_LETTER_NAMES = frozenset("LCDMСМ")
_ROMAN_NOUN_ALT = "|".join(re.escape(n) for n in sorted(ROMAN_NOUNS, key=len, reverse=True))


@matcher(
    rf"(?<![\w])(?P<r>[IVXLCDMІХСМ]+)(?P<sp>{_SPACE}+)"
    rf"(?P<noun>ғғ\.|ғ\.|(?:{_ROMAN_NOUN_ALT})[{LETTERS}]*)"
)
def _roman(match: re.Match[str], text: str) -> str | None:
    """Roman numerals are ordinals before ғасыр/том/тарау/... (Latin or Cyrillic І Х С М)."""
    if match["r"] in _LETTER_NAMES:
        return None
    value = _roman_value(match["r"])
    if value is None:
        return None
    noun = match["noun"]
    unit = UNITS.get(noun)
    return f"{ordinal(value)} {unit.word if unit is not None else noun}"


@matcher(rf"(?<![\w])(?P<r>[IVXІХ]{{2,}}|[IVІ])(?={_SPACE}+[А-ЯӘҒҚҢӨҰҮҺІ][а-яәғқңөұүһі]{{2,}})")
def _roman_name(match: re.Match[str], text: str) -> str | None:
    """Before a capitalized name: ``II Елизавета`` -> екінші Елизавета."""
    value = _roman_value(match["r"])
    return None if value is None else ordinal(value)


_ABBR_ALT = "|".join(re.escape(a) for a in sorted(ABBREVIATIONS, key=len, reverse=True))


@matcher(rf"(?<![\w.])(?P<a>{_ABBR_ALT})(?![{LETTERS}\w])(?:{_CHAIN})?")
def _abbreviation(match: re.Match[str], text: str) -> str | None:
    entry = ABBREVIATIONS[match["a"]]
    suffix = match["chain"]
    if not suffix:
        return entry.words
    chain = parse_chain(suffix)
    if chain is None or chain.ordinal or chain.collective:
        return None
    return attach_all(entry.words, list(chain.morphemes), after_possessive=entry.possessive)


@matcher(rf"(?<=[»\"”] )АҚ(?![{LETTERS}\w])(?:{_CHAIN})?")
def _company(match: re.Match[str], text: str) -> str:
    """``«…» АҚ`` is a joint-stock company; elsewhere АҚ may be the word «ақ» in capitals."""
    chain = parse_chain(match["chain"]) if match["chain"] else None
    said = "акционерлік қоғамы"
    return attach_all(said, list(chain.morphemes), after_possessive=True) if chain else said


@matcher(
    rf"(?<![\w])(?P<a>[{''.join(CONSONANT_NAMES).upper()}]{{2,5}})(?![{LETTERS}\w])(?:{_CHAIN})?"
)
def _acronym(match: re.Match[str], text: str) -> str | None:
    """An acronym without vowels is read by letter names; Roman ``ХХ`` is not one."""
    if _roman_value(match["a"]) is not None:
        return None
    said = " ".join(CONSONANT_NAMES[letter] for letter in match["a"].lower())
    return _with_chain(said, match["chain"])


_PLACE_ALT = "|".join(re.escape(a) for a in sorted(PLACE_ABBREVIATIONS, key=len, reverse=True))


@matcher(
    rf"(?P<name>[А-ЯЁӘҒҚҢӨҰҮҺІ][{LETTERS}]*)(?P<sp>{_SPACE}+)(?P<a>{_PLACE_ALT})"
    rf"(?![{LETTERS}\w])(?:{_CHAIN})?"
)
def _place(match: re.Match[str], text: str) -> str:
    said = f"{match['name']} {PLACE_ABBREVIATIONS[match['a']]}"
    suffix = match["chain"]
    chain = parse_chain(suffix) if suffix else None
    if chain is not None:
        said = attach_all(said, list(chain.morphemes), after_possessive=True)
    return said


@matcher(rf"№+{_SPACE}?(?P<n>\d+)(?:{_CHAIN})?")
def _numero(match: re.Match[str], text: str) -> str:
    return _with_chain(f"нөмір {_number_words(match['n'])}", match["chain"])


@matcher(rf"§+(?:{_SPACE}?(?P<n>\d+)(?:{_CHAIN})?)?")
def _paragraph(match: re.Match[str], text: str) -> str:
    """``§ 5`` -> параграф бес; repeated signs (``§§``) are read once."""
    if match["n"] is None:
        return "параграф"
    return _with_chain(f"параграф {_number_words(match['n'])}", match["chain"])


@matcher(r"(?<=\s)&(?=\s)")
def _ampersand(match: re.Match[str], text: str) -> str:
    return "және"


# A bare "+" glued to letters is a stress mark (қаз+ақ) and is left alone. A sign before a
# number is "плюс" (+5 градус); "+" between numbers, or spaced between words, is addition.
@matcher(r"(?:(?<=[\s(\"«])|^)\+(?=\d)")
def _plus_sign(match: re.Match[str], text: str) -> str:
    return "плюс "


@matcher(r"(?<=[\d)])\s*\+\s*(?=[\d(])|(?<=\S)\s+\+\s+(?=\S)")
def _plus(match: re.Match[str], text: str) -> str:
    return " қосу "


@matcher(r"[~≈]\s?(?=\d)")
def _about(match: re.Match[str], text: str) -> str:
    return "шамамен "


@matcher(r"(?:≥|>=)\s?(?=\d)")
def _at_least(match: re.Match[str], text: str) -> str:
    return "кемінде "


@matcher(r"(?:≤|<=)\s?(?=\d)")
def _at_most(match: re.Match[str], text: str) -> str:
    return "ең көбі "


@matcher(r"±\s?(?=\d)")
def _plus_minus(match: re.Match[str], text: str) -> str:
    return "плюс-минус "


# Only next to a number: "хабаршысы = Вестник" in citations is a title separator, not "тең".
@matcher(r"(?<=[\d)])\s*=\s*(?=[\w(])|(?<=[\w)])\s*=\s*(?=\d)")
def _equals(match: re.Match[str], text: str) -> str:
    return " тең "


def _scan(text: str) -> str:
    """One pass: at the earliest match position the longest match wins."""
    out: list[str] = []
    pos = 0
    cache: list[re.Match[str] | None] = [None] * len(MATCHERS)
    searched = [-1] * len(MATCHERS)
    while pos < len(text):
        candidates: list[tuple[int, int, int, re.Match[str]]] = []
        for index, (pattern, _) in enumerate(MATCHERS):
            found = cache[index]
            if searched[index] < 0 or (found is not None and found.start() < pos):
                found = pattern.search(text, pos)
                cache[index] = found
                searched[index] = pos
            if found is not None and found.end() > found.start():
                candidates.append((found.start(), -(found.end() - found.start()), index, found))
        if not candidates:
            break
        start = min(c[0] for c in candidates)
        replaced = False
        for _, _, index, found in sorted(c for c in candidates if c[0] == start):
            said = MATCHERS[index][1](found, text)
            if said is not None:
                out.append(text[pos:start])
                out.append(said)
                pos = found.end()
                replaced = True
                break
        if not replaced:
            out.append(text[pos : start + 1])
            pos = start + 1
        for index in range(len(cache)):
            found = cache[index]
            if found is not None and found.start() < pos:
                searched[index] = -1
    out.append(text[pos:])
    return "".join(out)


# --- Russian numbers inside Kazakh text ------------------------------------------------

RU_PREPOSITIONS: frozenset[str] = frozenset(
    "в во на с со до к ко по об при через после около из за для от о".split()
)
_RU_WINDOW = re.compile(
    rf"(?:(?<![\w])(?P<prep>[{LETTERS}]+){_SPACE}+)?(?P<num>(?<![\w.,]){_INT}(?:[.,]\d+)?)"
    rf"(?:-(?P<chain>[а-яё]+))?(?:{_SPACE}+(?P<next>[{LETTERS}]+))?"
)


_UNIT_WORDS: frozenset[str] = frozenset(
    key.lower().rstrip(".") for key in (*UNITS, *ABBREVIATIONS) if key[:1].isalpha()
)


def _russian_context(match: re.Match[str]) -> bool:
    prep = (match["prep"] or "").lower()
    chain = match["chain"]
    nxt = (match["next"] or "").lower()
    if chain:
        # bare -е is Russian (2000-е); the Kazakh dative -е exists only after a possessive
        return chain == "е" or (bool(RU_CHAIN.fullmatch(chain)) and parse_chain(chain) is None)
    if nxt and (nxt.startswith(KK_LOAN_NOUNS) or nxt in _UNIT_WORDS):
        return False
    next_language = word_language(nxt) if nxt else None
    if prep in RU_PREPOSITIONS and next_language != "kk":
        return True
    return next_language == "ru"


def russian_numbers(text: str) -> str:
    """Hand numbers in a Russian context to the Russian normalizer (`в 2023 году`)."""
    if not re.search(r"\d", text):
        return text
    from ..ru.normalizer.normalize import rules as ru_rules  # lazy: kk stays importable alone

    def fix(match: re.Match[str]) -> str:
        if not _russian_context(match):
            return match[0]
        return ru_rules(match[0])

    return _RU_WINDOW.sub(fix, text)


# --- Latin-2021 ----------------------------------------------------------------------

_SENTENCE = re.compile(r"[^.!?…]+[.!?…]*")
_LATIN_TOKEN = re.compile(r"[A-Za-zÀ-ɏİı]+")


def kk_latin(text: str) -> str:
    """Convert sentences written in Kazakh Latin-2021 to Cyrillic."""
    if not _LATIN_TOKEN.search(text):
        return text

    def sentence(match: re.Match[str]) -> str:
        part = match[0]
        tokens = _LATIN_TOKEN.findall(part)
        strong = any(is_kk_latin(t) for t in tokens)
        common = sum(t.lower() in KK_LATIN_WORDS for t in tokens)
        if not strong and common < 2:
            return part

        def word(token: re.Match[str]) -> str:
            value = token[0]
            if len(value) > 1 and value.isupper() and not is_kk_latin(value):
                return value  # acronym: left to the Latin/acronym reader
            if any(ch.isupper() for ch in value[1:]) and not value.isupper():
                return value  # CamelCase brand
            return latin_to_cyrillic(value)

        return _LATIN_TOKEN.sub(word, part)

    return _SENTENCE.sub(sentence, text)


_DIGITS_LEFT = re.compile(r"-?(\d+)")


def _leftovers(text: str) -> str:
    """Digits no matcher took (``А4``, ``Ту-154``): spoken rather than dropped."""
    return _DIGITS_LEFT.sub(lambda match: f" {_number_words(match[1])} ", text)


def normalize(text: str) -> str:
    """Normalize written Kazakh (Cyrillic or Latin-2021) into spoken Cyrillic words."""
    text = fold_homoglyphs(unicodedata.normalize("NFC", text))
    text = kk_latin(text)
    text = russian_numbers(text)
    return _leftovers(_scan(text))
