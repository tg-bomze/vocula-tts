"""Dates, times, money, units, links and abbreviations in words for rule-based languages."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, partial

from ..base import opening
from .text import digit_words, fraction_words, integer_words, spell_numbers

Rule = tuple[str, Callable[[re.Match[str]], "str | None"]]

_SPACE = "[ \u00a0\u202f]"
_SPACES = frozenset(" \u00a0\u202f")
_LINK = re.compile(r"(?<![\w@])(?:https?://|www\.)[^\s<>\"()]+", re.IGNORECASE)
_EMAIL = re.compile(r"(?<![\w.@-])[A-Za-z0-9_][\w.-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_SCHEME = re.compile(r"^https?://", re.IGNORECASE)
_AFTER_PATH = re.compile(r"[?#].*$")  # query and anchor: nobody dictates them
_SENTENCE_MARKS = ".,!?;:…"
_PHONE = re.compile(
    r"(?<![\w+])\+\d{1,3}(?:[ \u00a0(.-]{1,2}\d{1,4}\)?){2,6}(?!\d)|(?<!\w)\+\d{10,15}\b"
)
_ISO_DATE = re.compile(r"(?<![\d-])(?P<y>\d{4})-(?P<m>\d\d)-(?P<d>\d\d)(?![\d]|-\d)")
_DATE = re.compile(
    r"(?<![\d./])(?P<a>\d{1,2})(?P<sep>[./])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4})(?![\d/])"
)
_RANGE = re.compile(
    r"(?<![\w.,:/-])(?P<a>\d{1,6}(?:[.,]\d{1,2})?)(?P<dash>[-–])(?P<b>\d{1,6}(?:[.,]\d{1,2})?)"
    r"(?![\d/:]|[-–.,]\d)"
)
_DOTTED = re.compile(r"(?<![\d.,])\d+(?:\.\d+){2,}(?!\d|\.\d)")
_CAPITALS = re.compile(r"(?<![\w.])[^\W\d_]{1,5}(?!\w)")
_INITIAL = re.compile(r"(?<![\w.])(?P<letter>[^\W\d_])\.(?=\s+(?P<next>[^\W\d_]))")
_ROMAN = frozenset("IVX")
_DOTTED_CAPITALS = re.compile(r"(?<![\w.])[^\W\d_](?:\.[^\W\d_])+(?:\.(?!\w)|(?![\w.]))")


@dataclass(frozen=True)
class Noun:
    """A counted noun: its forms in the order of ``Written.form`` and its gender."""

    forms: tuple[str, ...]
    gender: str = ""


def nouns(table: Mapping[str, str]) -> dict[str, Noun]:
    """``{"kg": "m:kilo|kilos"}`` → nouns: the gender before ":", the forms between "|"."""
    out: dict[str, Noun] = {}
    for key, value in table.items():
        gender, _, forms = value.rpartition(":")
        out[key] = Noun(tuple(forms.split("|")), gender)
    return out


def words_of(gender: str, words: str) -> dict[str, Noun]:
    """Nouns written out after a number, said as written: only the numeral agrees with them."""
    return {word: Noun((word,), gender) for word in words.split()}


def letter_names(table: str) -> dict[str, str]:
    """``"b=bee c=see w=double_u"`` → letter names ("_" is a space)."""
    pairs = (pair.split("=") for pair in table.split())
    return {letter: name.replace("_", " ") for letter, name in pairs}


def capitalized(table: Mapping[str, str]) -> dict[str, str]:
    """The table with the capitalized spelling of every key (z.B. — Z.B.)."""
    return {**{key[:1].upper() + key[1:]: said for key, said in table.items()}, **table}


def one_other(number: int, fraction: bool) -> int:
    """Forms ``one|other``; a single form serves every number."""
    return 0 if number == 1 and not fraction else 1


def below_two(number: int, fraction: bool) -> int:
    """Forms ``one|other`` where 0 and 1,5 take the first (French)."""
    return 0 if number < 2 else 1


def one_few_many(number: int, fraction: bool) -> int:
    """Forms ``one|few|many|fraction`` of Ukrainian and Belarusian."""
    if fraction:
        return 3
    if number % 10 == 1 and number % 100 != 11:
        return 0
    return 1 if 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14 else 2


def roman(value: str) -> int | None:
    """A Roman numeral as a number; ``None`` if it is not written canonically."""
    number, rest = 0, value
    for amount, letters in (
        *((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L")),
        *((40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")),
    ):
        count = 0
        while rest.startswith(letters) and count < (3 if len(letters) == 1 else 1):
            number += amount
            rest = rest[len(letters) :]
            count += 1
    return number if number and not rest else None


def _any(keys: Mapping[str, object] | tuple[str, ...]) -> str:
    """Regex alternatives, the longest first; an empty table matches nothing."""
    return "|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True)) or r"(?!)"


@dataclass(frozen=True, eq=False)
class Written:
    """What a language says for the written signs; ``speak`` applies it to a text.

    Every table is optional: a sign without an entry is left to ``spell_numbers`` and cleanup.
    """

    cardinal: Callable[[int], str]
    point: str  # 3,5
    minus: str
    percent: str
    plus: str = ""
    to: str = ""  # between the ends of a range (5–10); "" — a pause
    group: str = " \u00a0\u202f."
    decimal: str = ",."
    fraction_by_digit: bool = False  # 3.14 → point one four
    fraction: Callable[[str], str] | None = None  # digits after the point → words with the point
    percent_first: bool = False  # %25 → yüzde yirmi beş
    form: Callable[[int, bool], int] = one_other
    agree: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    units: Mapping[str, Noun] = field(default_factory=dict)
    scales: Mapping[str, Noun] = field(default_factory=dict)  # mln, Mio.
    of: Callable[[str], str] = lambda word: word  # noun after a scale: millions d'euros
    currencies: Mapping[str, Noun] = field(default_factory=dict)
    cents: Mapping[str, Noun] = field(default_factory=dict)
    and_cents: str = " "
    say_cents: bool = True  # False: fünf Euro neunundneunzig
    date: Callable[[int, int, int], str] | None = None  # day, month, year
    month_first: bool = False  # 12/31/2024
    clock: Callable[[int, int], str] | None = None
    clock_words: tuple[str, ...] = ()  # said by ``clock`` and dropped after the digits: Uhr
    abbreviations: Mapping[str, str] = field(default_factory=dict)
    numbered: Mapping[str, str] = field(default_factory=dict)  # only before a number: No. 5
    symbols: Mapping[str, str] = field(default_factory=dict)  # & @ + = . / - _ in words
    letters: Mapping[str, str] = field(default_factory=dict)  # names of letters
    vowels: str = "aeiouy"
    spelled: tuple[str, ...] = ()  # acronyms with vowels read by letters: USA
    single_letters: bool = False  # vitamin C; not where a consonant is a word (z, w, в)
    rules: tuple[Rule, ...] = ()  # the language's own patterns, before the numbers
    openers: tuple[str, ...] = ()  # words that open a sentence: U.S. The, vitamin C. It

    # --- numbers with something after them ---

    @cached_property
    def _amount(self) -> re.Pattern[str]:
        money, units = _any(self.currencies), _any({**self.units, **self.currencies})
        groups, decimal = re.escape(self.group), re.escape(self.decimal)
        return re.compile(
            rf"(?<!\w)(?<!\d[.,])(?P<minus>(?<!\S)[-−](?=[^\s\w]?\d))?(?:(?P<pre>{money}){_SPACE}?)?"
            rf"(?P<int>\d{{1,3}}(?:[{groups}]\d{{3}})+(?!\d)|\d+)(?:[{decimal}](?P<frac>\d+))?"
            rf"(?:{_SPACE}?(?P<scale>{_any(self.scales)})(?!\w))?"
            rf"(?:{_SPACE}?(?P<unit>{units})(?!\w))?"
        )

    def number(self, value: str, frac: str | None = None, gender: str = "") -> str:
        """Digits (and digits after the point) in words, agreeing with a noun's gender."""
        whole = integer_words(value, self.cardinal)
        if frac:
            return f"{whole} {self._fraction(frac)}"
        for pattern, said in self.agree.get(gender, ()):
            whole = re.sub(pattern, said, whole)
        return whole

    def _fraction(self, frac: str) -> str:
        if self.fraction is not None:
            return self.fraction(frac)
        if self.fraction_by_digit:
            return f"{self.point} {digit_words(frac, self.cardinal)}"
        return f"{self.point} {fraction_words(frac, self.cardinal)}"

    def counted(self, value: int, noun: Noun, frac: str | None = None) -> str:
        """A number with a noun: ``counted(5, km)`` → «five kilometers»."""
        form = noun.forms[min(self.form(value, bool(frac)), len(noun.forms) - 1)]
        return f"{self.number(str(value), frac, noun.gender)} {form}"

    def _say_amount(self, match: re.Match[str]) -> str:
        said = (
            self._amount_words(match) if match["pre"] or match["scale"] or match["unit"] else None
        )
        if said is None:
            return match[0]
        return f"{said}{_full_stop(match)}"

    def _amount_words(self, match: re.Match[str]) -> str | None:
        pre, scale, unit = match["pre"], match["scale"], match["unit"]
        value, frac = int(re.sub(r"\D", "", match["int"])), match["frac"]
        if value >= 10**15:
            return None
        # $5 a day: the sign before the number wins, what follows is said as written
        name = unit if unit in self.currencies else pre
        noun = self.currencies[name] if name else self.units[unit] if unit else None
        head = f" {self.minus} " if match["minus"] else " "
        tail = ""
        if pre and unit and name != pre:
            head += f"{self.currencies[pre].forms[-1]} "
        elif pre and unit in self.units:
            tail = f" {self.units[unit].forms[0]}"
        if scale:
            said = self.counted(value, self.scales[scale], frac)
            if noun is not None:
                said += f" {self.of(noun.forms[min(self.form(10**6, False), len(noun.forms) - 1)])}"
            return f"{head}{said}{tail} "
        if noun is None:
            return None
        if frac and len(frac) == 2 and name in self.cents:
            return f"{head}{self._with_cents(value, int(frac), noun, self.cents[name])}{tail} "
        if unit == "%" and self.percent_first:
            return f"{head}{self.percent} {self.number(str(value), frac)} "
        return f"{head}{self.counted(value, noun, frac)}{tail} "

    def _with_cents(self, value: int, small: int, noun: Noun, cent: Noun) -> str:
        if not small:
            return self.counted(value, noun)
        cents = self.counted(small, cent)
        if not value:
            return cents
        if not self.say_cents:
            cents = self.number(str(small))
        return f"{self.counted(value, noun)}{self.and_cents}{cents}"

    # --- dates, time, phones ---

    def _say_iso_date(self, match: re.Match[str]) -> str:
        return self._say_date(match, int(match["d"]), int(match["m"]), int(match["y"]))

    def _say_written_date(self, match: re.Match[str]) -> str:
        day, month = int(match["a"]), int(match["b"])
        if self.month_first and match["sep"] == "/" and day <= 12:
            day, month = month, day
        return self._say_date(match, day, month, int(match["y"]))

    def _say_date(self, match: re.Match[str], day: int, month: int, year: int) -> str:
        if self.date is None or not (1 <= day <= 31 and 1 <= month <= 12 and year):
            return match[0]
        return f" {self.date(day, month, year)} "

    @cached_property
    def _time(self) -> re.Pattern[str]:
        return re.compile(
            r"(?<![\w:.,])(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d))?(?![\d:])"
            rf"(?:{_SPACE}?(?:{_any(self.clock_words)})(?!\w))?"
        )

    def _say_time(self, match: re.Match[str]) -> str:
        assert self.clock is not None
        said = self.clock(int(match["h"]), int(match["m"]))
        return f" {said} {self.cardinal(int(match['s']))} " if match["s"] else f" {said} "

    def _say_phone(self, match: re.Match[str]) -> str:
        groups = re.findall(r"\d+", match[0])
        if len("".join(groups)) < 9:
            return match[0]
        return f" {self.plus} {', '.join(digit_words(group, self.cardinal) for group in groups)} "

    def _say_range(self, match: re.Match[str]) -> str:
        low, high = (float(match[name].replace(",", ".")) for name in ("a", "b"))
        near = high < 100 or len(match["a"]) == len(match["b"]) or high <= 2 * low
        if match["dash"] == "-" and not near:  # 555-1234
            return match[0]
        joint = f" {self.to} " if self.to and low < high else " — "
        return f"{match['a']}{joint}{match['b']}"

    def _say_dotted(self, match: re.Match[str]) -> str:
        """``2.10.1`` is a version, ``1.234.567`` one number (if the point groups digits)."""
        groups = match[0].split(".")
        grouped = len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        if "." in self.group and grouped:
            return match[0]
        dot = self.symbols.get(".", self.point)
        return f" {dot} ".join(integer_words(group, self.cardinal) for group in groups)

    # --- abbreviations, letters, signs ---

    @cached_property
    def _short(self) -> re.Pattern[str]:
        return re.compile(rf"(?<![\w.])(?:{_any(self.abbreviations)})(?!\w)")

    @cached_property
    def _short_numbered(self) -> re.Pattern[str]:
        return re.compile(rf"(?<![\w.])(?<!\d )(?P<key>{_any(self.numbered)}){_SPACE}?(?=\d)")

    @cached_property
    def _signs(self) -> re.Pattern[str]:
        """Signs of arithmetic and thresholds next to a number, and a separate "&"."""
        near = {sign: said for sign, said in self.symbols.items() if sign in "+=×÷±≈~≤≥<>§№#"}
        both = "&" if "&" in self.symbols else ""
        found = rf"(?P<sign>{_any(near)}){_SPACE}?(?=\d)"
        return re.compile(rf"{found}|(?P<amp>[{both}])" if both else found)

    def _say_sign(self, match: re.Match[str]) -> str:
        return f" {self.symbols[match[0].strip()]} "

    def _beside_number(self, match: re.Match[str], written: str) -> bool:
        """The match starts with a unit after a number (16 GB, 20 °C) or a currency before one
        (CHF 50): the number step reads it."""
        text, start = match.string, match.start()
        if text[start - 1 : start] == "°":
            return f"°{written}" in self.units
        before = start - (text[start - 1 : start] in _SPACES)
        if text[max(before - 1, 0) : before].isdigit():
            return written in self.units or written in self.currencies or written in self.scales
        after = start + len(written)
        after += text[after : after + 1] in _SPACES
        return written in self.currencies and text[after : after + 1].isdigit()

    def _say_short(self, match: re.Match[str]) -> str:
        if self._beside_number(match, match[0]):
            return match[0]
        return self.abbreviations[match[0]] + _full_stop(match)

    def _spell(self, letters: str) -> str | None:
        names = [self.letters.get(char.lower()) for char in letters]
        return None if None in names else " ".join(name for name in names if name)

    def _say_capitals(self, match: re.Match[str]) -> str:
        """``DVD``: capitals without a vowel, or an acronym of ``spelled``; ``XIV`` — a number."""
        written = match[0]
        if not written.isupper() or (len(written) == 1 and not self.single_letters):
            return written
        if self._beside_number(match, written):
            return written
        number = roman(written) if len(written) > 1 and _ROMAN.issuperset(written) else None
        if number is not None:
            return self.cardinal(number)
        if written not in self.spelled and any(c in self.vowels for c in written.lower()):
            return written
        return self._spell(written) or written

    def _say_dotted_capitals(self, match: re.Match[str]) -> str:
        """``U.S.A.``: letters with periods; the last one stays at the end of the text."""
        written = match[0]
        said = self._spell(written.replace(".", "")) if written.isupper() else None
        return written if said is None else said + self._full_stop(match)

    def _say_initial(self, match: re.Match[str]) -> str:
        """``J. Smith``: a letter name without a pause."""
        if self._beside_number(match, match["letter"]):
            return match[0]
        said = self._spell(match["letter"]) if match["letter"].isupper() else None
        if said is None or not match["next"].isupper():
            return match[0]
        # "vitamin C. It is": the letter ends the sentence; not in "A. The first option"
        before = match.string[max(match.start() - 2, 0) : match.start()]
        after_word = before[:1].isalnum() and before[1:] == " "
        return f"{said}." if after_word and self._opens(match) else said

    @cached_property
    def _opening(self) -> re.Pattern[str]:
        return re.compile(rf"\s+[\"(]?{opening(self.openers, True)}")

    def _opens(self, match: re.Match[str]) -> bool:
        """A word that opens a sentence follows the match."""
        return self._opening.match(match.string, match.end()) is not None

    def _full_stop(self, match: re.Match[str]) -> str:
        """The period of an abbreviation that also ends the text or the sentence."""
        ends = match[0].endswith(".") and self._opens(match)
        return "." if ends else _full_stop(match)

    def _apply(self, said: Callable[[re.Match[str]], str | None], match: re.Match[str]) -> str:
        words = said(match)
        return match[0] if words is None else words + self._full_stop(match)

    def _dictate(self, written: str) -> str:
        said = (
            f" {self.symbols[c]} " if c in "./@-_" and c in self.symbols else c for c in written
        )
        return "".join(said).strip()

    def _say_link(self, match: re.Match[str]) -> str:
        written = match[0].rstrip(_SENTENCE_MARKS)
        address = _AFTER_PATH.sub("", _SCHEME.sub("", written)).strip("/")
        if address.lower().startswith("www."):
            address = address[4:]
        return self._dictate(address) + match[0][len(written) :]

    @cached_property
    def _rules(self) -> tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str | None]], ...]:
        return tuple((re.compile(pattern), said) for pattern, said in self.rules)

    def _marks(self, text: str) -> str:
        """Links, the language's own patterns, abbreviations and acronyms."""
        text = _EMAIL.sub(lambda match: self._dictate(match[0]), _LINK.sub(self._say_link, text))
        for pattern, said in self._rules:
            text = pattern.sub(partial(self._apply, said), text)
        text = self._short_numbered.sub(lambda match: f"{self.numbered[match['key']]} ", text)
        text = self._short.sub(self._say_short, text)
        # a sentence in capitals is ordinary words
        if self.letters and (any(map(str.islower, text)) or len(text.split()) == 1):
            text = _DOTTED_CAPITALS.sub(self._say_dotted_capitals, text)
            text = _INITIAL.sub(self._say_initial, text)
            text = _CAPITALS.sub(self._say_capitals, text)
        return text

    def speak(self, text: str) -> str:
        """The text with numbers, signs and abbreviations in words."""
        text = self._marks(text)
        if any(char.isdigit() for char in text):
            if self.plus:
                text = _PHONE.sub(self._say_phone, text)
            text = _ISO_DATE.sub(self._say_iso_date, text)
            text = _DATE.sub(self._say_written_date, text)
            if self.clock is not None:
                text = self._time.sub(self._say_time, text)
            text = _DOTTED.sub(self._say_dotted, text)
            text = self._signs.sub(self._say_sign, text)
            text = _RANGE.sub(self._say_range, text)
            text = self._amount.sub(self._say_amount, text)
        else:
            text = self._signs.sub(self._say_sign, text)
        return spell_numbers(
            text,
            self.cardinal,
            point=self.point,
            minus=self.minus,
            percent=self.percent,
            group=self.group,
            decimal=self.decimal,
            fraction=self._fraction,
        )


def _full_stop(match: re.Match[str]) -> str:
    """The period of an abbreviation that is also the end of the text."""
    ends = match[0].endswith(".") and not match.string[match.end() :].strip("\"' )")
    return "." if ends else ""
