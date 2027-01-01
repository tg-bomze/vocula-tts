"""Abbreviations, address abbreviations, acronyms, Greek letters and remaining symbols."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from .clean import GREEK
from .context import at_sentence_end, preposition_before
from .grammar import governed
from .nouns import NOUNS
from .tables import (
    ABBREVIATIONS,
    ACRONYM_WORDS,
    GREEK_LETTERS,
    LETTER,
    LETTERS,
    LOCATIVE_PREPOSITIONS,
    OHMS,
    PLACES,
    SENTENCE_FINAL,
    SYMBOLS,
    UPPER,
    VOWELS,
)

_DIGIT_RIGHT_BEFORE = re.compile(r"\d\s?$")  # «75 см.» is a unit, not «смотри»
_DIGIT_BEFORE = re.compile(r"\d\s*$")  # «5 ч. 30 мин.» is a unit, not «часть»

# --- abbreviations -----------------------------------------------------------------------------


def _abbreviation_rules() -> tuple[tuple[re.Pattern[str], str], ...]:
    rules = []
    for pattern, long in ABBREVIATIONS:
        title = pattern[:1].upper() + pattern[1:]  # «См. рис. 3», «Т.е.»
        rules.append((re.compile(rf"(?<![\w.])(?:{pattern}|{title})"), long))
    return tuple(rules)


_ABBREVIATION_RULES = _abbreviation_rules()


def _expander(long: str) -> Callable[[re.Match[str]], str]:
    final = long in SENTENCE_FINAL

    def expand(match: re.Match[str]) -> str:
        text, start, end = match.string, match.start(), match.end()
        if _DIGIT_RIGHT_BEFORE.search(text[:start]):
            return match[0]
        out = long
        if final and at_sentence_end(text, end):
            out += "."
        if match[0][0] in "№§" and text[end : end + 1].isalnum():  # №5 → номер 5
            out += " "
        return out

    return expand


def abbreviations(text: str) -> str:
    """Common abbreviations: «т.е.», «и т.д.», «проф.», «им.», «г-н», «№», «§»."""
    for pattern, long in _ABBREVIATION_RULES:
        text = pattern.sub(_expander(long), text)
    return text


# --- addresses and documents --------------------------------------------------------------------

_FOLLOWED_BY = {"name": rf"(?=\s*[{UPPER}])", "number": r"(?=\s*\d)", "any": r"(?=\s*\S)"}
_PLACE_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![\w.-]){pattern}{_FOLLOWED_BY[follows]}"), lemma)
    for pattern, lemma, follows in PLACES
)


def _placer(lemma: str) -> Callable[[re.Match[str]], str]:
    noun = NOUNS[lemma]

    def place(match: re.Match[str]) -> str:
        text, start = match.string, match.start()
        if _DIGIT_BEFORE.search(text[:start]):
            return match[0]
        case = governed(preposition_before(text, start), LOCATIVE_PREPOSITIONS)[0]
        return noun.form(False, case, True)

    return place


def places(text: str) -> str:
    """«г. Москва», «на ул. Ленина», «д. 5, кв. 12», «рис. 3»."""
    for pattern, lemma in _PLACE_RULES:
        text = pattern.sub(_placer(lemma), text)
    return text


# --- Russian acronyms -------------------------------------------------------------------------

_ACRONYM = re.compile(rf"(?<![\w+])(?P<a>[{UPPER}]{{2,}})(?P<s>[а-яё]+)?(?![\w+])")
_CAPS_BEFORE = re.compile(rf"(?<![\w+])([{UPPER}]+)\s+$")
_CAPS_AFTER = re.compile(rf"\s+([{UPPER}]+)(?![\w+])")
_CONSONANT_TRIPLE = re.compile(rf"[^{VOWELS}]{{3}}")


def _pronounceable(token: str) -> bool:
    """Acronym is read as a word: enough vowels and no three consonants in a row."""
    vowels = sum(char in VOWELS for char in token)
    if len(token) >= 5:
        return vowels / len(token) >= 0.25
    return len(token) == 4 and vowels > 0 and _CONSONANT_TRIPLE.search(token) is None


def _shouted_word(found: re.Match[str] | None) -> bool:
    return found is not None and _pronounceable(found[1]) and found[1].lower() not in ACRONYM_WORDS


def _acronym(match: re.Match[str]) -> str:
    token, suffix = match["a"], match["s"] or ""
    key = token.lower()
    text = match.string
    shouting = _shouted_word(_CAPS_BEFORE.search(text[: match.start()])) or _shouted_word(
        _CAPS_AFTER.match(text[match.end() :])
    )
    if key in ACRONYM_WORDS or _pronounceable(token) or (shouting and not suffix):
        return key + suffix  # МИД, ЭТО ОЧЕНЬ ВАЖНО
    spelled = " ".join(LETTERS[char] for char in key)
    return f"{spelled} {suffix}" if suffix else spelled


def acronyms(text: str) -> str:
    """Acronyms letter by letter («ФСБ» → «эф эс бэ») or as a word («МИД», all caps)."""
    return _ACRONYM.sub(_acronym, text)


# --- Greek letters ------------------------------------------------------------------------------

_MICRO_UNIT = re.compile(r"(?<=\d)(\s?)[µμ]([мmгg])(?![^\W\d_])")
_CYRILLIC_UNITS = {"m": "м", "g": "г"}
_OHM = re.compile(rf"(?<=\d)\s?([{''.join(OHMS)}]?)Ω(?![^\W\d_])")
# One or two letters: a longer run is a Greek word, and a letter glued to a Russian one is a typo.
_GREEK_RUN = re.compile(rf"(?<![{GREEK}{LETTER}])[{GREEK}]{{1,2}}(?![{GREEK}{LETTER}])")


def greek_units(text: str) -> str:
    """Units written with a Greek letter: ``5 µm`` → «5 мкм», ``5 кΩ`` → «5 килоом»."""
    text = _MICRO_UNIT.sub(lambda m: f"{m[1]}мк{_CYRILLIC_UNITS.get(m[2], m[2])}", text)
    return _OHM.sub(lambda m: f" {OHMS[m[1]]}", text)


def _greek_names(match: re.Match[str]) -> str:
    text, start, end = match.string, match.start(), match.end()
    letters = unicodedata.normalize("NFKC", match[0]).lower()  # ϕ → φ, µ → μ
    if any(letter not in GREEK_LETTERS for letter in letters):
        return match[0]
    before = " " if text[:start][-1:].isalnum() else ""
    after = " " if text[end : end + 1].isalnum() else ""  # ΔT → дельта T
    return before + " ".join(GREEK_LETTERS[letter] for letter in letters) + after


def greek(text: str) -> str:
    """Greek letters by name: «α-частица» → «альфа-частица», ``2π`` → «два пи»."""
    return _GREEK_RUN.sub(_greek_names, text)


# --- remaining symbols --------------------------------------------------------------------------

_SPOKEN_SIGN = re.compile(
    rf"(?P<stress>\+(?=[{VOWELS}])|\x00)|(?P<sign>[{re.escape(''.join(SYMBOLS))}])"
)


def _spoken_sign(match: re.Match[str]) -> str:
    if match["stress"]:  # a stress "+" stays; NUL in the text is also read as "+"
        return "+"
    return SYMBOLS[match["sign"]]


def symbols(text: str) -> str:
    """Symbols as words (``&`` → «и», ``@`` → «собака»), except "+" before a vowel (stress)."""
    return _SPOKEN_SIGN.sub(_spoken_sign, text)
