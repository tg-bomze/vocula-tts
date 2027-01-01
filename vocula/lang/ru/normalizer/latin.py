"""Latin script: look-alike letters in Russian words, acronyms and transliteration."""

from __future__ import annotations

import re
from collections.abc import Callable

from .clean import KK_LATIN, strip_diacritics
from .tables import (
    LATIN_LETTERS,
    LATIN_SPELLING_LENGTHS,
    LATIN_SPELLINGS,
    LATIN_WORDS,
    LETTER,
    SPELLED,
)

# --- look-alike letters ------------------------------------------------------------------------

_LOOKALIKES = str.maketrans("ABCEHKMOPTXaceopxy", "АВСЕНКМОРТХасеорху")
_LOOKALIKE_SET = frozenset("ABCEHKMOPTXaceopxy")
_MIXED_TOKEN = re.compile(rf"[{LETTER}A-Za-z0-9+]+")
_CYRILLIC = re.compile(rf"[{LETTER}]")
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_CAPS_PREFIX = re.compile(r"^[A-Z]{2,}")  # ITшник, PCшник: a Latin acronym


def _fix_lookalikes(match: re.Match[str]) -> str:
    token = match[0]
    if (
        any(char.isdigit() for char in token)
        or _CYRILLIC.search(token) is None
        or _ASCII_LETTER.search(token) is None
        or _CAPS_PREFIX.match(token)
    ):
        return token
    latin = (char for char in token if "A" <= char <= "Z" or "a" <= char <= "z")
    if all(char in _LOOKALIKE_SET for char in latin):
        return token.translate(_LOOKALIKES)
    return token


def homoglyphs(text: str) -> str:
    """Latin look-alike letters inside a Russian word → Cyrillic («мoлoкo» → «молоко»)."""
    return _MIXED_TOKEN.sub(_fix_lookalikes, text)


# --- transliteration ---------------------------------------------------------------------------

_VOWEL = "aeiouy"
# Rule: (word, position) → (Cyrillic, letters consumed); ``None`` — does not apply,
# ``("", 0)`` — stop reading (silent final "e").
_Rule = Callable[[str, int], "tuple[str, int] | None"]


def _silent_k_w(word: str, i: int) -> tuple[str, int] | None:
    if i == 0 and word.startswith(("kn", "wr")):  # know, wrong
        return ("н" if word[0] == "k" else "р"), 2
    return None


def _silent_final_e(word: str, i: int) -> tuple[str, int] | None:
    size = len(word)
    if i != size - 1 or word[i] != "e":
        return None
    silent = (
        (size > 4 and word[i - 1] not in _VOWEL)  # service, bridge
        or (size == 4 and word[1] == "u" and word[2] not in _VOWEL + "r")  # tube, cube
        or (size == 3 and word[0] == "u" and word[1] not in _VOWEL + "r")  # use
        or (size == 4 and word.endswith("dge"))  # edge
    )
    return ("", 0) if silent else None


def _suffixes(word: str, i: int) -> tuple[str, int] | None:
    if word.startswith("ation", i) and not word.startswith("ational", i):
        return "ейшн", 5  # station
    if word.startswith("ssion", i):
        return "шн", 5  # mission
    if word.startswith("sion", i):
        return ("жн" if i > 0 and word[i - 1] in _VOWEL else "шн"), 4  # vision
    return None


def _soft_g_c(word: str, i: int) -> tuple[str, int] | None:
    after = word[i + 2 : i + 3]
    if word.startswith("dg", i) and after in ("e", "i", "y"):
        return "дж", 2  # budget
    if word[i] == "c" and word[i + 1 : i + 2] in ("e", "i", "y"):
        return "с", 1  # service
    return None


def _initial_y_e(word: str, i: int) -> tuple[str, int] | None:
    if i != 0:
        return None
    if word[0] == "y" and word[1:2] in tuple("aeiou"):
        return "й", 1  # yes
    if word[0] == "e" and not word.startswith(("ee", "ea", "ew", "ey")):
        return "э", 1  # edge
    return None


def _e_before_ation(word: str, i: int) -> tuple[str, int] | None:
    if word[i] == "e" and word.startswith("ation", i + 1) and not word.startswith("ational", i + 1):
        return "и", 1  # creation
    return None


def _long_u(word: str, i: int) -> tuple[str, int] | None:
    if (
        word[i] == "u"
        and (i == 0 or word[i - 1] not in _VOWEL + "rlj")
        and i + 2 < len(word)
        and word[i + 1] not in _VOWEL + "r"
        and word[i + 2] in _VOWEL
    ):
        return "ю", 1  # music, unit
    return None


def _double_consonant(word: str, i: int) -> tuple[str, int] | None:
    char = word[i]
    if (
        i + 1 < len(word)
        and word[i + 1] == char
        and char in "bdfglmnprst"
        and any(c in _VOWEL for c in word)
        and not (char == "s" and word[i + 2 : i + 3] == "h")
    ):
        return LATIN_SPELLINGS[char], 2  # letter, coffee
    return None


def _letters(word: str, i: int) -> tuple[str, int] | None:
    for size in LATIN_SPELLING_LENGTHS:
        chunk = word[i : i + size]
        if len(chunk) == size and chunk in LATIN_SPELLINGS:
            return LATIN_SPELLINGS[chunk], size
    return "", 1  # a letter without a rule is skipped


_RULES: tuple[_Rule, ...] = (
    _silent_k_w,
    _silent_final_e,
    _suffixes,
    _soft_g_c,
    _initial_y_e,
    _e_before_ation,
    _long_u,
    _double_consonant,
    _letters,
)


def transliterate(word: str) -> str:
    """Lowercase English word → Cyrillic by rules."""
    out: list[str] = []
    i = 0
    while i < len(word):
        for rule in _RULES:
            found = rule(word, i)
            if found is not None:
                break
        else:  # pragma: no cover - ``_letters`` always applies
            found = ("", 1)
        spelled, eaten = found
        if eaten == 0:
            break
        out.append(spelled)
        i += eaten
    return "".join(out)


# --- words ------------------------------------------------------------------------------------

_DOT_BETWEEN_LETTERS = re.compile(r"(?<=[A-Za-z])\.(?=[A-Za-z])")  # example.com
# U.S.A., J.R.R. Tolkien: an acronym; its last dot stays only at the end of the text
_DOTTED_ACRONYM = re.compile(r"(?<![\w.])[A-Z](?:\.[A-Z])+(?:\.(?!\w)(?P<end>\s*$)?|(?![\w.]))")
_LATIN_WORD = re.compile(rf"(?<![\w])[A-Za-z{KK_LATIN}]+(?:[-'][A-Za-z{KK_LATIN}]+)*(?![\w])")

_CAMEL = re.compile(r"[a-z][A-Z]")
_CAMEL_PIECE = re.compile(r"[A-Z]{2,}(?![a-z])|[A-Z]?[a-z]+|[A-Z]")


def spell_latin(token: str) -> str:
    """Latin acronym with English letter names: ``API`` → «эй пи ай»."""
    letters = strip_diacritics(token).lower()
    return " ".join(LATIN_LETTERS[char] for char in letters if char in LATIN_LETTERS)


def _read_camel(pieces: list[str]) -> str:
    """A name with capitals inside: a single first letter by its name, acronyms letter by letter,
    the rest as words — ``eBook`` → «ибук», ``DeepSQL`` → «дип эс кью эль»."""
    out = ""
    for index, piece in enumerate(pieces):
        key = piece.lower()
        if index == 0 and len(piece) == 1:
            acronym = pieces[1].isupper()
            out = LATIN_LETTERS[key] + (" " if acronym else "")
        elif len(piece) > 1 and piece.isupper():
            out = f"{out.rstrip()} {spell_latin(key)} "
        else:
            out += LATIN_WORDS.get(key, transliterate(key)).replace("+", "")
    return out.strip()


def _read_part(part: str) -> str:
    key = strip_diacritics(part).lower()
    known = LATIN_WORDS.get(key)
    if known is not None:
        return known
    if key in SPELLED or (part.isupper() and len(part) <= 5):
        return spell_latin(key)
    pieces = _CAMEL_PIECE.findall(strip_diacritics(part))
    if len(pieces) > 1 and _CAMEL.search(part):
        return _read_camel(pieces)
    return transliterate(key)


def _read_word(match: re.Match[str]) -> str:
    written = match[0]
    key = strip_diacritics(written).lower()
    known = LATIN_WORDS.get(key)
    if known is not None:
        return known
    return " ".join(_read_part(part.replace("'", "")) for part in written.split("-"))


def _undotted(match: re.Match[str]) -> str:
    return match[0].strip().replace(".", "") + ("" if match["end"] is None else ".")


def latin(text: str) -> str:
    """Latin words and acronyms → Cyrillic (``email и API`` → «имейл и эй пи ай»)."""
    text = _DOTTED_ACRONYM.sub(_undotted, text)
    text = _DOT_BETWEEN_LETTERS.sub(" точка ", text)
    return _LATIN_WORD.sub(_read_word, text)
