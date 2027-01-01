"""Dutch: letters → phonemes and stress."""

from __future__ import annotations

import re

from ..common.lexicon import Lexicon, ipa_table, mark_syllable, stress_by_rule, vowel_groups
from ..common.rules import Phones, emit, mark, units, voicing

VOWEL_LETTERS = "aeiouyëïéè"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɪ", "ʏ", "ɵ", "ə"})
_DIGRAPHS = (
    "eeuw",
    "ieuw",
    "aai",
    "ooi",
    "oei",
    "sch",
    "uw",
    "aa",
    "ee",
    "oo",
    "uu",
    "ie",
    "oe",
    "eu",
    "ij",
    "ei",
    "ui",
    "ou",
    "au",
    "ch",
    "ng",
    "nk",
)
_VOWEL_UNITS: dict[str, tuple[str, ...]] = {
    "eeuw": ("e", "w"),
    "ieuw": ("i", "w"),
    "aai": ("a", "j"),
    "ooi": ("o", "j"),
    "oei": ("u", "j"),
    "uw": ("ʏ", "w"),
    "aa": ("a",),
    "ee": ("e",),
    "oo": ("o",),
    "uu": ("ʏ",),
    "ie": ("i",),
    "oe": ("u",),
    "eu": ("ɵ",),
    "ij": ("e", "ɪ"),
    "ei": ("e", "ɪ"),
    "ui": ("ɵ", "ʏ"),
    "ou": ("a", "ʊ"),
    "au": ("a", "ʊ"),
    "a": ("a",),
    "e": ("e",),
    "é": ("e",),
    "è": ("e",),
    "ë": ("e",),
    "i": ("ɪ",),
    "ï": ("i",),
    "o": ("o",),
    "u": ("ʏ",),
    "y": ("i",),
}
_SIMPLE: dict[str, tuple[str, ...]] = {
    "sch": ("s", "x"),
    "ch": ("x",),
    "ng": ("ŋ",),
    "nk": ("ŋ", "k"),
    "b": ("b",),
    "d": ("d",),
    "f": ("f",),
    "g": ("ɣ",),
    "h": ("h",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "q": ("k",),
    "r": ("r",),
    "s": ("s",),
    "t": ("t",),
    "v": ("v",),
    "w": ("w",),
    "x": ("k", "s"),
    "z": ("z",),
}
_PREFIXES = ("ver", "ont", "her", "be", "ge", "er", "te")
_STRESSED_SUFFIXES = ("erij", "ij", "teit", "atie", "eren", "ië", "ie")
_REDUCED_ENDINGS = ("e", "en", "el", "er", "em", "es", "et", "ens", "ers", "els")
UNSTRESSED: frozenset[str] = frozenset(
    (
        *("de", "het", "een", "en", "of", "maar", "in", "op", "aan", "te", "van", "met"),
        *("voor", "bij", "om", "uit", "naar", "tot", "dat", "die", "dit", "ik", "je", "jij"),
        *("hij", "ze", "zij", "we", "wij", "u", "me", "mij", "zich", "er", "is", "als"),
    )
)

LEXICON = Lexicon(
    _VOWELS,
    {
        "nederland": "n ˈe d ə r l a n t",
        "nederlands": "n ˈe d ə r l a n t s",
        "amsterdam": "a m s t ə r d ˈa m",
        "bezig": "b ˈe z ə x",
        "politie": "p o l ˈi t s i",
        "station": "s t a ʂ ˈo n",
        "familie": "f a m ˈi l i",
    },
)


# IPA dictionary (``LEXICON.use(path, ipa=True)``): r ʁ — [r], ʋ — [w], ɦ — [h].
LEXICON.ipa = ipa_table(
    {
        "ʁ": ("r",),
        "ʀ": ("r",),
        "ɹ": ("r",),
        "ʋ": ("w",),
        "ɦ": ("h",),
        "ɛi": ("e", "ɪ"),
        "ɛɪ": ("e", "ɪ"),
        "ʌu": ("a", "ʊ"),
        "ɑu": ("a", "ʊ"),
        "œy": ("ɵ", "ʏ"),
    }
)


def _prefix(word: str) -> str:
    for prefix in _PREFIXES:
        rest = word[len(prefix) :]
        if not word.startswith(prefix) or len(rest) < 3:
            continue
        groups = vowel_groups(rest, VOWEL_LETTERS)
        if len(groups) > 1 or (groups and not rest.endswith(_REDUCED_ENDINGS)):
            return prefix
    return ""


def stress(word: str) -> str:
    """Word with «+»: from the dictionary, else the first stem syllable or a stressed suffix."""
    groups = vowel_groups(word, VOWEL_LETTERS)
    if word in LEXICON:
        return mark_syllable(word, LEXICON.stressed_syllable(word), LEXICON.syllables(word), groups)
    if word in UNSTRESSED or not groups:
        return word
    if len(groups) > 1:
        for suffix in _STRESSED_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                inside = [g for g in groups if g >= len(word) - len(suffix)]
                if inside:
                    return mark(word, inside[0])
        prefix = _prefix(word)
        after = [g for g in groups if g >= len(prefix)] if prefix else []
        if after:
            return mark(word, after[0])
    return mark(word, groups[0])


_WEAK_ENDING = re.compile(
    r"(?:(?P<ij>ij)k(?:e|s|er|st|ste|heid)?|(?P<i>i)g(?:e|s|er|st|ste|heid)?)$"
)

# The root -gelijk keeps its vowel: soortgelijk, tegelijk (not dagelijks, mogelijk).
_FULL_IJ = re.compile(r"(?:ver|te|on|even|soort|ins)?gelijk")


def _weak(word: str, piece: str, index: int) -> bool:
    """The unstressed vowel of -lijk and -ig is [ə]: moeilijk, twintig."""
    if piece not in ("ij", "i"):
        return False
    root = _FULL_IJ.match(word)
    if root is not None and index < root.end():
        return False
    ending = _WEAK_ENDING.search(word)
    if ending is None or ending.start(piece) != index:
        return False
    return piece == "i" or word[index - 1 : index] == "l"


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    word = reading.replace("+", "")
    entry = LEXICON.get(word)
    if entry is not None:
        return entry
    parts = units(reading, _DIGRAPHS)
    letters = [piece for piece, _ in parts]
    reduced_from = len(word)
    for ending in _REDUCED_ENDINGS:
        if word.endswith(ending) and len(vowel_groups(word, VOWEL_LETTERS)) > 1:
            reduced_from = min(reduced_from, len(word) - len(ending))
    prefix = _prefix(word)
    out: Phones = []
    position = 0
    for i, (piece, stressed) in enumerate(parts):
        index, position = position, position + len(piece)
        before = letters[i - 1] if i else ""
        last = i == len(letters) - 1
        if piece in _VOWEL_UNITS:
            reduced = index >= reduced_from or (prefix and index < len(prefix))
            if not stressed and (piece == "e" and reduced or _weak(word, piece, index)):
                emit(out, ("ə",), False, _VOWELS)
            else:
                emit(out, _VOWEL_UNITS[piece], stressed, _VOWELS)
        elif piece == "n" and last and word.endswith("en") and index >= reduced_from:
            continue  # lopen [lopə]
        elif piece == "sch" and before == "i" and word[index + 3 :] in ("", "e", "en"):
            emit(out, ("s",), False, _VOWELS)  # logisch, praktische
        elif piece == before and len(piece) == 1:
            continue  # doubled consonant
        elif piece == "t" and word.endswith(("tie", "ties")) and index == word.rfind("tie"):
            emit(out, ("ts",), False, _VOWELS)  # informatie [ts i]
        elif piece == "c":
            following = letters[i + 1][:1] if i + 1 < len(letters) else ""
            emit(out, ("s",) if following in ("e", "i", "y") else ("k",), False, _VOWELS)
        else:
            emit(out, _SIMPLE.get(piece, ()), stressed, _VOWELS)
    return voicing(out, final=True, pairs={"x": "ɣ"})


# Transcription without «ˈ» (Wiktionary dictionaries): the stressed syllable follows the rules.
LEXICON.default_stress = stress_by_rule(stress, VOWEL_LETTERS, _VOWELS)
