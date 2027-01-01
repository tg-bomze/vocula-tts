"""Stress hypotheses (SMP): host readings, candidate order, G2P for each hypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from ...types import SRC_DICT, SRC_DICT_FIRST, SRC_MARK, SRC_MONO, SRC_NONE, SRC_YO
from . import phonetics
from .inventory import VOWEL_SET
from .lexicon import content_parts, fold, stress_lexicon
from .lexicon import implied as implied_reading
from .phonology import PHONOLOGY

VOWEL_LETTERS: str = PHONOLOGY.vowel_letters
Phone = tuple[str, int, int]  # (phoneme, stress 0/1, unit index within the group)


@dataclass(frozen=True)
class Decision:
    """What is known about host stress before hypotheses are chosen."""

    source: int  # SRC_*
    label: str | None  # label reading; None — unknown word
    dict_only: bool = False  # dictionary homograph: hypotheses come only from the dictionary
    extras: tuple[str, ...] | None = None  # dictionary readings; None — look up by letters


def parse(reading: str) -> tuple[str, tuple[int, ...]]:
    """Letters of the reading and indices of stressed letters, exactly as phonetics sees them."""
    letters: list[str] = []
    marks: list[int] = []
    for char in reading:
        if char == "+":
            marks.append(len(letters))
        else:
            letters.append(char)
    if not marks:  # without "+", every «ё» counts as stressed
        marks = [i for i, char in enumerate(letters) if char == "ё"]
    return "".join(letters), tuple(i for i in marks if i < len(letters))


def mark(letters: str, index: int) -> str:
    """Put "+" before letter ``index``."""
    return letters[:index] + "+" + letters[index:]


def first_vowel(letters: str) -> int:
    return next((i for i, char in enumerate(letters) if char in VOWEL_LETTERS), -1)


def unit_of(text: str, hyphen: bool) -> phonetics.Unit:
    """Written unit from the reading text (no cleaning)."""
    return phonetics.make_unit(text, hyphen)


@lru_cache(maxsize=1 << 16)
def chain(units: tuple[tuple[str, bool], ...]) -> tuple[Phone, ...]:
    """G2P of one phonetic word, as in ``phonetics.phrase_phones``."""
    return phonetics.group_phones([unit_of(text, hyphen) for text, hyphen in units])


def consistent(phones: Sequence[Phone], host: int, reading: str) -> bool:
    """The host's vowel letters and vowel phonemes match 1:1, and stresses match the reading.

    This is what links the accentor (which scores letters) to the phoneme variants: if a G2P
    rule ever breaks the correspondence, the hypothesis cannot be used.
    """
    letters, marks = parse(reading)
    expected = [int(i in marks) for i, char in enumerate(letters) if char in VOWEL_LETTERS]
    found = [stressed for phone, stressed, unit in phones if unit == host and phone in VOWEL_SET]
    return found == expected


LEXICON_FIXES: dict[str, tuple[str, ...]] = {"левой": ("л+евой",)}
NAME_READINGS: dict[str, str] = {"максим": "макс+им"}


def _names() -> dict[str, tuple[str, ...]]:
    """Given names common in Kazakhstan, in all cases: the dictionary misses them or lists a
    wrong stress («гульнар+а»)."""
    table: dict[str, tuple[str, ...]] = {}
    for stems, endings in (
        ("гульн+ар мад+ин фар+ид зар+ин кам+ил", "а ы е у ой"),
        ("айд+ос айн+ур бер+ик сер+ик", " а у ом е"),
        ("меру+ерт", ""),
    ):
        for stem in stems.split():
            for ending in endings.split(" "):
                table[(stem + ending).replace("+", "")] = (stem + ending,)
    return table


# The only reading of these words, whatever the dictionary says.
NAMES: dict[str, tuple[str, ...]] = _names()


def _keyed(readings: Sequence[str]) -> dict[str, str]:
    """Readings by dictionary key (no "+", «ё» folded to «е»)."""
    return {r.replace("+", "").replace("ё", "е"): r for r in readings}


# Reading order of dictionary homographs and standard readings. The shared ``PREFERRED``
# (п+осле, г+ода…, patronymics) is in ``vocula.lang.ru.lexicon``.
# PREFERRED: the most frequent reading, when the dictionary lists the rare meaning first.
PREFERRED: dict[str, str] = _keyed(["г+орода", "больш+ие", "кра+ю", "п+олке", "д+ороги", "над+ели"])
# STANDARD_ONLY: orthoepic variants listed in the dictionary as homographs; only the standard
# reading is kept (шарф+ы, п+оняла, зв+онит are never chosen).
STANDARD_ONLY: dict[str, str] = _keyed(
    [
        "ш+арфы",
        "понял+а",
        "звон+ит",
        "звон+ят",
        "звон+ишь",
        "т+орты",
        "догов+ор",
        "катал+ог",
        "крас+ивее",
        "обесп+ечение",
        "н+ачал",
        "пр+инял",
        "как+ая",
        "как+ой",
        "скаж+ите",
    ]
)


def order_readings(key: str, found: Sequence[str]) -> tuple[str, ...]:
    """Dictionary readings with fixes: ``STANDARD_ONLY`` keeps one standard reading,
    ``PREFERRED`` puts the frequent one first (both only if that reading is in the dictionary)."""
    standard = STANDARD_ONLY.get(key)
    if standard is not None and standard in found:
        return (standard,)
    preferred = PREFERRED.get(key)
    if preferred is not None and preferred in found:
        return (preferred, *(reading for reading in found if reading != preferred))
    return tuple(found)


def lookup(key: str) -> tuple[str, ...]:
    """Dictionary readings by a key without «ё» (``fold``) with ``LEXICON_FIXES``,
    ``STANDARD_ONLY`` and ``PREFERRED`` fixes; ``NAMES`` come before all of them."""
    if key in NAMES:
        return NAMES[key]
    found = order_readings(key, stress_lexicon().get(key, ()))
    fixes = LEXICON_FIXES.get(key)
    if fixes:
        found = (*fixes, *(reading for reading in found if reading not in fixes))
    return found


def dict_readings(letters: str) -> tuple[str, ...]:
    """Dictionary readings of a word (most frequent first), with ``LEXICON_FIXES`` fixes."""
    return lookup(letters.replace("ё", "е"))


def _source(written: str, options: Sequence[str]) -> Decision:
    first = options[0]
    if len(options) > 1:
        return Decision(SRC_DICT_FIRST, first, dict_only=True, extras=tuple(options))
    if "ё" in written and "+" not in first:
        source = SRC_YO
    elif first.replace("+", "") == written and sum(c in VOWEL_LETTERS for c in written) == 1:
        source = SRC_MONO
    else:
        source = SRC_DICT
    return Decision(source, first, extras=tuple(options))


def decide(
    parts: Sequence[str], use_dict: bool, capital: Sequence[bool] | None = None
) -> list[tuple[str, Decision | None]]:
    """Stress of a word without "+": the same decisions as ``LiteStress._stress_span`` and
    ``_finish``.

    ``parts`` are the lower-case hyphen-separated parts of the word. For each part, returns its
    text with the reference stress and a decision; ``None`` means the part is unstressed (a
    clitic or no vowels). An unknown word is not sent to the external stress model; it gets the
    reference stress on the first vowel, and the accentor picks the real one.

    ``capital[i]`` — the part is capitalized; then ``NAME_READINGS`` applies.
    """
    word = "-".join(parts)
    clitic = [not lower for lower in content_parts(word)]
    capital = list(capital) if capital is not None else [False] * len(parts)
    if len(capital) != len(parts):
        raise ValueError("capital: one flag per word part")

    def found_in(key: str) -> tuple[str, ...]:
        return lookup(key) if use_dict else ()

    out: list[tuple[str, Decision | None]] = []
    full = found_in(fold(word)) if len(parts) > 1 else None
    if full:  # the hyphenated word is in the dictionary as a whole: по-русски, кто-нибудь
        split = [reading.split("-") for reading in full]
        for index, part in enumerate(parts):
            options = tuple(dict.fromkeys(s[index] for s in split if len(s) == len(parts)))
            first = options[0] if options else part
            if clitic[index]:
                out.append((first.replace("+", ""), None))
            elif parse(first)[1]:
                out.append((first, _source(part, options)))
            else:
                out.append((first, None))
        return out
    for part, is_clitic, upper in zip(parts, clitic, capital, strict=True):
        if is_clitic:
            out.append((part, None))
            continue
        found = found_in(fold(part))
        name = NAME_READINGS.get(fold(part)) if use_dict and upper else None
        if name is not None and name.replace("+", "") == part:
            options = tuple(dict.fromkeys((name, *found)))
            out.append((name, Decision(SRC_DICT, name, extras=options)))
            continue
        if "ё" in part:  # a written «ё» is reliable: readings with another letter do not fit
            found = tuple(r for r in found if r.replace("+", "") == part)
        if found:
            out.append((found[0], _source(part, found)))
            continue
        implied = implied_reading(part)
        if implied:
            out.append((implied, Decision(SRC_YO if "ё" in part else SRC_MONO, implied)))
        elif first_vowel(part) >= 0:
            out.append((mark(part, first_vowel(part)), Decision(SRC_NONE, None)))
        else:
            out.append((part, None))
    return out


def marked(text: str) -> Decision:
    """Decision for a host marked in the text: "+" or the letter «ё»."""
    return Decision(SRC_MARK if "+" in text else SRC_YO, text)


def _compatible(shown: str, letters: str) -> bool:
    """The reading fits the spelling: same letters, only «е» → «ё» is allowed."""
    return len(shown) == len(letters) and all(
        a == b or (a == "е" and b == "ё") for a, b in zip(shown, letters, strict=True)
    )


def _slot(shown: str, reading: str) -> tuple[int, int]:
    """Hypothesis key: (primary stress letter, whether a written «е» is read as «ё»)."""
    letters, marks = parse(reading)
    if not marks:
        return -1, 0
    primary = marks[0]
    return primary, int(primary < len(shown) and letters[primary] == "ё" and shown[primary] == "е")


def candidates(
    shown: str, decision: Decision, *, use_dict: bool, max_cand: int
) -> tuple[list[str], list[tuple[int, int]], int]:
    """Ordered hypotheses of the host.

    ``shown`` are the host's letters as the accentor sees them (with ``fold_yo``, «е» instead of
    «ё»). Order: all vowels left to right, then dictionary readings not among them (they differ
    by «ё»), then, for an unmarked word, readings with «ё» in place of each remaining «е». A
    dictionary homograph gets only dictionary readings. The accentor tells hypotheses apart by
    key (letter, «ё»), so there is one reading per key; priority: label, dictionary, position.
    Returns the readings, their keys and the label index (-1 — no label).
    """
    slots: dict[tuple[int, int], str] = {}
    if not decision.dict_only:
        for index, char in enumerate(shown):
            if char in VOWEL_LETTERS:
                slots[(index, 0)] = mark(shown, index)
    extras = decision.extras
    if extras is None:
        extras = dict_readings(shown) if use_dict else ()
    taken: set[tuple[int, int]] = set()
    for reading in extras:
        letters, marks = parse(reading)
        key = _slot(shown, reading)
        if marks and key not in taken and _compatible(shown, letters):
            slots[key] = reading  # assigning to an existing key keeps its position
            taken.add(key)
    if not decision.dict_only and decision.label is None:
        # Unmarked word (unknown; any word in "no dictionary" mode): «е» may be read as a stressed
        # «ё». Ordinary text does not write «ё», and without these hypotheses the accentor's «ё»
        # head would not work in "no dictionary" mode or for unknown words.
        for index, char in enumerate(shown):
            if char == "е" and (index, 1) not in slots:
                slots[(index, 1)] = shown[:index] + "ё" + shown[index + 1 :]
    label = -1
    if decision.label is not None:
        key = _slot(shown, decision.label)
        slots[key] = decision.label
        label = list(slots).index(key)
    keys = list(slots)
    if len(keys) > max_cand:  # cut the tail but keep the label
        if label >= max_cand:
            keys = [*keys[: max_cand - 1], keys[label]]
            label = max_cand - 1
        else:
            keys = keys[:max_cand]
    return [slots[key] for key in keys], keys, label
