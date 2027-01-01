"""Kazakh: letters → phonemes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from .letters import VOWEL_SET
from .stress import WORD_CACHE

STRESS = "+"

VOWEL_PHONES: dict[str, str] = {
    "а": "a",
    "ә": "æ",
    "е": "e",
    "э": "e",
    "ы": "ə",
    "і": "ɪ",
    "о": "o",
    "ө": "ɵ",
    "ұ": "ʊ",
    "ү": "ʏ",
}
CONSONANT_PHONES: dict[str, tuple[str, ...]] = {
    "б": ("b",),
    "в": ("v",),
    "г": ("ɡ",),
    "ғ": ("ʁ",),
    "д": ("d",),
    "ж": ("ʐ",),
    "з": ("z",),
    "й": ("j",),
    "к": ("k",),
    "қ": ("q",),
    "л": ("l",),
    "м": ("m",),
    "н": ("n",),
    "ң": ("ŋ",),
    "п": ("p",),
    "р": ("r",),
    "с": ("s",),
    "т": ("t",),
    "ф": ("f",),
    "х": ("x",),
    "һ": ("x",),
    "ц": ("ts",),
    "ч": ("tɕ",),
    "ш": ("ʂ",),
    "щ": ("ɕ",),
}
SILENT = frozenset("ьъ")
BACK_LETTERS = frozenset("аоұыяё")
FRONT_LETTERS = frozenset("әеөүіэ")  # ю is neutral: аю (back), кию (front)
NUCLEI = frozenset(("a", "æ", "e", "ə", "ɪ", "o", "ɵ", "ʊ", "ʏ", "u", "i"))
ROUNDED = frozenset(("o", "ɵ", "ʊ", "ʏ"))
VOICELESS = frozenset(("p", "t", "k", "q", "s", "ʂ", "f", "x", "ts", "tɕ", "ɕ"))
DEVOICED = {"b": "p", "d": "t", "ɡ": "k", "z": "s", "ʐ": "ʂ", "ʁ": "q", "v": "f"}
LIAISON = {"q": "ʁ", "k": "ɡ", "p": "b"}
_KEPT = frozenset(VOWEL_SET | set(CONSONANT_PHONES) | SILENT | {STRESS})


@dataclass
class Phone:
    phone: str
    level: int
    word: int


def row(word: str) -> str:
    """``"back"`` or ``"front"``: the last vowel decides (у и ю neutral); к/г/и -> front."""
    lower = word.lower()
    for ch in reversed(lower):
        if ch in BACK_LETTERS:
            return "back"
        if ch in FRONT_LETTERS:
            return "front"
    if any(ch in "кгиь" for ch in lower):
        return "front"
    return "back"


def word_phones(word: str, *, prothesis: bool = True) -> list[tuple[str, int]]:
    """Letters of one stressed word -> ``[(phone, level)]`` (rules 3, 4, 7)."""
    return list(_word_phones(word, prothesis))


@lru_cache(maxsize=WORD_CACHE)
def _word_phones(word: str, prothesis: bool) -> tuple[tuple[str, int], ...]:
    return tuple(_word_phones_uncached(word, prothesis=prothesis))


def _word_phones_uncached(word: str, *, prothesis: bool = True) -> list[tuple[str, int]]:
    letters = "".join(ch for ch in word.lower() if ch in _KEPT)
    front = row(letters.replace(STRESS, "")) == "front"
    out: list[list[str | int]] = []
    stress_next = False
    prev = ""  # previous letter (stress marks skipped)
    plain = letters.replace(STRESS, "")
    position = 0  # index into ``plain``

    def add(phone: str, level: int = 0) -> None:
        out.append([phone, level])

    def stress_previous_vowel() -> bool:
        for item in reversed(out):
            if item[0] in NUCLEI:
                item[1] = 1
                return True
        return False

    for ch in letters:
        if ch == STRESS:
            stress_next = True
            continue
        carry = False  # a stressed glide with no vowel before it passes stress forward
        nxt = plain[position + 1] if position + 1 < len(plain) else ""
        initial = position == 0
        level = 1 if stress_next else 0
        after_vowel = (prev in VOWEL_SET and prev not in "уи") or (prev == "и" and ch == "у")
        if ch in SILENT:
            pass
        elif ch == "у":
            if after_vowel or (initial and nxt in VOWEL_SET):
                add("w")
                # The glide cannot carry stress: қолда+у -> қолд+ау, +уық -> у+ық.
                if stress_next and not stress_previous_vowel():
                    carry = True
            else:
                add("ʏ" if front else "u", level)
                add("w")
        elif ch == "и":
            if after_vowel:
                add("j")
                if stress_next and not stress_previous_vowel():
                    carry = True
            else:
                add("i", level)
                add("j")
        elif ch == "ю":
            add("j")
            add("ʏ" if front else "u", level)
            add("w")
        elif ch == "я":
            add("j")
            add("a", level)
        elif ch == "ё":
            add("j")
            add("o", level)
        elif ch == "е" and (initial or prev in SILENT):
            add("j")
            add("e", level)
        elif ch in VOWEL_PHONES:
            if prothesis and initial and ch in "оө":
                add("w")
            add(VOWEL_PHONES[ch], level)
        elif ch in CONSONANT_PHONES:
            if prothesis and initial and ch == "р" and nxt:
                add("ɪ" if front else "ə")
            for phone in CONSONANT_PHONES[ch]:
                add(phone)
        if ch in VOWEL_SET:
            stress_next = carry
        prev = ch
        position += 1
    phones: list[tuple[str, int]] = []
    for phone, level in out:
        assert isinstance(phone, str) and isinstance(level, int)
        if phone == "j" and phones and phones[-1][0] == "j":
            continue  # ий, ия: one glide
        phones.append((phone, level))
    return phones


def _labial(phones: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Rule 8: high vowel of the 2nd syllable after a rounded 1st vowel (бүгін -> бүгүн)."""
    vowels = [i for i, (p, _) in enumerate(phones) if p in NUCLEI]
    if len(vowels) < 2 or phones[vowels[0]][0] not in ROUNDED:
        return phones
    second = vowels[1]
    phone, level = phones[second]
    rounded = {"ə": "ʊ", "ɪ": "ʏ"}.get(phone)
    if rounded is None:
        return phones
    return [*phones[:second], (rounded, level), *phones[second + 1 :]]


def _palatal(phones: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Rule 9: k ɡ l -> kʲ ɡʲ lʲ in front words."""
    soft = {"k": "kʲ", "ɡ": "ɡʲ", "l": "lʲ"}
    return [(soft.get(p, p), level) for p, level in phones]


def _assimilate(flat: list[Phone], starts_with_vowel: list[bool]) -> None:
    """Rules 5-6 over the whole phrase (word boundaries included)."""
    for i in range(len(flat) - 1):
        here, nxt = flat[i], flat[i + 1]
        if here.phone == "n" and nxt.phone in ("b", "p", "m"):
            here.phone = "m"
        elif here.phone == "n" and nxt.phone in ("k", "q", "ɡ", "ʁ"):
            here.phone = "ŋ"
        if here.phone in ("s", "z") and nxt.phone in ("ʂ", "ʐ"):
            here.phone = "ʂ"
            nxt.phone = "ʂ"
        elif here.phone == "ʂ" and nxt.phone == "s":
            nxt.phone = "ʂ"
    for i in range(len(flat) - 2, -1, -1):
        here, nxt = flat[i], flat[i + 1]
        if here.phone in DEVOICED and nxt.phone in VOICELESS:
            here.phone = DEVOICED[here.phone]
    for i in range(len(flat) - 1):
        here, nxt = flat[i], flat[i + 1]
        if here.word != nxt.word and here.phone in LIAISON and starts_with_vowel[nxt.word]:
            here.phone = LIAISON[here.phone]


def phrase_phones(
    words: Sequence[str],
    *,
    prothesis: bool = True,
    liaison: bool = True,
    labial: bool = False,
    palatal: bool = False,
) -> list[list[tuple[str, int]]]:
    """Convert stressed Kazakh words of one phrase into phonetic words ``[(phone, level)]``."""
    parts = [part for word in words for part in word.split("-") if part]
    per_word: list[list[tuple[str, int]]] = []
    starts: list[bool] = []
    for part in parts:
        phones = word_phones(part, prothesis=prothesis)
        if labial:
            phones = _labial(phones)
        if palatal and row(part) == "front":
            phones = _palatal(phones)
        per_word.append(phones)
        first = next((ch for ch in part.lower() if ch != STRESS), "")
        starts.append(liaison and first in VOWEL_SET)
    flat = [Phone(p, level, w) for w, phones in enumerate(per_word) for p, level in phones]
    _assimilate(flat, starts)
    out: list[list[tuple[str, int]]] = [[] for _ in per_word]
    for item in flat:
        out[item.word].append((item.phone, item.level))
    return [word for word in out if word]
