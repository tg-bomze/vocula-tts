"""Stress that moves from a noun to its preposition: «доставка н+а дом», «пропал б+ез вести»."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .lexicon import STRESS, VOWELS, fold

# One meaning: «выйти +из дому», «+из лесу», «пропасть б+ез вести».
_ALWAYS = frozenset((("из", "дому"), ("из", "лесу"), ("без", "вести")))

# Pair -> beginnings of the words before it that show the shifted meaning («ё» as «е»).
_GOING = (
    r"(?:по|у|вы|съ|пере|при|за)?(?:ех|езж|езд|еду|еде)"
    r"|отправ|перебра|выбра|выбер|вывез|вывоз|увез"
)
_AFTER: dict[tuple[str, str], re.Pattern[str]] = {
    ("на", "дом"): re.compile(
        r"достав|вызв|вызов|вызыв|привез|привоз|принес|принос|приход|приех|приезж|выезд|выезж"
        r"|заказ|зада(?:л|н|в|ю|т)|курьер"
    ),
    ("за", "город"): re.compile(_GOING),
    ("за", "городом"): re.compile(r"жив|жил|жит|прожи|отдых|дач|коттедж|гуля|участок|пикник"),
}
# A document or money for the house itself: «заказать проект на д+ом».
_ABOUT_HOUSE = re.compile(r"проект|страх|документ|ипотек|кредит|цен|смет|скид|налог")
_WINDOW = 4  # words before the preposition

Span = tuple[int, int]


def _shifts(pair: tuple[str, str], before: Sequence[str], following: str) -> bool:
    if following[:1].isupper() or fold(following) == "номер":
        return False  # «за г+ород Орёл», «на д+ом номер пять»: the noun has its own dependent
    if pair in _ALWAYS:
        return True
    cue = _AFTER.get(pair)
    if cue is None or (pair[1] == "дом" and any(_ABOUT_HOUSE.match(w) for w in before)):
        return False
    return any(cue.match(word) for word in before)


def shifted(text: str, spans: Sequence[Span]) -> list[int]:
    """Indices of the prepositions in ``spans`` (words of ``text`` in order) that take the stress
    of the next word."""
    words = [text[start:end] for start, end in spans]
    # words are neighbors if only spaces separate them
    joined = [
        i + 1 < len(spans) and text[spans[i][1] : spans[i + 1][0]].isspace()
        for i in range(len(spans))
    ]
    out: list[int] = []
    for i in range(len(words) - 1):
        pair = (fold(words[i]), fold(words[i + 1]))
        if not joined[i] or (pair not in _ALWAYS and pair not in _AFTER):
            continue
        if STRESS in words[i] + words[i + 1]:
            continue
        first = i
        while first > 0 and i - first < _WINDOW and joined[first - 1]:
            first -= 1
        following = words[i + 2] if joined[i + 1] else ""
        if _shifts(pair, [fold(w) for w in words[first:i]], following):
            out.append(i)
    return out


def stressed_preposition(word: str) -> str:
    """The preposition with "+" before its vowel: «из» → «+из»."""
    at = next(i for i, letter in enumerate(word) if letter.lower() in VOWELS)
    return word[:at] + STRESS + word[at:]
