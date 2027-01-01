"""Russian as a frontend language (``vocula.lang.base.Language``): the core language."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..base import Language
from .assets import ASSETS, HOMOGRAPH_MODELS, OPTIONAL_ASSETS
from .samples import PROBE, SAMPLES

# Question words (compared without «ё»).
WH_WORDS: frozenset[str] = frozenset(
    (
        *("кто", "кого", "кому", "кем", "ком", "чего", "чему"),
        *("где", "куда", "откуда", "почему", "зачем", "отчего", "насколько", "разве", "неужели"),
        *("какой", "какая", "какое", "какие", "какого", "какому", "каким", "каком", "какую"),
        *("какими", "каких", "каков", "какова", "каково", "каковы"),
        *("чей", "чья", "чье", "чьи", "чьего", "чьей", "чьему", "чьим", "чьем", "чью", "чьих"),
        *("чьими", "сколько", "скольких", "скольким", "сколькими"),
    )
)
# These can be conjunctions or relative words, so right after a comma they do not count as
# question words («Ты знаешь, что он пришёл?» is a yes/no question).
WH_CONJUNCTIONS: frozenset[str] = frozenset(
    (
        *("что", "чем", "как", "когда", "который", "которая", "которое", "которые"),
        *("которого", "которому", "которым", "котором", "которую", "которой", "которыми"),
        "которых",
    )
)


def stress_readings(text: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """Dictionary readings of the words of ``text`` (``LiteStress.stress_readings``)."""
    from .context import lite_stress

    return lite_stress().stress_readings(text)


def homograph_teacher(device: str = "cpu") -> Any:
    """The large homograph model as a teacher (``None`` without it)."""
    from .homograph_model import homograph_teacher

    return homograph_teacher(device)


def question_focus(words: Sequence[tuple[str, bool]]) -> int:
    """The word a question asks about (``lang.ru.focus``)."""
    from .focus import question_focus as focus

    return focus(words)


# a period after these does not end a sentence (frontend.language.split_sentences)
ABBREVIATIONS = ("ш", "дж")
# the same if a digit follows
BEFORE_NUMBER = (
    "оф",
    "янв",
    "фев",
    "февр",
    "апр",
    "июн",
    "июл",
    "авг",
    "сент",
    "окт",
    "нояб",
    "дек",
)

LANGUAGE = Language(
    code="ru",
    name="Russian",
    script="Cyrl",
    abbreviations=ABBREVIATIONS,
    before_number=BEFORE_NUMBER,
    core=True,
    wh_words=WH_WORDS,
    wh_conjunctions=WH_CONJUNCTIONS,
    assets=ASSETS,
    optional_assets=OPTIONAL_ASSETS,
    stress_readings=stress_readings,
    homograph_models=HOMOGRAPH_MODELS,
    homograph_teacher=homograph_teacher,
    question_focus=question_focus,
    samples=SAMPLES,
    probe=PROBE,
)
