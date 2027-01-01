"""Kazakh as a rule-based frontend language (``vocula.lang.base.Language``)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ...types import SRC_MARK, SRC_NONE, SRC_RULE
from ..base import Language, WordReading
from ..ru.normalizer.clean import clean, tidy, unify
from . import g2p, letters, stress
from .assets import ASSETS, OPTIONAL_ASSETS
from .mix import mix
from .normalize import normalize as normalize_text
from .phonology import PHONOLOGY
from .samples import PROBE, SAMPLES

_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")

# Question words (Kazakh words only: Russian «не» is a particle).
WH_WORDS: frozenset[str] = frozenset(
    (
        *("кім", "кімге", "кімді", "кімнің", "кімнен", "кіммен", "кімдер"),
        *("не", "неге", "нені", "ненің", "неден", "немен", "неше", "нешінші", "нешеу"),
        *("қашан", "қайда", "қайдан", "қайтып", "қалай", "қанша", "қай", "қандай", "қайсы"),
        *("қайсысы", "қаншалық", "неліктен", "несі", "нешесі"),
    )
)


def prepare(text: str, stressed: bool, normalize: bool) -> str:
    """A Kazakh piece of text → cleaned (and normalized) text."""
    if _LATIN.search(text):
        text = letters.latin_to_cyrillic(text)
    text = letters.fold_homoglyphs(text)
    if stressed or not normalize:
        return clean(text)
    return tidy(unify(str(normalize_text(text))))


def words(parts: Sequence[str], stressed: bool) -> list[WordReading]:
    """Readings of one phrase's words in order (lowercase parts, "+" is the stress mark)."""
    readings: list[str] = []
    sources: list[int] = []
    for part in parts:
        if "+" in part:
            reading, source = part, SRC_MARK
        elif stressed:
            reading, source = part, SRC_NONE  # stress-marked text: no "+" means unstressed
        else:
            reading = stress.stress_word(part)
            source = SRC_RULE if "+" in reading else SRC_NONE
        readings.append(reading)
        sources.append(source)
    phones = [tuple(word) for word in g2p.phrase_phones(readings)]
    if len(phones) != len(readings):  # some part has no phonemes: read one by one
        phones = []
        for reading in readings:
            single = g2p.phrase_phones([reading])
            phones.append(tuple(single[0]) if single else ())
    return [
        WordReading(reading, source, word)
        for reading, source, word in zip(readings, sources, phones, strict=True)
    ]


LANGUAGE = Language(
    code="kk",
    name="Kazakh",
    script="Cyrl",
    prepare=prepare,
    words=words,
    own_phones=tuple(PHONOLOGY.phones),
    own_letters=PHONOLOGY.letters,
    wh_words=WH_WORDS,
    segment=mix,
    assets=ASSETS,
    optional_assets=OPTIONAL_ASSETS,
    samples=SAMPLES,
    probe=PROBE,
)
