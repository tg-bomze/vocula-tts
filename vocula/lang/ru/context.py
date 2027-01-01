"""Russian stress from phrase context, for ``encode`` (the core path)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache

from ...types import SRC_DICT, SRC_DICT_FIRST
from . import accent as ru_accent
from . import lexicon as ru_lexicon
from . import yo as ru_yo
from .accent import STRESS, WORD
from .homograph_cues import context_reading
from .homograph_model import homograph_model, yo_model
from .hypotheses import LEXICON_FIXES, NAMES, PREFERRED, STANDARD_ONLY, Decision, lookup
from .shift import shifted


@cache
def lite_lexicon() -> dict[str, tuple[str, ...]]:
    """Stress dictionary with ``hypotheses.lookup`` fixes (``LEXICON_FIXES``,
    ``STANDARD_ONLY``, ``PREFERRED``); other entries are as in ``ru.lexicon``."""
    lexicon = dict(ru_lexicon.stress_lexicon())
    for key in {*LEXICON_FIXES, *NAMES, *STANDARD_ONLY, *PREFERRED}:
        if key in lexicon or key in LEXICON_FIXES or key in NAMES:
            lexicon[key] = lookup(key)
    return lexicon


Span = tuple[int, int]


class LiteStress(ru_accent.LiteStress):
    """``LiteStress`` with the fixed dictionary. «е» or «ё» comes from ``yo``; a homograph is
    read by the homograph model, without it by a context rule (``homograph_cues``), otherwise
    by the first dictionary reading."""

    @property
    def lexicon(self) -> dict[str, tuple[str, ...]]:
        return lite_lexicon()

    def yo_homographs(self, text: str) -> list[tuple[int, int, list[str]]]:
        """Words written with «е» whose readings include both «ё» and «е»: ``(start, end,
        readings)``. Words with "+" or «ё» are skipped, and so are function parts."""
        out: list[tuple[int, int, list[str]]] = []
        for match in WORD.finditer(text):
            if STRESS in match.group() or "ё" in match.group().lower():
                continue
            for segment in self._segments(match.start(), match.group()):
                if not segment.content or segment.entry:
                    continue
                readings = self.readings(segment.content)
                if any("ё" in r for r in readings) and any("ё" not in r for r in readings):
                    out.append((*segment.bounds, readings))
        return out

    def yo_choices(self, text: str) -> dict[Span, str]:
        """The reading of each «е»/«ё» word (``yo``). A word read with «е» that is also a stress
        homograph gets no entry: its stress is chosen with the other homographs."""
        found = self.yo_homographs(text)
        if not found:
            return {}
        model = yo_model()
        keys = {(start, end): ru_lexicon.fold(text[start:end]) for start, end, _ in found}
        asked = [span for span, key in keys.items() if model and ru_yo.asks_model(key, model.words)]
        probabilities = model.probabilities(text, asked) if model and asked else {}
        chosen: dict[Span, str] = {}
        for start, end, readings in found:
            span = (start, end)
            first_has_yo = "ё" in readings[0]
            if ru_yo.takes_yo(keys[span], first_has_yo, probabilities.get(span)):
                chosen[span] = next(r for r in readings if "ё" in r)
            else:
                plain = [r for r in readings if "ё" not in r]
                if len(plain) == 1:
                    chosen[span] = plain[0]
        return chosen

    def accentuate(self, text: str) -> str:
        overrides = self.yo_choices(text)
        homographs = [h for h in self.homographs(text) if (h[0], h[1]) not in overrides]
        model = homograph_model() if homographs else None
        if model is not None:
            overrides.update(model.choose(text, homographs))
        for start, end, options in homographs:
            if (start, end) not in overrides:
                cued = context_reading(text, start, end, options)
                if cued is not None:
                    overrides[(start, end)] = cued
        return self.accentuate_with(text, overrides)


@cache
def lite_stress() -> ru_accent.LiteStress:
    """Shared ``LiteStress`` instance (dictionaries are loaded once)."""
    return LiteStress()


def context_cues(
    decided: list[tuple[str, Decision | None]], parts: Sequence[str], text: str, start: int
) -> list[tuple[str, Decision | None]]:
    """A dictionary homograph whose context rule fired gets a reliable mark
    (``SRC_DICT`` instead of ``SRC_DICT_FIRST``), like a name from ``NAME_READINGS``."""
    out: list[tuple[str, Decision | None]] = []
    offset = start
    for (reading, decision), part in zip(decided, parts, strict=True):
        if decision is not None and decision.source == SRC_DICT_FIRST and decision.extras:
            cued = context_reading(text, offset, offset + len(part), decision.extras)
            if cued is not None:
                reading, decision = cued, Decision(SRC_DICT, cued, extras=decision.extras)
        out.append((reading, decision))
        offset += len(part) + 1
    return out


def moved_stress(cleaned: str, matches: Sequence[re.Match[str]]) -> dict[int, bool]:
    """The «н+е был» and «н+а дом» rules: token index → True for the word that takes the stress
    («не», the preposition), False for the one after it, which loses it."""
    out: dict[int, bool] = {}
    for i in range(1, len(matches)):
        before, word = matches[i - 1], matches[i]
        if (
            ru_lexicon.fold(before.group()) == "не"
            and ru_lexicon.fold(word.group()) in ru_lexicon.NE_STRESSED
            and "+" not in before.group() + word.group()
            and cleaned[before.end() : word.start()].isspace()
        ):
            out[i - 1], out[i] = True, False
    for i in shifted(cleaned, [m.span() for m in matches]):
        out[i], out[i + 1] = True, False
    return out
