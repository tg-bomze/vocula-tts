"""Normalization pipeline: written Russian text → pronounceable words and punctuation."""

from __future__ import annotations

import re
from collections.abc import Callable

from .amounts import fractions, powers, quantities, signs, standalone
from .clean import GREEK, clean, tidy, unify
from .codes import groups, phones, versions
from .dates import dates, romans, times, years
from .latin import homoglyphs, latin
from .links import links
from .tables import LETTER, PROVIDERS
from .words import abbreviations, acronyms, greek, greek_units, places, symbols

_GLUED_FRACTION = re.compile(r"(?<=\d)(?=[½¼¾⅓⅔])")  # 2½ → 2 и 1/2
_FOREIGN = f"A-Za-z{GREEK}"
_LETTER_DIGIT_BORDER = re.compile(  # MP3, 4K, 2π
    rf"(?<=[{_FOREIGN}])(?=\d)|(?<=\d)(?=[{_FOREIGN}])"
)
_HYPHEN_BEFORE_NUMBER = re.compile(rf"(?<=[{LETTER}{_FOREIGN}])-(?=\d)|(?<=\d)-(?=[{_FOREIGN}])")
_SPACES = re.compile(r"[ \t]+")

PASSES: tuple[Callable[[str], str], ...] = (
    phones,
    versions,
    dates,
    times,
    groups,
    years,
    romans,
    abbreviations,
    places,
    signs,
    fractions,
    powers,
    quantities,
    standalone,
    greek,
    acronyms,
    latin,
    symbols,
)


def prepare(text: str) -> str:
    """Pre-pass preparation: Unicode, look-alike letters, links, letter–digit borders."""
    text = unify(_GLUED_FRACTION.sub(" и ", text))
    text = greek_units(links(homoglyphs(text)))
    text = _LETTER_DIGIT_BORDER.sub(" ", text)
    text = _HYPHEN_BEFORE_NUMBER.sub(" ", text)  # Ту-154, COVID-19
    return _SPACES.sub(" ", text)


def rules(text: str) -> str:
    """All rule-based normalization passes."""
    text = prepare(text)
    for step in PASSES:
        text = step(text)
    return tidy(text)


def normalize(text: str, provider: str | None = None) -> str:
    """Normalize text: ``provider`` ``None``/``"rules"`` — all rules, ``"none"`` — cleanup
    only (digits and Latin script raise ``NotNormalized``)."""
    mode = provider or "rules"
    if mode not in PROVIDERS:
        raise ValueError(f"unknown normalizer {mode!r}; available: {PROVIDERS}")
    return clean(text) if mode == "none" else rules(text)
