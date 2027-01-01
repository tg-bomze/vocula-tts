"""«е» or «ё» in a Russian word written with «е»: «все» or «всё», «чем» or «чём»."""

from __future__ import annotations

from collections.abc import Container
from functools import cache

from ..common.assets import optional_text
from .assets import YO_COUNTS

MIN_COUNT = 3  # fewer cases are not a frequency
CLEAR = 0.1  # a share of «ё» below this (or above 1 - this) decides without the model


@cache
def yo_counts() -> dict[str, tuple[int, int]]:
    """Dictionary key (``lexicon.fold``) → (times written with «ё», times written with «е»)."""
    text = optional_text(YO_COUNTS, "«ё» is chosen without word frequencies")
    counts: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            key, yo, plain = line.split("\t")
            counts[key] = (int(yo), int(plain))
    return counts


def yo_share(key: str) -> float | None:
    """Smoothed share of «ё» spellings of the word, or ``None`` with fewer than ``MIN_COUNT``."""
    yo, plain = yo_counts().get(key, (0, 0))
    if yo + plain < MIN_COUNT:
        return None
    return (yo + 0.5) / (yo + plain + 1)


def asks_model(key: str, model_words: Container[str]) -> bool:
    """The word is on the model's list and its frequencies do not settle the choice."""
    if key not in model_words:
        return False
    share = yo_share(key)
    return share is None or CLEAR <= share <= 1 - CLEAR


def takes_yo(key: str, first_has_yo: bool, probability: float | None = None) -> bool:
    """Whether the word takes «ё»: the model's ``probability`` if it was asked, otherwise the
    frequency majority, otherwise the first dictionary reading (``first_has_yo``)."""
    if probability is not None:
        return probability > 0.5
    share = yo_share(key)
    if share is not None:
        return share > 0.5
    return first_has_yo
