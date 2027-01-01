"""Syllabification of a phonetic word."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

from ..symbols import PHONOLOGIES, SONORANTS, VOICELESS, VOWEL_SET


def _sonority_of(spec: frozenset[str], voiceless: bool) -> int:
    if "vowel" in spec:
        return 8
    if "sonorant" in spec:
        if "lateral" in spec or "trill" in spec or "tap" in spec:
            return 6  # liquids
        if "nasal" in spec:
            return 5
        return 7  # glides
    if "fricative" in spec:
        return 3 if voiceless else 4
    return 1 if voiceless else 2  # stops and affricates


@cache
def _table() -> dict[str, int]:
    table: dict[str, int] = {}
    for item in PHONOLOGIES:
        for phone, spec in item.phones.items():
            table[phone] = _sonority_of(frozenset(spec.split()), phone in VOICELESS)
    return table


@cache
def _palatal_glides() -> frozenset[str]:
    """Glides with the ``palatal`` feature («й»): stay in the syllable coda before a consonant."""
    return frozenset(
        phone
        for item in PHONOLOGIES
        for phone, spec in item.phones.items()
        if _table()[phone] == 7 and "palatal" in spec.split()
    )


def sonority(phone: str) -> int:
    """Phoneme sonority: the higher, the better it fits a syllable nucleus. Unknown symbols
    (``<unk>``, fillers) count as a voiced stop."""
    return _table().get(phone, 2)


def _stays_left(phone: str, following: str) -> bool:
    """The consonant stays in the left syllable's coda: «й» or a sonorant before an obstruent."""
    return phone in _palatal_glides() or (phone in SONORANTS and following not in SONORANTS)


def syllabify(phones: Sequence[str], lang: int = 0) -> tuple[list[int], list[int]]:
    """Split the phonemes of one word into syllables.

    Returns ``(syll, nucleus)`` of the same length as ``phones``: the syllable index within the
    word (from zero) and 0/1 for the nucleus. Each syllable has exactly one nucleus. ``lang`` is
    the word's language (``vocula.symbols.LANGUAGE_IDS``): its ``Phonology.max_onset`` sets the
    cluster rule.
    """
    count = len(phones)
    if not count:
        return [], []
    vowels = [i for i, phone in enumerate(phones) if phone in VOWEL_SET]
    nucleus = [0] * count
    if not vowels:
        best = max(range(count), key=lambda i: (sonority(phones[i]), -i))
        nucleus[best] = 1
        return [0] * count, nucleus
    onset = PHONOLOGIES[lang].max_onset if 0 <= lang < len(PHONOLOGIES) else None
    starts = [0]
    for left, right in zip(vowels, vowels[1:], strict=False):
        cluster = phones[left + 1 : right]
        keep = 0  # consonants staying on the left; the last one always goes right
        if onset is not None:
            keep = max(len(cluster) - max(onset, 1), 0)
        while keep < len(cluster) - 1 and _stays_left(cluster[keep], cluster[keep + 1]):
            keep += 1
        starts.append(left + 1 + keep)
    syll = [0] * count
    for number, start in enumerate(starts):
        end = starts[number + 1] if number + 1 < len(starts) else count
        for i in range(start, end):
            syll[i] = number
    for i in vowels:
        nucleus[i] = 1
    return syll, nucleus
