"""Articulatory features of symbols."""

from __future__ import annotations

from functools import cache

import numpy as np

from ..symbols import (
    BOS,
    EOS,
    N_ART,
    N_BASE_ART,
    PHONES,
    PHONOLOGIES,
    PUNCTUATION,
    SP,
    SYMBOL_TO_ID,
    VOCAB_SIZE,
)

BASE_FEATURES: tuple[str, ...] = (
    "consonant",
    "vowel",
    "voiced",
    "soft",  # palatalized (and the always-soft ч, щ, й)
    # place of articulation
    "labial",
    "dental",  # dental and alveolar
    "postalveolar",
    "palatal",
    "velar",
    # manner of articulation
    "stop",
    "fricative",
    "affricate",
    "nasal",
    "lateral",
    "trill",
    "sonorant",  # sonorant consonant
    "sibilant",
    # vowels
    "high",
    "low",
    "front",
    "back",
    "rounded",
    "reduced",
    # non-speech
    "pause",  # specials and punctuation: pause carriers
)
ART_FEATURES: tuple[str, ...] = BASE_FEATURES + tuple(
    name for item in PHONOLOGIES for name in item.new_features
)


def _rows() -> dict[str, str]:
    rows: dict[str, str] = {}
    for item in PHONOLOGIES:
        rows.update(item.phones)
    for symbol in (BOS, EOS, SP, *PUNCTUATION):
        rows[symbol] = "pause"
    for item in PHONOLOGIES:
        rows.update(item.fillers)
    return rows  # <pad> and <unk> are zero rows


@cache
def articulatory_table() -> np.ndarray:
    """Read-only ``[VOCAB_SIZE, N_ART]`` float32 table of 0/1."""
    if len(ART_FEATURES) != N_ART or len(BASE_FEATURES) != N_BASE_ART:
        raise AssertionError("feature count does not match vocula.symbols.N_ART")
    column = {name: i for i, name in enumerate(ART_FEATURES)}
    table = np.zeros((VOCAB_SIZE, N_ART), dtype=np.float32)
    rows = _rows()
    missing = [phone for phone in PHONES if phone not in rows]
    if missing:
        raise AssertionError(f"no features for phonemes: {missing}")
    for symbol, spec in rows.items():
        unknown = set(spec.split()) - set(column)
        if unknown:
            raise AssertionError(f"{symbol}: unknown features {sorted(unknown)}")
        for name in spec.split():
            table[SYMBOL_TO_ID[symbol], column[name]] = 1.0
    table.setflags(write=False)
    return table
