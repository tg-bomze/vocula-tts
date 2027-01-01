"""Kazakh language pack: normalization, stress, G2P and word-language detection."""

from __future__ import annotations

from .detect import resolve, split_hybrid, word_language
from .g2p import phrase_phones
from .letters import (
    BACK_VOWELS,
    FRONT_VOWELS,
    HOMOGLYPHS,
    KK_ONLY,
    LETTERS,
    VOWELS,
    fold_homoglyphs,
    is_kk_latin,
    latin_to_cyrillic,
)
from .normalize import normalize, parse_chain
from .numbers import (
    attach,
    attach_all,
    cardinal,
    collective,
    decimal,
    final_class,
    fraction,
    harmony,
    ordinal,
)
from .stress import accentuate, default_stress, stress_word

CODE = "kk"


__all__ = [
    "BACK_VOWELS",
    "CODE",
    "FRONT_VOWELS",
    "HOMOGLYPHS",
    "KK_ONLY",
    "LETTERS",
    "VOWELS",
    "accentuate",
    "attach",
    "attach_all",
    "cardinal",
    "collective",
    "decimal",
    "default_stress",
    "final_class",
    "fold_homoglyphs",
    "fraction",
    "harmony",
    "is_kk_latin",
    "latin_to_cyrillic",
    "normalize",
    "ordinal",
    "parse_chain",
    "phrase_phones",
    "resolve",
    "split_hybrid",
    "stress_word",
    "word_language",
]
