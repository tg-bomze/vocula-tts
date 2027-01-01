"""Text frontend: text of any supported language to ``Utterance``."""

from __future__ import annotations

from .encode import (
    STRESS_MODES,
    encode,
    normalize_text,
    resolve_stress_mode,
    spoken_text,
    stressed_text,
)
from .features import ART_FEATURES, articulatory_table
from .fingerprint import fingerprint
from .syllables import syllabify
from .userdict import UserDict
from .userdict import install as install_userdict

__all__ = [
    "ART_FEATURES",
    "STRESS_MODES",
    "UserDict",
    "articulatory_table",
    "encode",
    "fingerprint",
    "install_userdict",
    "normalize_text",
    "resolve_stress_mode",
    "spoken_text",
    "stressed_text",
    "syllabify",
]
