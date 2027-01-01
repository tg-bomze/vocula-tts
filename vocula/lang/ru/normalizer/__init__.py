"""Vocula's Russian text normalizer: written text → pronounceable Cyrillic words."""

from __future__ import annotations

from ..errors import NotNormalized
from .normalize import normalize as _pipeline_normalize

SOURCE = "vocula-normalizer/1"


def normalize(text: str, provider: str | None = None) -> str:
    """Written Russian text → pronounceable Cyrillic words and punctuation.

    ``provider``: ``None``/``"rules"`` — full normalization, ``"none"`` — cleanup only
    (digits and Latin script raise ``NotNormalized``). "+" and "ё" in the input are kept; the
    normalizer itself puts "+" into numerals, units and Latin words.
    """
    return _pipeline_normalize(text, provider)


__all__ = ["SOURCE", "NotNormalized", "normalize"]
