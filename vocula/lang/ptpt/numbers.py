"""Portuguese numerals of the European norm: cardinals as words."""

from __future__ import annotations

from ..pt.numbers import cardinal as _cardinal


def cardinal(number: int) -> str:
    """Cardinal number as words: 16 → "dezasseis", 10⁹ → "mil milhões"."""
    return _cardinal(number, european=True)
