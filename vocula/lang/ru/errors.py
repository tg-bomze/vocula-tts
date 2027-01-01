"""Text frontend exceptions."""

from __future__ import annotations


class NotNormalized(ValueError):
    """The text has things that cannot be spoken without normalization: digits, Latin, signs."""


class NothingToPronounce(ValueError):
    """After cleaning, the phrase has no pronounceable words left."""
