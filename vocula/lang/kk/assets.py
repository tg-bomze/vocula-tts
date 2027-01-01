"""Kazakh data downloaded on first use."""

from __future__ import annotations

from ..base import Asset
from ..common.assets import data_asset

VOCABULARY = data_asset(
    "kk/vocab-kaz.gz",
    sha256="90de1d560d1ce4761ad62e23ea429ad29002f5f8b91528bdd242beb9f23f842e",
    size=35_756,
    source="silero-stress Kazakh stress vocabulary, MIT",
)
NOT_HYBRID = data_asset(
    "kk/not-hybrid.txt",
    sha256="00b33ca9fe4be6971bd0ead509787d7034a0e0a0a1f523fe3f96d16cdd6c3001",
    size=949,
    source="Kazakh words that look like Russian ones, MIT",
)
ASSETS: tuple[Asset, ...] = (VOCABULARY,)
OPTIONAL_ASSETS: tuple[Asset, ...] = (NOT_HYBRID,)
