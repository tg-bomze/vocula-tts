"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "be/slovy-2008-stress.txt.gz",
    sha256="87f421d2be7edd33371b6c9b6348550549b209324c8d1dbf52da56111844390c",
    size=4_102_007,
    source="GrammarDB stress dictionary, CC BY-SA 4.0",
)
