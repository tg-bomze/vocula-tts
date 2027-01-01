"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "de/de.txt.gz",
    sha256="a2645dccfe988b1cb946b5acd197708ac0f75caf0dd61a554e944774406f1b2c",
    size=5_105_933,
    source="ipa-dict de (Wiktionary), CC BY-SA",
)
