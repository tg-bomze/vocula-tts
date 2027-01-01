"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "nl/nl.txt.gz",
    sha256="7c242717ee5b9fc8ef572ee63fc16c50cb9c0c6b6b51e2ff815cfe6bda0aff78",
    size=1_065_639,
    source="ipa-dict nl (INT), CC BY",
)
