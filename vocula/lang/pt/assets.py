"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "pt/pt_BR.txt.gz",
    sha256="374b5e90a2644a255243018257203cc4e4fe272dc204b5a359f10abd829cc246",
    size=686_990,
    source="ipa-dict pt_BR, MIT",
)
