"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "ptpt/por_latn_po_broad.tsv.gz",
    sha256="01c6a5c90e5221c5452827bfd06fe602d0aeeca41539747be7c54aa41b101d8a",
    size=428_053,
    source="WikiPron por, Portugal (Wiktionary), one variant per word, CC BY-SA",
)
