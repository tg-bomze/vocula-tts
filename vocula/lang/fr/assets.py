"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "fr/fra_latn_broad.tsv.gz",
    sha256="c0e2359a3f79d2c5e8401bd942b0388e3807f006b134435c2d42a531bc1397bb",
    size=575_267,
    source="WikiPron fra (Wiktionary), CC BY-SA",
)
