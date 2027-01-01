"""Data of this language downloaded on first use."""

from __future__ import annotations

from ..common.assets import data_asset

DICTIONARY = data_asset(
    "en/cmudict.dict.gz",
    sha256="7ac658b1abf9b255b3ec49362b179333684f21630721f4ed2db1177f1f02119a",
    size=915_076,
    source="CMU Pronouncing Dictionary, BSD-style",
)
