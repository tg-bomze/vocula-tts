"""European Portuguese: the Portuguese tables with European numerals and spelling."""

from __future__ import annotations

from dataclasses import replace

from ..common.written import Noun, Written
from ..pt.written import written
from .numbers import cardinal


def _european(table: Written) -> Written:
    """quilómetro in place of quilômetro."""
    units = {
        key: Noun(
            tuple(form.replace("quilômetro", "quilómetro") for form in noun.forms), noun.gender
        )
        for key, noun in table.units.items()
    }
    return replace(table, units=units)


WRITTEN = _european(written(cardinal))
