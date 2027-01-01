"""Latin words inside Cyrillic text of rule-based languages."""

from __future__ import annotations

import re
from collections.abc import Mapping

_LATIN_WORD = re.compile(r"[A-Za-zÀ-ɏ]+(?:[-'][A-Za-zÀ-ɏ]+)*")


def cyrillic(text: str, spelling: Mapping[str, str]) -> str:
    """Latin words (names, brands) in Cyrillic letters: ``spelling`` — what to write in place of
    the letters the language lacks or reads differently."""
    if _LATIN_WORD.search(text) is None:
        return text
    from ..ru.normalizer.latin import latin

    table = str.maketrans(dict(spelling))
    return _LATIN_WORD.sub(lambda match: latin(match[0]).translate(table), text)
