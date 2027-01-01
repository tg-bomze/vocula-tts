"""Inline phonemes in text: ``word{f o n ˈe m}`` or bare ``{f o n ˈe m}``."""

from __future__ import annotations

import re
import unicodedata

from ..symbols import PHONE_SET, VOWEL_SET

STRESS_MARK = "ˈ"
Phones = tuple[tuple[str, int], ...]  # (phoneme, stress 0/1)

# Optional word (letters of any script) right before the braces, and brace content without
# nested braces. The word starts only where no word character stands before it: without this a
# long word with no braces after it would be tried from each of its letters.
INLINE = re.compile(r"(?:(?<![^\W_])(?<![+'-])(?P<word>(?:[^\W_]|[+'-])+))?\{(?P<body>[^{}]*)\}")
_LONGEST = max(map(len, PHONE_SET))


def parse(spec: str) -> Phones:
    """``"f o n ˈe m"`` → ``(("f", 0), ("o", 0), ("n", 0), ("e", 1), ("m", 0))``."""
    out: list[tuple[str, int]] = []
    for item in spec.split():
        level = 0
        if item.startswith(STRESS_MARK):
            item, level = item[len(STRESS_MARK) :], 1
        item = unicodedata.normalize("NFC", item).replace("g", "ɡ")
        if item not in PHONE_SET:
            raise ValueError(f"unknown phoneme {item!r} in {{{spec}}}")
        if level and item not in VOWEL_SET:
            raise ValueError(f"stress before a consonant {item!r} in {{{spec}}}")
        out.append((item, level))
    if not out:
        raise ValueError("empty phonemes {}")
    return tuple(out)


def is_phones(spec: str) -> bool:
    """Brace content consists entirely of valid phonemes."""
    try:
        parse(spec)
    except ValueError:
        return False
    return True


def _mistyped(body: str) -> bool:
    """``body`` was meant as phonemes but is not valid: it has the phoneme stress mark, or it is
    a list of phoneme-length items at least half of which are phonemes. Any other text is a
    reading in letters, whatever the script."""
    items = body.split()
    if not items or STRESS_MARK in body:
        return True
    return (
        len(items) > 1
        and all(len(item) <= _LONGEST for item in items)
        and 2 * sum(map(is_phones, items)) >= len(items)
    )


def kind(word: str | None, body: str) -> str:
    """What ``word{body}`` means: ``"phones"`` or ``"reading"`` (the word spelled as it sounds)."""
    if is_phones(body):
        return "phones"
    if word and _mistyped(body):
        parse(body)  # surface the error right away
    return "reading"
