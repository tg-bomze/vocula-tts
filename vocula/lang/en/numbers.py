"""English numerals: cardinals, ordinals and years as words."""

from __future__ import annotations

from ..common.text import compose

_UNITS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _below_thousand(number: int) -> str:
    hundreds, rest = divmod(number, 100)
    parts = [f"{_UNITS[hundreds]} hundred"] if hundreds else []
    if rest:
        if rest < 20:
            parts.append(_UNITS[rest])
        else:
            tens, ones = divmod(rest, 10)
            parts.append(_TENS[tens] + (f"-{_UNITS[ones]}" if ones else ""))
    return " ".join(parts)


def cardinal(number: int) -> str:
    """Cardinal number as words: 2025 → "two thousand twenty-five"."""
    if number == 0:
        return _UNITS[0]
    return compose(
        number,
        [
            (10**12, lambda c: f"{cardinal(c)} trillion"),
            (10**9, lambda c: f"{_below_thousand(c)} billion"),
            (10**6, lambda c: f"{_below_thousand(c)} million"),
            (1000, lambda c: f"{_below_thousand(c)} thousand"),
        ],
        _below_thousand,
    )


_ORDINALS: dict[str, str] = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def ordinal(number: int) -> str:
    """Ordinal number as words: 21 → "twenty-first"."""
    words = cardinal(number)
    cut = max(words.rfind(" "), words.rfind("-")) + 1
    last = words[cut:]
    if last in _ORDINALS:
        return words[:cut] + _ORDINALS[last]
    return f"{words[:-1]}ieth" if last.endswith("y") else f"{words}th"


def year(number: int) -> str:
    """A year by pairs of digits: 1984 → "nineteen eighty-four", 2007 → "two thousand seven"."""
    century, rest = divmod(number, 100)
    if not 1100 <= number <= 2099 or 2000 <= number <= 2009:
        return cardinal(number)
    if rest == 0:
        return f"{cardinal(century)} hundred"
    return f"{cardinal(century)} {f'oh {cardinal(rest)}' if rest < 10 else cardinal(rest)}"
