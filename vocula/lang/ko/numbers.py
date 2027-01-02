"""Korean numerals: Sino-Korean and native Korean cardinals and ordinals."""

from __future__ import annotations

_SINO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_PHONE_DIGITS = ("공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_SMALL_UNITS = ((1000, "천"), (100, "백"), (10, "십"))
_LARGE_UNITS = (
    (10**12, "조"),
    (10**8, "억"),
    (10**4, "만"),
)

_NATIVE_ONES = ("", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉")
_NATIVE_DET = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
_NATIVE_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
_NATIVE_ORDINAL_SPECIAL = {1: "첫째", 2: "둘째", 3: "셋째", 4: "넷째", 20: "스무째"}


def _under_10000(number: int) -> str:
    """Sino-Korean 1..9999 without spaces (일 before 십/백/천 is omitted: 10 → 십, 111 → 백십일)."""
    parts: list[str] = []
    rest = number
    for unit, label in _SMALL_UNITS:
        digit, rest = divmod(rest, unit)
        if digit:
            parts.append((_SINO_DIGITS[digit] if digit > 1 else "") + label)
    if rest:
        parts.append(_SINO_DIGITS[rest])
    return "".join(parts)


def cardinal(number: int) -> str:
    """Sino-Korean cardinal number: 0 → "영", 15000 → "만 오천", 2026 → "이천이십육"."""
    if number < 0:
        return f"마이너스 {cardinal(-number)}"
    if number == 0:
        return _SINO_DIGITS[0]
    if number >= 10**16:
        return digits(str(number))
    parts: list[str] = []
    rest = number
    for base, label in _LARGE_UNITS:
        chunk, rest = divmod(rest, base)
        if not chunk:
            continue
        # "일만" is normally spoken "만" when 만 is the highest group (10000 → 만, 15000 → 만 오천),
        # while 1억 and 1조 keep "일" ("일억", "일조").
        if base == 10**4 and chunk == 1 and not parts:
            parts.append(label)
        else:
            parts.append(_under_10000(chunk) + label)
    if rest:
        parts.append(_under_10000(rest))
    return " ".join(parts)


def digits(value: str, *, phone: bool = False) -> str:
    """Digit-by-digit reading; ``phone=True`` reads 0 as "공" instead of "영"."""
    table = _PHONE_DIGITS if phone else _SINO_DIGITS
    return "".join(table[int(ch)] for ch in value if ch.isdigit())


def native(number: int, *, determiner: bool = False) -> str:
    """Native Korean numeral (1..99), falling back to Sino-Korean outside 1..99.

    ``determiner=True`` uses the pre-counter forms: 한, 두, 세, 네, 스무, 스물한…
    """
    if not 1 <= number <= 99:
        return cardinal(number)
    if determiner and number == 20:
        return "스무"
    tens, ones = divmod(number, 10)
    ones_table = _NATIVE_DET if determiner else _NATIVE_ONES
    return _NATIVE_TENS[tens] + ones_table[ones]


def ordinal(number: int) -> str:
    """Native Korean ordinal before 번째 ("첫 번째", "두 번째"…) or standalone ("첫째"…)."""
    if number <= 0:
        return f"{cardinal(number)} 번째"
    if number == 1:
        return "첫 번째"
    return f"{native(number, determiner=True)} 번째"


def ordinal_short(number: int) -> str:
    """Short native ordinal: 1 → "첫째", 2 → "둘째"…"""
    if number in _NATIVE_ORDINAL_SPECIAL:
        return _NATIVE_ORDINAL_SPECIAL[number]
    if 1 <= number <= 99:
        return f"{native(number)}째"
    return f"제{cardinal(number)}"


def month_word(month: int) -> str:
    """Korean month name: 6 → "유월", 10 → "시월", others Sino-Korean + "월"."""
    if month == 6:
        return "유월"
    if month == 10:
        return "시월"
    return f"{cardinal(month)}월"
